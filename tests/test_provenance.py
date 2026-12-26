"""Job relocation, version checks, include handling and restart integrity."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vibe_cp2k import provenance as jobs
from vibe_cp2k.live import stage
from vibe_cp2k.runtime import Plan


class JobArchive(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "calculation.inp"
        self.force = self.root / "force.inc"
        self.source.write_text("@SET LIB BASIS\n@INCLUDE force.inc\n")
        self.force.write_text(
            "&GLOBAL\nRUN_TYPE MD\n&END\nBASIS_SET_FILE_NAME ${LIB}\nPOT_FILE_NAME model.pt\n"
        )
        for name in ("BASIS", "model.pt"):
            (self.root / name).write_bytes(name.encode())
        self.enterContext(patch("vibe_cp2k.runtime.preflight"))
        self.program = self.enterContext(
            patch.object(jobs, "_program", return_value={"flags": ["mpi", "openmp"]})
        )
        self.enterContext(patch.object(jobs, "_echo", side_effect=lambda p: jobs._expand(p)[0]))

    def test_relocate_from_symlinked_parent(self):
        # macOS can expose the same temporary directory under /var and /private/var.
        alias = Path(self.enterContext(TemporaryDirectory())) / "via-link"
        alias.symlink_to(self.root.resolve(), target_is_directory=True)
        source = alias / self.source.name
        self.assertEqual(set(jobs.inventory(source)["sources"]), {"calculation.inp", "force.inc"})
        bundle = jobs.archive_job(source, alias / "export")
        dest = bundle.rename(self.root.resolve() / "moved")
        self.assertEqual(set(jobs.verify(dest)["sources"]), {"calculation.inp"})

    def test_move_and_change(self):
        bundle = jobs.archive_job(self.source, self.root / "export")
        dest = bundle.rename(self.root / "moved")
        self.force.unlink()
        self.assertEqual(len(jobs.verify(dest)["materials"]), 2)
        self.assertNotIn("@", (dest / "calculation.inp").read_text())
        self.program.return_value = {"flags": ["mpi"]}
        with self.assertRaisesRegex(ValueError, "Missing capabilities: openmp"):
            jobs.verify(dest)
        self.program.return_value = {"flags": ["mpi", "openmp"]}
        (dest / "model.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "model.pt"):
            jobs.verify(dest)

    def test_writer_version_in_job_record(self):
        def version(package):
            if package == "qvf-writer":
                return "0.12.2"
            raise jobs.metadata.PackageNotFoundError(package)

        with patch.object(jobs.metadata, "version", side_effect=version):
            versions = jobs._packages()
        self.assertEqual(versions["qvf-writer"], "0.12.2")
        self.assertNotIn("vibe-qc", versions)
        self.program.return_value["packages"] = versions
        bundle = jobs.archive_job(self.source, self.root / "export")
        self.assertEqual(jobs.verify(bundle)["program"]["packages"], versions)
        versions["qvf-writer"] = "0.12.3"
        with self.assertRaisesRegex(ValueError, "qvf-writer: 0.12.2 -> 0.12.3"):
            jobs.verify(bundle)

    def test_change_at_restart(self):
        plan = Plan(1, 1)
        record = jobs.record_md(self.source, plan)
        restart = self.root / "calculation-1.restart"
        restart.write_text("RUN_TYPE MD\nPROJECT_NAME calculation\nSTEPS 2\nSTEP_START_VAL 2\n")
        jobs.seal_restart(record, plan)
        dest = self.root / "continuation"
        stage(self.root, dest, 3)
        self.assertTrue((dest / "model.pt").is_file())
        self.assertFalse((dest / jobs.RECORD).exists())
        restart.write_text(restart.read_text().replace("STEPS 2", "STEPS 7"))
        with self.assertRaisesRegex(ValueError, "Restart file"):
            stage(self.root, self.root / "wrong", 3)
        self.assertFalse((self.root / "wrong").exists())

    def test_reject_ambiguous_expansion(self):
        for text in ("@INCLUDE calculation.inp", "@IF 1", "POT_FILE_NAME $UNKNOWN"):
            self.force.write_text(text + "\n")
            with self.assertRaises(ValueError):
                jobs.archive_job(self.source, self.root / "unsafe")
            self.assertFalse((self.root / "unsafe").exists())

    def test_include_edited_after_record(self):
        record = jobs.record_md(self.source, Plan(1, 1))
        self.assertIn("force.inc", json.loads(record.read_text())["sources"])
        self.force.write_text(self.force.read_text() + "# comment\n")
        with self.assertRaisesRegex(ValueError, "force.inc"):
            jobs.verify(self.root)

    def test_native_md_without_qvf_also_seals_the_restart(self):
        self.source.write_text("@SET TYPE MD\n&GLOBAL\nRUN_TYPE $TYPE\n&END\n")
        restart = self.root / "sample-1.restart"
        restart.write_text("finished")
        with (
            patch.object(Plan, "validate"),
            patch("vibe_cp2k.runtime.os.execve", side_effect=AssertionError("unobserved job")),
            patch("vibe_cp2k.runtime.subprocess.Popen") as popen,
        ):
            popen.return_value.__enter__.return_value.wait.return_value = 0
            Plan(1, 1).launch(self.source, self.root / "sample.out", convert=False)
        self.assertIn(restart.name, jobs.verify(self.root)["checkpoints"])
        restart.write_text("different")
        with self.assertRaisesRegex(ValueError, "Restart file"):
            jobs.verify(self.root)

    def test_conditional_includes_follow_native_string_comparisons(self):
        self.source.write_text(
            "@SET TEST 01\n@IF ($TEST == 1)\n@INCLUDE missing.inc\n@ENDIF\n"
            "@IF 0\nPOT_FILE_NAME $UNSET\n@ENDIF\n"
            "@IF $TEST /= 1\n@SET LIB BASIS\n@INCLUDE force.inc\n@ENDIF\n"
            "@IF 1\n# VIBE_CP2K DENSITY_MATRIX\n@ENDIF\n"
        )
        bundle = jobs.archive_job(self.source, self.root / "export")
        restored = (bundle / "calculation.inp").read_text()
        self.assertIn("BASIS_SET_FILE_NAME BASIS", restored)
        self.assertIn("# VIBE_CP2K DENSITY_MATRIX", restored)
        self.assertNotIn("missing", restored)
        self.assertEqual(len(jobs.verify(bundle)["materials"]), 2)

    def test_inactive_model_does_not_select_torch(self):
        from vibe_cp2k import runtime

        self.source.write_text("@SET USE 0\n@IF $USE\n@INCLUDE model.inc\n@ENDIF\n")
        (self.root / "model.inc").write_text('&MACE\nPOT_FILE_NAME "model.pt"\n&END MACE\n')
        self.assertEqual(runtime.engine(self.source), runtime.native_executable(runtime.ENGINE))
        self.source.write_text(self.source.read_text().replace("USE 0", "USE 1"))
        with (
            patch.object(runtime, "TORCH", self.root),
            patch.object(runtime.subprocess, "check_output", return_value="cp2kflags: libtorch"),
        ):
            self.assertEqual(runtime.engine(self.source), self.root)

    def test_legacy_spinors_do_not_redirect_sirius_or_an_explicit_engine(self):
        from vibe_cp2k import runtime

        old = self.root / "libexec/cp2k-legacy-spinors/cp2k.psmp"
        old.parent.mkdir(parents=True)
        old.touch(mode=0o700)
        engine = self.root / "bin/cp2k"
        with (
            patch.multiple(runtime, LOCAL=True, SUITE=self.root, ENGINE=engine, SIRIUS=engine),
            patch.dict("os.environ", {"CP2K_SIRIUS_EXECUTABLE": ""}),
            patch.object(runtime.subprocess, "check_output", return_value="cp2kflags: sirius"),
        ):
            self.source.write_text("METHOD SIRIUS\n@IF 0\n&SOC_SPINORS\n&END\n@ENDIF\n")
            self.assertEqual(runtime.engine(self.source), engine)
            self.source.write_text("&SOC_SPINORS ON\n&END\n")
            self.assertEqual(runtime.engine(self.source), old)
            with patch.dict("os.environ", {"CP2K_SIRIUS_EXECUTABLE": str(engine)}):
                self.assertEqual(runtime.engine(self.source), engine)

    def test_only_loaded_cp2k_libraries_are_fingerprinted(self):
        mac = self.root / "libcp2k.2026.2.dylib"
        linux = self.root / "libcp2k.so.2026"
        mac.write_bytes(b"mac")
        linux.write_bytes(b"linux")
        messages = [
            f"dyld[132]: <12345678> {mac}",
            f"  891:    calling init: {linux}",
            f"   18:    trying file={self.root}/absent/libcp2k.so",
            "dyld[875]: <12> /lib/libother.dylib",
        ]
        self.assertEqual(
            jobs._linked_cp2k(messages),
            {mac.name: jobs.digest(mac), linux.name: jobs.digest(linux)},
        )

    def test_implicit_quickstep_libraries(self):
        self.source.write_text(
            "&FORCE_EVAL\n&DFT\n&END\n&SUBSYS\n&KIND O\nBASIS_SET DZVP\n"
            "POTENTIAL GTH-PBE\n&END\n&END\n&END\n"
        )
        for name in ("BASIS_SET", "POTENTIAL"):
            (self.root / name).write_text(name)
        with patch("vibe_cp2k.runtime.DATA", self.root):
            bundle = jobs.archive_job(self.source, self.root / "export")
            for name in ("BASIS_SET", "POTENTIAL"):
                (self.root / name).unlink()
            self.assertEqual(set(jobs.verify(bundle)["materials"]), {"BASIS_SET", "POTENTIAL"})

    def test_dftb_list_and_explicit_pairs_are_portable(self):
        params = self.root / "pair data"
        params.mkdir()
        (params / "map").write_text("H H hh.spl\n! Comment\nO H oh.spl # pair\n")
        for name in ("hh.spl", "oh.spl", "ho.spl", "unrelated"):
            (params / name).write_text(name)
        self.source.write_text(
            "&DFTB\n&PARAMETER\nPARAM_FILE_NAME map\nSK_FILE H O ho.spl\n"
            'PARAM_FILE_PATH "pair data"\n&END\n&END\n'
        )
        bundle = jobs.archive_job(self.source, self.root / "export")
        self.assertFalse((bundle / "unrelated").exists())
        self.assertIn("PARAM_FILE_PATH .", (bundle / "calculation.inp").read_text())
        (params / "hh.spl").unlink()
        self.assertEqual(
            set(jobs.verify(bundle)["materials"]), {"map", "hh.spl", "ho.spl", "oh.spl"}
        )
        (bundle / "oh.spl").write_text("altered")
        with self.assertRaisesRegex(ValueError, "oh.spl"):
            jobs.verify(bundle)

    def test_invalid_dftb_table_is_not_published(self):
        self.source.write_text("&DFTB\n&PARAMETER\nPARAM_FILE_NAME map\n&END\n&END\n")
        for row in ("C C ../other", "H H missing.spl", "H H", "@INCLUDE force.inc"):
            (self.root / "map").write_text(row)
            with self.subTest(row=row), self.assertRaises(ValueError):
                jobs.archive_job(self.source, self.root / "export")
            self.assertFalse((self.root / "export").exists())
