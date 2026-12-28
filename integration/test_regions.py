"""Both hosts use the actual geometry and reject a stale atom map."""

import json
import unittest

import numpy as np
from fastapi.testclient import TestClient
from vibesketcher.document import Conformer, Species, new_document
from vibesketcher.server import create_app
from vibesketcher.server.store import Store

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build
from vibe_cp2k.regions import edit, model
from vibe_cp2k.subsystems import cuts, remap


def system(symbols, xyz):
    return Structure([Atom(s, np.array(r, dtype=float)) for s, r in zip(symbols, xyz, strict=True)])


class Regions(unittest.TestCase):
    def test_topology_and_charge(self):
        from vibe_cp2k.forcefield import check_boundary

        sites = [0.1, -0.1, 0.2, -0.2]
        bonds = [(0, 1), (1, 2), (2, 3)]
        check_boundary([1, 2], "2 3 1.4", bonds, sites, 0, 0)
        for link in ("2 4 1.4", "2 3 1.4 H 0 1", "2 3 1.4 H 1 0", ""):
            with self.assertRaisesRegex(ValueError, "boundary|charge"):
                check_boundary([1, 2], link, bonds, sites, 0, 0)

    def test_automatic_boundaries(self):
        from types import SimpleNamespace

        from vibe_cp2k.forcefield import resolve_boundary

        def resolve(mode, symbols, charges):
            o = SimpleNamespace(qm_boundary="Auto links and " + mode, qm_links="", qm_charge=0)
            resolve_boundary(o, symbols, [1], [(0, 1), (1, 2)], charges, 0)
            return o

        o = resolve("balance charges", "CCC", [-0.1, 0.3, -0.2])
        self.assertAlmostEqual(float(o.qm_links.split()[4]), 2 / 3)
        self.assertEqual(resolve("integer charge", "CCC", [1, -1, 0]).qm_charge, 1)
        for symbols, charges in [("COC", [0, 0, 0]), ("CCC", [0.1, 0.3, -0.4])]:
            with self.assertRaises(ValueError):
                resolve("balance charges", symbols, charges)

    def test_three_components(self):
        ar = system(["Ar"] * 3, [[0, 0, 0], [3.75, 0, 0], [7.5, 0, 0]])
        c = {"method": "FIST", "potential": "Lennard-Jones", "lj": "Ar 119.8 3.405 0"}
        opts = {
            "method": "MIXED",
            "mix_first": json.dumps(c),
            "mix_second": json.dumps(c),
            "mix_more": json.dumps([c | {"atoms": [3, 2]}]),
            "mix_weights": "0.2 0.3 0.5",
        }
        text = build(ar, opts)
        self.assertIn("FORCE_EVAL_ORDER 2 3 4", text)
        md = build(
            ar, opts | {"run": "MD", "ensemble": "NVE", "steps": 4, "md_stride": 2, "frozen": "1"}
        )
        self.assertIn("ENSEMBLE NVE", md)
        self.assertIn("MD 2", md)
        self.assertIn("FIXED_ATOMS", md)
        with self.assertRaisesRegex(ValueError, "fixed cell"):
            build(ar, opts | {"run": "MD", "ensemble": "NPT_I"})
        self.assertIn("MIXING_FUNCTION w1*x1+w2*x2+w3*x3", text)
        for invalid in ("0.1 0.2 0.3", "1 0", "-1 1 1", "NaN 0 1"):
            with self.assertRaisesRegex(ValueError, "weight"):
                build(ar, opts | {"mix_weights": invalid})

    def test_embedding_from_selection(self):
        st = system(
            "OHHHH", [[1.75, 1.5, 0], [1, 1, 0], [2.5, 1, 0], [1.75, 2.75, 0], [1.75, 3.5, 0]]
        )
        values = {"method": "EMBED", "run": "ENERGY", "embed_indices": "[[1,2,3],[4,5]]"}
        text = build(st, values)
        self.assertIn("REF_EMBED_SUBSYS T", text)
        self.assertIn("HIGH_LEVEL_EMBED_SUBSYS T", text)
        self.assertIn("FORCE_EVAL_ORDER 2 3 4 5", text)
        for extra in (
            {"embed_indices": "[[1,2,3],[3,4,5]]"},
            {"embed_charges": "[0,1]"},
            {"embed_indices": "[[1],[2]]"},
        ):
            with self.assertRaises(ValueError):
                build(st, values | extra)

    def test_open_embedding(self):
        st = system("HHHH", [[0, 0, 0], [0, 0, 1], [0, 2, 0], [0, 2, 1]])
        opts = {
            "method": "EMBED",
            "embed_indices": "[[1],[3,4],[2]]",
            "embed_multiplicities": "[2,1,2]",
            "embed_cluster": "1 3",
        }
        body = build(st, opts, 0, 3)
        self.assertEqual(body.count("UKS T"), 4)
        self.assertIn("MULTIPLICITY 3", body)
        for change in (
            {"embed_cluster": "1-3"},
            {"embed_multiplicities": "[1,2,1]"},
            {"run": "MD"},
        ):
            with self.assertRaises(ValueError):
                build(st, opts | change, 0, 3)

    def test_atom_selection_and_revision(self):
        eth = system(
            "CHHHCHHH",
            [
                [0, 0, 0],
                [-0.36, 1.026, 0],
                [-0.36, -0.513, 0.889],
                [-0.36, -0.513, -0.889],
                [1.53, 0, 0],
                [1.89, -1.026, 0],
                [1.89, 0.513, 0.889],
                [1.89, 0.513, -0.889],
            ],
        )
        scene = model(eth, {}, 0, 1)
        self.assertIn([1, 5, 1.53], scene["bonds"])
        delta = {
            "method": "QMMM",
            "qm_atoms": "1-4",
            "qm_links": "5 1 1.4 H 0 1",
            "potential": "Lennard-Jones",
            "lj": "C 0.1 0.9 0\nH 0.1 0.7 0",
        }
        data = {"action": "apply_regions", "revision": scene["revision"], "changes": delta}
        result = edit(data, eth, {}, 0, 1)
        for keyword in [
            "QM_KIND H",
            "QM_INDEX 1",
            "MM_INDEX 5",
            "FIST_SCALE_FACTOR 0",
            "QMMM_SCALE_FACTOR 1",
        ]:
            self.assertIn(keyword, result["text"])
        with self.assertRaisesRegex(ValueError, "multiplicity"):
            build(eth, delta | {"qm_links": ""})
        with self.assertRaisesRegex(ValueError, "changed"):
            edit(data, eth, {}, 1, 1)
        for invalid in ["1 1 1", "1 5 -1", "1 5 1 Zz", "1 5 1\n2 5 1", "1 5 1 C nan 0"]:
            with self.assertRaises(ValueError):
                cuts(invalid, [1, 2], 8)

    def test_ordered_mapping(self):
        ar = system(["Ar"] * 3, [[0, 0, 0], [3.75, 0, 0], [7.5, 0, 0]])
        c = {"method": "FIST", "potential": "Lennard-Jones", "lj": "Ar 119.8 3.405 0"}
        opts = {
            "method": "MIXED",
            "mix_first": json.dumps(c | {"atoms": [1, 2]}),
            "mix_second": json.dumps(c | {"atoms": [3, 2]}),
        }
        body = build(ar, opts)
        self.assertIn("MULTIPLE_SUBSYS T", body)
        self.assertIn("DEFINE_FRAGMENTS 2 3", body)
        with self.assertRaisesRegex(ValueError, "Every atom"):
            build(ar, opts | {"mix_second": opts["mix_first"]})
        template = """&FORCE_EVAL
&EMBED
&END
&SUBSYS
&CELL
ABC 10 10 10
&END
&COORD
Ar 0 0 0
Ar 3.75 0 0
Ar 7.5 0 0
&END
&END
&END
&FORCE_EVAL
&DFT
CHARGE 2
&END
&SUBSYS
&CELL
ABC 10 10 10
&END
&COORD
Ar 0 0 0
Ar 1 0 0
&END
&END
&END"""
        text = remap(
            template,
            [[3, 1]],
            ["Ar"] * 3,
            np.array([a.position for a in ar.atoms]),
            "&CELL\nABC 10 10 10\n&END",
            rebuild=True,
            charges=[0],
        )
        self.assertIn("CHARGE 0", text)
        self.assertIn("DEFINE_FRAGMENTS 1 2", text)
        self.assertIn("Ar 7.500000000000", text)

    def test_sketcher_uses_selected_conformer(self):
        store = Store()
        doc = new_document()
        coords = [
            [0.0, 0.0, 0.0],
            [0.757, 0.0, 0.586],
            [-0.757, 0.0, 0.586],
            [3.0, 0.0, 0.0],
            [3.757, 0.0, 0.586],
            [2.243, 0.0, 0.586],
        ]
        species = Species(
            id="pair",
            conformers=[Conformer(method="input", symbols=list("OHHOHH"), xyz_angstrom=coords)],
        )
        doc.species.append(species)
        entry = store.add(doc)
        with TestClient(create_app(store)) as client:
            base = {
                "identifier": entry.id,
                "species": "pair",
                "document_revision": doc.revision,
                "values": {},
                "ranks": 1,
            }

            def send(**params):
                return client.post("/api/cp2k-editor", json=base | params).json()

            scene = send(action="regions")
            self.assertEqual(len(scene["bonds"]), 4, scene)
            reply = send(
                action="apply_regions",
                revision=scene["revision"],
                changes={"method": "QMMM", "qm_atoms": "1-3"},
            )
            self.assertIn("METHOD QMMM", reply["text"])
            self.assertIn("error", send(action="regions", document_revision=-1))
