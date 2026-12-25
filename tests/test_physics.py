import unittest

from vibe_cp2k.physics import inspect


def block(dft="", kind="", cell="XYZ"):
    return f"""&FORCE_EVAL
 &DFT
 {dft}
 &END
 &SUBSYS
  &CELL
   PERIODIC {cell}
  &END
  &KIND Oxygen
   ELEMENT O
   {kind}
  &END
 &END
&END
"""


class InputChecks(unittest.TestCase):
    def test_scoped(self):
        ot = "&SCF\n &OT\n &END\n&END"
        k = "&KPOINTS\n SCHEME MONKHORST-PACK 2 2 2\n&END"
        self.assertFalse(inspect(block(ot) + block(k)))
        with self.assertRaisesRegex(ValueError, "FORCE_EVAL 2 .*OT"):
            inspect(block() + block(ot + "\n" + k))
        self.assertFalse(inspect(block(ot.replace("&OT", "&OT OFF") + "\n" + k)))
        self.assertIn("nonperiodic Z", inspect(block(k, cell="XY"))[0])

    def test_kind(self):
        basis = "BASIS_SET ORB DZVP-MOLOPT-GTH-q6\nBASIS_SET AUX_FIT other-q2\nPOTENTIAL "
        self.assertFalse(inspect(block(kind=basis + "GTH-PBE-q6")))
        with self.assertRaisesRegex(ValueError, "all-electron"):
            inspect(block(kind=basis + "ALL"))
        with self.assertRaisesRegex(ValueError, "valences"):
            inspect(block() + block(kind=basis + "GTH-PBE-q4"))
        self.assertIn("Preprocessor", inspect("@SET a 1\n" + block(kind=basis + "ALL"))[0])

    def test_notes(self):
        field = "&XC\n &XC_FUNCTIONAL PBE\n &END\n&END\n&POISSON\n PERIODIC NONE\n&END"
        notes = inspect(block(field, "POTENTIAL GTH-BLYP-q6"))
        self.assertEqual(len(notes), 2)
        self.assertIn("LRI_AUX", inspect(block("&QS\n METHOD LRIGPW\n&END"))[0])
