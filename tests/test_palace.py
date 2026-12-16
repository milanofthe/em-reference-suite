import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from emref.model3d import Solid
from emref.solvers import palace


class PalaceTests(unittest.TestCase):
    def test_slot_removes_copper(self):
        try:
            import gmsh
        except ImportError:
            self.skipTest("Install the palace extra to test OpenCASCADE")
        outer = ((0, 0), (10, 0), (10, 6), (0, 6))
        slot = ((2, 1), (2, 5), (8, 5), (8, 1))
        copper = Solid("top", "Cu", "conductor", 0, 1, outer, (slot,))
        gmsh.initialize()
        try:
            occ = gmsh.model.occ
            face = palace._face(occ, copper)
            self.assertAlmostEqual(occ.getMass(2, face), 10 * 6 - 6 * 4)
        finally:
            gmsh.finalize()

    def test_every_excitation_must_converge(self):
        converged = "Adaptive sampling converged with 5 frequency samples:\n n = 10, memory = 2/2\n"
        limit = "Adaptive sampling reached maximum 40 frequency samples:\n n = 80, memory = 2/2\n"
        palace._check_convergence(converged + limit, 2)
        for log in (converged, converged + limit.replace("2/2", "1/2"),
                    "did not converge, norm(Ax-b)/norm(b) = nan \n" + converged * 2):
            with self.subTest(log=log), self.assertRaises(RuntimeError):
                palace._check_convergence(log, 2)

    def test_resume_checks_mesh_materials_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            csv = work / "port-S.csv"
            cfg = {"Problem": {"Output": tmp}, "Model": {"Mesh": "mesh.msh"},
                   "Solver": {"Order": 2}, "Domains": {"Permittivity": 1.0}}

            def solve(*args):
                csv.write_text("result")
                return {"unknowns": 42}

            with patch.object(palace, "solve", side_effect=solve) as run:
                palace._level(cfg, work, 1, "mesh A")
                cfg["Model"]["Mesh"] = "another-directory/mesh.msh"
                palace._level(cfg, work, 1, "mesh A")
                run.assert_called_once()
                palace._level(cfg, work, 1, "mesh B")
                cfg["Domains"]["Permittivity"] = 2.0
                palace._level(cfg, work, 1, "mesh B")
                csv.write_text("truncated")
                palace._level(cfg, work, 1, "mesh B")
                self.assertEqual(run.call_count, 4)
