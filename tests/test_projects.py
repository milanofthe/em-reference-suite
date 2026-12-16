"""Contracts between source data, generated projects and the measurement reader."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emref import model3d
from emref.case import Measurement, iter_cases, load_case
from emref.rapidmom import project

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None


class Measurements(unittest.TestCase):
    def test_partial_magnitudes_preserve_only_observed_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.csv"
            m = Measurement("trace", p, {"quantity": "magnitude_db"})
            p.write_text("frequency_hz,s21_db\n1,-3\n2,-4\n")
            f, values = m.magnitudes()
            np.testing.assert_array_equal(f, [1, 2])
            self.assertEqual(list(values), ["S21"])
            np.testing.assert_array_equal(values["S21"], [-3, -4])
            with self.assertRaises(ValueError):
                m.network()
            for row in ("1,-5", "2,nan", "2", "2,-3,4"):
                p.write_text(f"frequency_hz,s21_db\n1,-3\n{row}\n")
                with self.assertRaises(ValueError):
                    m.magnitudes()

    @unittest.skipUnless(tomllib, "TOML parser requires Python 3.11")
    def test_projects_cover_measured_samples_and_ports(self):
        for case in iter_cases():
            with self.subTest(case=case.id):
                spec = tomllib.loads(project(case))
                layout = case.directory / spec["layout"]["gds"]
                self.assertTrue(layout.samefile(case.gds_path))
                ports = case.ports()
                series = len(ports) == 2 and all(p.reference == "common_node" for p in ports)
                count = 1 if series else len(ports)
                self.assertEqual(len(spec["port"]), count)
                self.assertTrue(spec["output"]["touchstone"].endswith(f".s{count}p"))
                sweep = spec["sweep"]
                f = (sweep["frequencies"] if "frequencies" in sweep
                     else np.linspace(*sweep["band"], sweep["points"]))
                self.assertTrue(np.all(np.diff(f) > 0))
                if case.measurements():
                    lo, hi = case.band
                    measured = np.unique(np.concatenate([m.frequencies() for m in case.measurements()]))
                    np.testing.assert_allclose(f, measured[(measured >= lo) & (measured <= hi)],
                                               rtol=1e-12, atol=0)

    @unittest.skipUnless(tomllib, "TOML parser requires Python 3.11")
    def test_comparison_matches_lumped_ports_and_palace_samples(self):
        for name in ("ihp_sg13g2_line880", "hatab_megtron7_step30_1p0mm"):
            with self.subTest(case=name):
                case = load_case(name)
                out = case.directory / "build"
                spec = tomllib.loads(project(case, reference_ports=True, directory=out))
                self.assertEqual((out / spec["layout"]["gds"]).resolve(), case.gds_path.resolve())
                for port, p in zip(spec["port"], model3d.build(case).ports, strict=True):
                    self.assertEqual((port["name"], port["z0"]), (p.name, p.z0_ohm))
                    self.assertFalse(port.get("calibrated", False))
                    segment = [list(c[:2]) for c in p.corners[:2]]
                    if p.minus == "bottom_boundary":
                        self.assertEqual(port["kind"], "grounded")
                        self.assertEqual((port["metal"], port["at"]), (p.plus, segment))
                    else:
                        self.assertEqual(port["kind"], "between")
                        self.assertEqual(port["plus"], {"metal": p.plus, "at": segment})
                        self.assertEqual(port["minus"], {"metal": p.minus, "at": segment})
                sweep = spec["sweep"]
                for ref in case.references():
                    if ref.solver == "palace":
                        np.testing.assert_allclose(np.linspace(*sweep["band"], sweep["points"]),
                                                   ref.network().f, rtol=1e-12, atol=0)

    def test_comparison_requires_vertical_ports(self):
        with self.assertRaisesRegex(ValueError, "vertical"):
            project(load_case("ihp_sg13g2_l2n0"), reference_ports=True)
