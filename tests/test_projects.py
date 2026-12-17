"""Contracts between source data, generated projects and the measurement reader."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from emref import model3d
from emref.case import SourceData, iter_cases, load_case
from emref.rapidmom import project
from emref.validate import check_ports, check_source_data, check_sources

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None


class Measurements(unittest.TestCase):
    def test_published_data_have_their_own_provenance_and_impedance(self):
        c = load_case("sparx160_bpf")
        data, = c.simulations()
        self.assertTrue(data.simulated)
        self.assertNotIn(data, c.measurements())
        c.raw["simulations"][0]["source_file"] = "missing.s2p"
        self.assertTrue(check_sources(c))
        c.raw["ports"][0]["z0_ohm"] *= 2
        self.assertTrue(check_source_data(c)[0])

    def test_coplanar_sheet_spans_an_open_gap(self):
        c = load_case("sparx160_core")
        p = next(p for p in c.ports() if p.kind == "coplanar")
        layers, _ = c.geometry()
        self.assertEqual(p.coplanar_direction(), (1, 0, 0))
        self.assertFalse(check_ports(c, [p], layers))
        reversed_edge = replace(p, target_segment=p.target_segment[::-1])
        self.assertTrue(check_ports(c, [reversed_edge], layers))
        layers[p.layer].append(p.segment + p.target_segment[::-1])
        self.assertTrue(check_ports(c, [p], layers))

    def test_partial_magnitudes_preserve_only_observed_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.csv"
            m = SourceData("trace", p, {"quantity": "magnitude_db"})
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
    def test_projects_cover_source_samples_and_ports(self):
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
                if case.source_data():
                    lo, hi = case.band
                    samples = np.unique(np.concatenate([m.frequencies() for m in case.source_data()]))
                    np.testing.assert_allclose(f, samples[(samples >= lo) & (samples <= hi)],
                                               rtol=1e-12, atol=0)

    @unittest.skipUnless(tomllib, "TOML parser requires Python 3.11")
    def test_comparison_matches_lumped_ports_and_palace_samples(self):
        for name in ("ihp_sg13g2_line880", "hatab_megtron7_step30_1p0mm", "sparx160_core"):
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
                        target = [list(c[:2]) for c in p.corners[3:1:-1]]
                        self.assertEqual(port["plus"], {"metal": p.plus, "at": target})
                        self.assertEqual(port["minus"], {"metal": p.minus, "at": segment})
                    delta = np.subtract(p.corners[3], p.corners[0])
                    np.testing.assert_allclose(p.direction, delta / np.linalg.norm(delta))
                sweep = spec["sweep"]
                for ref in case.references():
                    if ref.solver == "palace":
                        np.testing.assert_allclose(np.linspace(*sweep["band"], sweep["points"]),
                                                   ref.network().f, rtol=1e-12, atol=0)

    def test_comparison_requires_lumped_ports(self):
        with self.assertRaisesRegex(ValueError, "vertical"):
            project(load_case("ihp_sg13g2_l2n0"), reference_ports=True)
