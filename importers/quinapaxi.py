"""Rebuild the five Quinapaxi Cabrera cases with python importers/quinapaxi.py PAPER.pdf.

The PDF URL is in SOURCE. The extraction uses PyMuPDF (tested with 1.27.2.3).
"""
import datetime
import hashlib
import math
import sys
from pathlib import Path
from typing import NamedTuple

import fitz
import gdstk
import yaml


PDF = "engproc-47-00011.pdf"
SHA256 = "209d63fd16b75b75658323bf09a0ae0d5c5a167ad258d40d331c24cea82422e6"
SOURCE = {
    "title": "Dielectric Characterization of PCB Laminate Materials Using Improved "
             "Capacitive Coupled Ring Resonators",
    "authors": ["Evelyn Quinapaxi Cabrera", "Aldrin Reyes Narvaez", "Hernan Barba Molina"],
    "url": "https://mdpi-res.com/d_attachment/engproc/engproc-47-00011/article_deploy/" + PDF,
    "doi": "10.3390/engproc2023047011",
    "citation": "Eng. Proc. 47(1), 11 (2023). Copyright 2023 by the authors. "
                "The layouts and data are adapted under https://creativecommons.org/licenses/by/4.0/.",
    "license": "CC-BY-4.0",
    "files": [{"path": PDF, "sha256": SHA256}],
}


class Ring(NamedTuple):
    panel: str
    radius_um: int  # Section 3
    board_px: int  # Figure 3, along the feed axis in the embedded 1261 x 437 image
    diameter_px: int  # Mean ring diameter along the same axis
    er: float  # Table 1
    tand: float
    axis_mhz: tuple[int, int]  # Figure 4 plot limits inferred from major ticks
    peak_mhz: int  # Table 2, measured column
    peak_db: float


RINGS = [
    Ring("a", 26480, 298, 182, 4.3975, 0.0139, (930, 1040), 981, -3.9679),
    Ring("b", 21180, 262, 146, 4.4673, 0.0216, (1150, 1330), 1230, -4.0239),
    Ring("c", 17650, 238, 122, 4.4601, 0.0174, (1390, 1570), 1476, -3.9519),
    Ring("d", 15130, 224, 107, 4.4606, 0.0180, (1615, 1840), 1722, -3.9608),
    Ring("e", 13240, 210, 95, 4.4140, 0.0208, (1850, 2115), 1974, -4.0899),
]
WIDTH = 2770  # Section 3, in um
GAP = 300
CORE = 1500
FOIL = 17
COPPER = 58e6  # Assumed smooth bulk copper


def measurements(ring, frame, trace):
    lo, hi = ring.axis_mhz
    # The first and last vertices are intersections with the -10 dB clipping edge.
    points = []
    for kind, a, b in trace["items"][1:]:
        if kind != "l":
            raise ValueError("Expected line segments in the measured trace")
        mhz = lo + (hi - lo) * (a.x - frame.x0) / frame.width
        db = -3 - 7 * (a.y - frame.y0) / frame.height
        points.append((round(mhz) * 1_000_000, db))
    peak, level = max(points, key=lambda p: p[1])
    if peak != ring.peak_mhz * 1_000_000 or round(level, 3) != round(ring.peak_db, 3):
        raise ValueError(f"Panel {ring.panel} disagrees with Table 2")
    return points


def layout(path, r, half):
    lib = gdstk.Library()
    cell = lib.new_cell(path.parent.name)
    cell.add(gdstk.rectangle((-half, -half), (half, half), layer=100))
    # Split the annulus into semicircles to avoid a self-touching GDS boundary.
    arc = math.pi / 6
    for angle, edge in [(0, half), (math.pi, -half)]:
        def sector(radius, span):
            return gdstk.ellipse((0, 0), radius + WIDTH / 2, radius - WIDTH / 2,
                                 angle - span, angle + span, tolerance=1, layer=1)

        cell.add(sector(r, math.pi / 2))
        coupling = r + WIDTH + GAP
        feed = gdstk.rectangle((math.copysign(coupling, edge), -WIDTH / 2),
                               (edge, WIDTH / 2))
        cell.add(*gdstk.boolean(sector(coupling, arc), feed, "or", layer=1))
    lib.write_gds(path, timestamp=datetime.datetime(2023, 12, 4))


def write_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False, width=100), encoding="ascii", newline="\n")


def write_case(ring, points):
    name = "quinapaxi_ring_" + ring.panel
    folder = Path(__file__).resolve().parents[1] / "cases" / name
    (folder / "measured").mkdir(parents=True, exist_ok=True)
    side_mm = round(2 * ring.radius_um * ring.board_px / ring.diameter_px / 1000)
    half = side_mm * 500
    layout(folder / "layout.gds", ring.radius_um, half)
    csv = "measured/figure4.csv"
    (folder / csv).write_text("frequency_hz,s21_db\n" + "".join(
        f"{f},{db:.3f}\n" for f, db in points), encoding="ascii", newline="\n")
    label = ring.panel.upper()
    write_yaml(folder / "stack.yaml", {
        "name": name,
        "title": f"FR4 with fitted dielectric parameters for ring {label}",
        "source": SOURCE,
        "boundaries": {"bottom": {"sigma_s_per_m": COPPER, "provenance": "assumed"}, "top": "open"},
        "lateral": "infinite",
        "dielectrics": [{
            "name": "FR4", "thickness_um": CORE, "er": ring.er, "tand": ring.tand,
            "model": "constant", "provenance": {"default": "fitted", "thickness_um": "reconstructed"},
        }],
        "conductors": [{
            "name": "TOP", "kind": "metal", "gds": [1, 0], "z_um": [CORE, CORE + FOIL],
            "sigma_s_per_m": COPPER, "provenance": {"default": "reconstructed", "sigma_s_per_m": "assumed"},
        }],
        "notes": "Section 3 specifies the core and copper thicknesses. Table 1 gives the authors' "
                 "CST fit to this same measurement, so the dielectric properties are not independent "
                 "of the reference. The model assumes smooth bare copper over an infinite ground plane.",
    })

    def ports(vertical):
        spec = ({"kind": "vertical", "from": "bottom_boundary", "to": "TOP"} if vertical else
                {"kind": "edge", "layer": "TOP", "reference": "bottom_boundary"})
        return [{"name": f"P{i}", **spec, "segment": [[x, -WIDTH // 2], [x, WIDTH // 2]], "z0_ohm": 50}
                for i, x in enumerate((-half, half), 1)]

    write_yaml(folder / "case.yaml", {
        "id": name,
        "title": f"Capacitively coupled microstrip ring {label}, {ring.radius_um / 1000:g} mm mean radius, FR4",
        "family": "resonator", "domain": "pcb", "source": SOURCE, "stack": "stack.yaml",
        "layout": {"file": "layout.gds", "provenance": "reconstructed", "outline_layer": [100, 0]},
        "ports": ports(False), "reference_ports": ports(True),
        "measurements": [{
            "label": "figure4", "file": csv, "quantity": "magnitude_db",
            "reference_plane": "The authors used SMA launches. The exact reference planes are unspecified.",
            "calibration": "The paper does not specify calibration or de-embedding.",
            "instrument": "Vector network analyzer (model unspecified)",
            "notes": f"Figure 4({ring.panel}) shows measured S21 in blue. The CSV retains the interior "
                     f"vector vertices, excluding both clipped ends. The axes span {ring.axis_mhz[0]} "
                     f"to {ring.axis_mhz[1]} MHz and -10 to -3 dB. Rounding to 1 MHz and 0.001 dB "
                     f"gives half-steps of 0.5 MHz and 0.0005 dB. Table 2 reports {ring.peak_mhz} MHz "
                     f"and {ring.peak_db:.4f} dB at the peak. The paper gives no VNA uncertainty or phase.",
        }],
        "band": {"f_min_hz": points[0][0], "f_max_hz": points[-1][0]},
        "notes": f"Section 3 gives the mean radius, 2.77 mm ring and feed widths and 0.3 mm gap. "
                 f"Figure 3({ring.panel}) gives an estimated {side_mm} mm square board from a "
                 f"{ring.board_px} px feed-axis length and a {ring.diameter_px} px mean ring diameter, "
                 "rounded to the nearest mm. The centered feeds end at the board edges. The layout "
                 "omits corner cuts and connectors. The coupling strips appear as wide as the feeds "
                 "and extend about 30 degrees on each side of the feed axis in Figure 3. Section 2 "
                 "discusses saturation at 30 degrees but does not state the fabricated aperture. "
                 "The authors fitted both dielectric parameters to this S21 trace. The fit may "
                 "include effects of the launches and VNA calibration.",
    })


def main(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Expected {SOURCE['url']} with SHA256 {SHA256}")
    with fitz.open(pdf) as paper:
        drawings = paper[4].get_drawings()
    traces = [d for d in drawings if d["color"] == (0, 0, 1) and len(d["items"]) > 1]
    for ring, trace in zip(RINGS, traces, strict=True):
        # The smallest background rectangle containing the blue peak is the axes box.
        regions = [d["rect"] for d in drawings if d["items"][0][0] == "re"
                   and d["rect"].contains(trace["rect"].tl)]
        frame = min(regions, key=lambda r: r.get_area())
        write_case(ring, measurements(ring, frame, trace))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
