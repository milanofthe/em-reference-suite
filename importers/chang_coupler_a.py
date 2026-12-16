"""Run python importers/chang_coupler_a.py PDF with the article in case.yaml.

The importer requires PyMuPDF to read the vector coordinates from Fig. 6a.
"""
import csv
import hashlib
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import fitz
import gdstk
import yaml


CASE = Path(__file__).resolve().parents[1] / "cases" / "chang_coupler_a"


def quadrant():
    """Trace the upper right quadrant of Fig. 5a in um."""
    cross = 4470
    side = 1460
    feed = 2310
    arm = 4590
    inner = cross / 2 + 27370
    edge = inner + side + 19940
    base = (50920 - feed) / 2
    step = base + feed
    shoulder = step + 1800  # Photograph estimate documented in case.yaml.
    centre = 12420 / 2
    middle = centre + 10190
    outer = centre + 14660
    bend = outer + 9030 + feed
    tip = bend - 11010
    top = step + 12170

    traces = []

    def strip(x0, y0, x1, y1):
        traces.append(gdstk.rectangle((x0, y0), (x1, y1), layer=1))

    strip(0, 0, cross / 2, shoulder)
    strip(cross / 2, 0, inner, cross / 2)
    strip(inner, 0, inner + side, base)
    strip(0, shoulder, centre, shoulder + arm)
    strip(centre, step, outer, step + arm)
    strip(middle, base, outer, step)
    strip(outer, base, bend, base + arm)
    strip(bend, base, edge, step)
    strip(bend - feed, base + arm, bend, top)
    strip(tip - feed, top - feed, bend - feed, top)
    strip(tip - feed, top, tip, top - feed + 12170)
    return traces


def measured_paths(pdf):
    """Map the four solid paths onto the 1 MHz grid without filling clipped gaps."""
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        paths = doc[5].get_drawings()
    # The major ticks span 500 to 3000 MHz and 0 to -30 dB.
    grid = paths[206]["rect"]
    ticks = paths[207]["items"]
    left, right = ticks[5][1].x, ticks[0][1].x
    for index in (213, 219, 220, 214):  # Red S11, green S21, purple S31, blue S41.
        values = {}
        for _, start, end in paths[index]["items"]:
            for point in (start, end):
                if point.y <= grid.y1:
                    mhz = 500 + 2500 * (point.x - left) / (right - left)
                    db = -30 * (point.y - grid.y0) / grid.height
                    values[round(mhz)] = f"{db:.2f}"
        yield values


def rebuild(path):
    meta = yaml.safe_load((CASE / "case.yaml").read_text())
    pdf = path.read_bytes()
    if hashlib.sha256(pdf).hexdigest() != meta["source"]["files"][0]["sha256"]:
        raise ValueError(f"{path} differs from the article in case.yaml")
    curves = list(measured_paths(pdf))
    windows = (range(800, 1201, 5), range(2310, 2701, 5))
    for measurement, frequencies in zip(meta["measurements"], windows, strict=True):
        output = CASE / measurement["file"]
        output.parent.mkdir(exist_ok=True)
        with output.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["frequency_hz", "s11_db", "s21_db", "s31_db", "s41_db"])
            for mhz in frequencies:
                writer.writerow([mhz * 10**6, *(curve[mhz] for curve in curves)])

    lib = gdstk.Library()
    cell = lib.new_cell(meta["id"])
    quarter = quadrant()
    for sx in (-1, 1):
        for sy in (-1, 1):
            cell.add(*(trace.copy().scale(sx, sy) for trace in quarter))
    lib.write_gds(CASE / meta["layout"]["file"], timestamp=datetime(2000, 1, 1))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    rebuild(parser.parse_args().pdf)
