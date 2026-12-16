"""Run python importers/planar_bpf_bsf.py CHEN.pdf KUSAMA.pdf with the PDFs from case.yaml.

PyMuPDF is needed only for reading the published figures.
"""
import csv
import hashlib
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import fitz
import gdstk
import numpy as np
import yaml


CASES = Path(__file__).resolve().parents[1] / "cases"


def resonator():
    """Build the left loop in um using Sec. 4 and the dimension lines in Fig. 4."""
    span, height, gap = 20800, 18100, 200
    width, length = 1800, 22200
    inner_length, inner_width = 6800, 450
    outer_length, outer_width = 800, 700
    side = (span - gap) / 2
    top = height / 2
    # From the tap-side midpoint to the first bend, then across to the next bend.
    vertical = top - width / 2
    horizontal = side - width
    end = vertical - (length - vertical - horizontal)
    rect = gdstk.rectangle
    parts = [
        rect((0, -top), (width, top)),
        rect((width, -inner_width / 2), (width + inner_length, inner_width / 2)),
        rect((-outer_length, -outer_width / 2), (0, outer_width / 2)),
    ]
    for sign in (-1, 1):
        parts.extend([
            rect((0, sign * (top - width)), (side, sign * top)),
            rect((side - width, sign * end), (side, sign * top)),
        ])
    loop, = gdstk.boolean(parts, [], "or", layer=1)
    return loop, loop.copy().mirror((span / 2, 0), (span / 2, 1))


def measured(pdf):
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        photo, chart = doc[10].get_images()
        pix = fitz.Pixmap(doc, chart[0])
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    # The measured curves are red. The legend starts below both curves.
    red = (rgb[:370, :, 0] > 200) & (rgb[:370, :, 1] < 50)
    # The x ticks at 1 and 6 GHz are in columns 86 and 809. The y ticks at
    # 0 and -60 dB are in rows 18 and 555. Read the centres of both strokes.
    left, right = 86, 809
    for x in range(left, right + 1):
        rows = np.flatnonzero(red[:, x])
        breaks = np.flatnonzero(np.diff(rows) > 1)
        if len(breaks) != 1:
            continue
        top, bottom = np.split(rows, breaks + 1)
        # Between each pair of visible intersections the solid curve is higher.
        if 282 <= x <= 357 or 598 <= x <= 669:
            top, bottom = bottom, top
        mhz = round(1000 + (x - left) * 5000 / (right - left))
        db = (18 - np.array([np.median(top), np.median(bottom)])) * 60 / (555 - 18)
        yield mhz * 10**6, f"{db[0]:.1f}", f"{db[1]:.1f}"


def slotted_stub():
    """Figure 5e, n = 4 mm. All lengths are in um."""
    line, feed = 100000, 3000
    width, length = 19400, 15900
    neck, depth, clearance = 700, 4000, 700
    x = line / 2
    rect = gdstk.rectangle
    parts = [
        rect((0, 0), (line, feed)),
        rect((x - neck / 2, 0), (x + neck / 2, -depth)),
        rect((x - width / 2, -depth), (x + width / 2, -length)),
    ]
    for sign in (-1, 1):
        inside = x + sign * (neck / 2 + clearance)
        parts.append(rect((inside, -clearance), (x + sign * width / 2, -depth)))
    return gdstk.boolean(parts, [], "or", layer=1)


def kusama(pdf):
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        paths = doc[8].get_drawings()
    axes = paths[6]["rect"]

    def points(path):
        yield path["items"][0][1]
        for item in path["items"]:
            yield item[-1]

    # The purple pair extends beyond the clipping rectangle of Fig. 9.
    for a, b in zip(points(paths[13]), points(paths[14]), strict=True):
        if a.x > axes.x1:
            break
        if not np.isclose(a.x, b.x):
            raise ValueError("The two curves use different frequencies")
        mhz = round(5000 * (a.x - axes.x0) / axes.width)
        db = (axes.y0 - np.array([a.y, b.y])) * 40 / axes.height
        yield mhz * 10**6, f"{db[0]:.1f}", f"{db[1]:.1f}"


def rebuild(case_id, path, layout, extract):
    case = CASES / case_id
    meta = yaml.safe_load((case / "case.yaml").read_text())
    pdf = path.read_bytes()
    if hashlib.sha256(pdf).hexdigest() != meta["source"]["files"][0]["sha256"]:
        raise ValueError("The PDF differs from the source in case.yaml")
    rows = list(extract(pdf))
    lib = gdstk.Library()
    lib.new_cell(meta["id"]).add(*layout())
    lib.write_gds(case / meta["layout"]["file"], timestamp=datetime(2000, 1, 1))
    output = case / meta["measurements"][0]["file"]
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["frequency_hz", "s11_db", "s21_db"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("chen", type=Path)
    parser.add_argument("kusama", type=Path)
    args = parser.parse_args()
    rebuild("chen_dual_band_bpf", args.chen, resonator, measured)
    rebuild("kusama_slotted_bsf", args.kusama, slotted_stub, kusama)
