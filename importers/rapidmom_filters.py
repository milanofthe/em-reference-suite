"""Rebuild the two filter layouts and magnitude tables from the inputs in case.yaml.

Run python importers/rapidmom_filters.py DATA_PCB WENG_CSV ALTIERI_PDF with
RapidMoM's data/pcb directory, the original Fig. 6 digitization and the arXiv
PDF. Only this importer requires PyMuPDF.
"""
import csv
import hashlib
import json
from argparse import ArgumentParser
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import fitz
import gdstk
import numpy as np
import yaml


CASES = Path(__file__).resolve().parents[1] / "cases"


def weng(data):
    """Keep the measurement columns. The other pair is an IE3D simulation."""
    rows = csv.DictReader(line for line in data.decode().splitlines() if not line.startswith("#"))
    for row in rows:
        yield int(Decimal(row["f_GHz"]) * 10**9), row["s11_measured"], row["s21_measured"]


def altieri(data):
    """Read the measured marker centres of Fig. 14, printed page 14."""
    with fitz.open(stream=data, filetype="pdf") as doc:
        paths = doc[15].get_drawings()
    # The major grid spans 3 to 4.4 GHz horizontally and -40 to 0 dB vertically.
    xs = [line[1].x for line in paths[1]["items"]]
    ys = [line[1].y for line in paths[3]["items"]]
    for reflection, transmission in zip(paths[13:38], paths[38:63], strict=True):
        centres = []
        for marker in (reflection, transmission):
            rect = marker["rect"]
            centres.append(((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2))
        (x, y11), (other_x, y21) = centres
        if not np.isclose(x, other_x):
            raise ValueError("The two markers are at different frequencies")
        # The last pair lies beyond the final labelled tick at 4.4 GHz.
        mhz = round(3000 + (x - xs[0]) * 1400 / (xs[-1] - xs[0]))
        db = (ys[-1] - np.array([y11, y21])) * 40 / (ys[0] - ys[-1])
        yield mhz * 10**6, f"{db[0]:.1f}", f"{db[1]:.1f}"


def rebuild(case_id, geometry, readings, extract):
    case = CASES / case_id
    meta = yaml.safe_load((case / "case.yaml").read_text())

    def verified(path, source):
        data = path.read_bytes()
        if path.suffix != ".pdf":
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"{path} differs from {source['path']}")
        return data

    layout, table = meta["source"]["files"]
    board = json.loads(verified(geometry, layout))
    rows = list(extract(verified(readings, table)))
    lib = gdstk.Library()
    cell = lib.new_cell(case_id)
    for trace in board["traces"]:
        cell.add(gdstk.Polygon(np.asarray(trace["polygon"]) * 1e6, layer=1))
    lib.write_gds(case / meta["layout"]["file"], timestamp=datetime(2000, 1, 1))
    output = case / meta["measurements"][0]["file"]
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["frequency_hz", "s11_db", "s21_db"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data_pcb", type=Path)
    parser.add_argument("weng_csv", type=Path)
    parser.add_argument("altieri_pdf", type=Path)
    args = parser.parse_args()
    rebuild("weng_wideband_bpf", args.data_pcb / "wideband_bpf.json", args.weng_csv, weng)
    rebuild("altieri_hairpin_bpf", args.data_pcb / "hairpin_bpf.json", args.altieri_pdf, altieri)
