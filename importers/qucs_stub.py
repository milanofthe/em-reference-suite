"""Rebuild the stub filter from the Qucs-RFlayout repository at the case commit.

Pass the repository root as the only argument. The schematic orders the line
segments by x position. Each tee occupies the full width of its shunt branch.
"""
from datetime import datetime
import hashlib
from pathlib import Path
import re
import shutil
import sys

import gdstk
import yaml

CASE = Path(__file__).resolve().parents[1] / "cases" / "qucs_five_stub"


def rebuild(root: Path):
    meta = yaml.safe_load((CASE / "case.yaml").read_text())
    for item in meta["source"]["files"]:
        path = root / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Unexpected revision of {path}")

    source = root / "test" / "stub"
    text = (source / "stub.sch").read_text()
    segments = []
    for line in text.splitlines():
        if line.strip().startswith("<MLIN "):
            x = int(line.split()[3])
            width, length = re.findall(r'"([0-9.]+) mm"', line)
            segments.append((x, float(width) * 1000, float(length) * 1000))
    segments.sort()
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = library.new_cell("FIVE_STUB")
    left = 0.0
    for i, (_, w, length) in enumerate(segments):
        if i % 2 == 0:
            right = left + length
            cell.add(gdstk.rectangle((left, -w / 2), (right, w / 2), layer=1))
        else:
            # At the tee the branch starts at the edge of the wider line.
            before, after = segments[i - 1][1], segments[i + 1][1]
            right = left + w
            top = max(before, after) / 2 + length
            mid = (left + right) / 2
            cell.add(gdstk.rectangle((left, -before / 2), (mid, top), layer=1))
            cell.add(gdstk.rectangle((mid, -after / 2), (right, top), layer=1))
        left = right
    if round(left, 3) != meta["ports"][1]["segment"][0][0]:
        raise ValueError("The right port is off the line")
    library.write_gds(CASE / "layout.gds", timestamp=datetime(2000, 1, 1))
    (CASE / "measured").mkdir(exist_ok=True)
    shutil.copyfile(source / "stub_measure.s2p", CASE / "measured" / "stub_measure.s2p")
    shutil.copyfile(root / "LICENSE", CASE / "LICENSE")


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]))
