"""Convert Antmicro's SI board and J22 VNA data. Requires sexpdata 1.0.2.

Run from the repository root with python importers/antmicro.py.
The pinned KiCad file uses only rectangular pads, circular arcs, straight
tracks, through vias and filled copper zones. No copper graphics are present.
"""
import csv
from datetime import datetime
import hashlib
from pathlib import Path
from urllib.request import urlopen

import gdstk
import numpy as np
import sexpdata
import yaml
from shapely import LineString, Point, box
from shapely.affinity import rotate

CASE = Path(__file__).resolve().parents[1] / "cases" / "antmicro_si_meander"
LAYERS = ["B.Cu", "In2.Cu", "In1.Cu", "F.Cu"]
UM = 1000


def parts(node, key):
    return [v for v in node if isinstance(v, list) and str(v[0]) == key]


def field(node, key):
    return parts(node, key)[0][1:]


def arc(track):
    # Three KiCad points determine the center and signed sweep.
    a, b, c = np.array([field(track, key) for key in ("start", "mid", "end")])
    v = np.array([b - a, c - a])
    center = a + np.linalg.solve(2 * v, (v ** 2).sum(axis=1))
    u = np.array([a, b, c]) - center
    start, _, stop = np.unwrap(np.arctan2(u[:, 1], u[:, 0]))
    # As in Shapely's default round buffers, use 16 chords per quadrant.
    theta = np.linspace(start, stop, 1 + int(np.ceil(abs(stop - start) * 32 / np.pi)))
    return center + np.linalg.norm(u[0]) * np.column_stack((np.cos(theta), np.sin(theta)))


def layout(board):
    lib = gdstk.Library()
    cell = lib.new_cell(CASE.name)
    outline, = parts(board, "gr_rect")
    left, top = field(outline, "start")
    right, bottom = field(outline, "end")
    cell.add(gdstk.rectangle((0, 0), ((right-left)*UM, (bottom-top)*UM), layer=100))
    copper = {layer: [] for layer in LAYERS}

    def polygon(points):
        return gdstk.Polygon((np.array(points) - [left, bottom]) * [UM, -UM])

    for zone in parts(board, "zone"):
        for fill in parts(zone, "filled_polygon"):
            layer, = field(fill, "layer")
            if layer in copper:
                copper[layer].append(polygon([p[1:] for p in field(fill, "pts")]))
    for track in parts(board, "segment") + parts(board, "arc"):
        path = (arc(track) if str(track[0]) == "arc" else
                [field(track, "start"), field(track, "end")])
        trace = LineString(path).buffer(field(track, "width")[0] / 2)
        copper[field(track, "layer")[0]].append(polygon(trace.exterior.coords))
    for fp in parts(board, "footprint"):
        x, y, *rotation = field(fp, "at")
        for pad in parts(fp, "pad"):
            layer = field(pad, "layers")[0]
            if layer not in copper:
                continue
            dx, dy, *angle = field(pad, "at")
            p = rotate(Point(x + dx, y + dy), -sum(rotation), origin=(x, y))
            w, h = np.array(field(pad, "size")) / 2
            r = (2 * min(w, h) * field(pad, "roundrect_rratio")[0]
                 if str(pad[3]) == "roundrect" else 0)
            shape = box(p.x-w+r, p.y-h+r, p.x+w-r, p.y+h-r).buffer(r)
            copper[layer].append(polygon(rotate(shape, -sum(angle), origin=p).exterior.coords))
    for via in parts(board, "via"):
        center = Point(field(via, "at"))
        land = polygon(center.buffer(field(via, "size")[0] / 2).exterior.coords)
        for shapes in copper.values():
            shapes.append(land)
        # A RapidMoM via has two contact faces. Each plated hole lands on
        # all four copper layers, so each dielectric gap gets its own span.
        outline = center.buffer(field(via, "drill")[0] / 2).exterior.coords
        for layer in range(len(LAYERS) - 1):
            barrel = polygon(outline)
            barrel.layer = len(LAYERS) + 1 + layer
            cell.add(barrel)
    for layer, shapes in enumerate(copper.values(), 1):
        cell.add(*gdstk.boolean(shapes, [], "or", layer=layer))
    lib.write_gds(CASE / "layout.gds", timestamp=datetime(2023, 11, 3))


def fetch(entry):
    data = urlopen(entry["path"], timeout=60).read()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(entry["path"])
    return data.decode("utf8")


if __name__ == "__main__":
    pcb, vna, _ = yaml.safe_load((CASE / "case.yaml").read_text())["source"]["files"]
    layout(sexpdata.loads(fetch(pcb)))
    rows = csv.reader(fetch(vna).splitlines())
    next(rows)
    with (CASE / "measured" / "j22.s1p").open("w", newline="\n") as out:
        out.write("! Antmicro gerber2ems meander_tight/vna.csv, J22\n# MHz S RI R 50\n")
        for row in rows:
            out.write(" ".join(row[:3]) + "\n")
