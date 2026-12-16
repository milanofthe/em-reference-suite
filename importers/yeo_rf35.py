"""Rebuild the three unloaded RF-35 layouts and their magnitude samples.

Yeo and Lee, Sensors 19 (2019), 4660, doi:10.3390/s19214660, CC BY 4.0.
Section 2 and Figure 1 give dimensions. Figure 11 gives the measurements.
The case manifests identify the exact source files and the reading uncertainty.
"""

from datetime import datetime
from pathlib import Path

import gdstk
import yaml

CASES = Path(__file__).resolve().parents[1] / "cases"
BOARD = 80000  # All lengths below are in um.
FEED = 1660


def layout(case, width, length, feed_length, gap, depth, slot=0, transformer=None):
    """The Figure 1 feed length stops at the near edge of the patch."""
    lib = gdstk.Library()
    cell = lib.new_cell(case.name)
    cell.add(gdstk.rectangle((-BOARD / 2, 0), (BOARD / 2, BOARD), layer=100))
    junction = feed_length + depth
    end = feed_length + length
    line, extent = transformer or (FEED, 0)
    step = junction - extent if transformer else feed_length
    metal = [gdstk.rectangle((-width / 2, feed_length), (width / 2, end)),
             gdstk.rectangle((-FEED / 2, 0), (FEED / 2, step))]
    if transformer:
        metal.append(gdstk.rectangle((-line / 2, step), (line / 2, feed_length)))

    cuts = []
    for side in (-1, 1):
        x = side * line / 2
        cuts.append(gdstk.rectangle((x, feed_length), (x + side * gap, junction)))

    if slot:
        # Both slots start 1 mm from the far edge and have a 1 mm trace width.
        unit = 1000
        outer = slot / 2
        cuts.append(gdstk.rectangle((-outer, end - unit), (outer, end - 2 * unit)))
        if transformer:
            # Figure 1c has two 9.5 mm arms per side and two 1 mm gaps.
            inner = outer - 9500
            for side in (-1, 1):
                for left, right, start, stop in (
                    (outer - unit, outer, 2, 3),
                    (inner, outer, 3, 4),
                    (inner, inner + unit, 4, 5),
                    (inner, outer, 5, 6),
                ):
                    cuts.append(gdstk.rectangle((side * left, end - start * unit),
                                                (side * right, end - stop * unit)))

    # Split the closed slot at the symmetry plane to keep GDS polygons simple.
    copper = gdstk.boolean(metal, cuts, "not", layer=1)
    if slot:
        copper = [p for half in gdstk.slice(copper, 0, "x") for p in half]
    cell.add(*copper)
    lib.write_gds(str(case / "layout.gds"), timestamp=datetime(2019, 1, 1))


def samples(case, panel, title, resonance, frame, mhz, floor_db, points):
    """Read the selected black stroke centers in the original 3392 x 2621 PNG."""
    left, top, right, bottom = frame
    low, high = mhz
    rows = ["frequency_hz,s11_db"]
    for x, y in points:
        f = low + (x - left) * (high - low) / (right - left)
        db = floor_db * (y - top) / (bottom - top)
        rows.append(f"{round(f * 10) * 100000},{db:.1f}")
    (case / "measured" / "unloaded.csv").write_text(
        "\n".join(rows) + "\n", encoding="ascii", newline="\n")


    # Allow four pixels for half the stroke width and one for the axis position.
    df = 5 * (high - low) / (right - left)
    dy = -5 * floor_db / (bottom - top)
    segment = [[-FEED // 2, 0], [FEED // 2, 0]]
    source = yaml.safe_load((CASES.parent / "stacks/yeo_rf35.yaml").read_text())["source"]
    source.update({
        "title": "Meander-Line Slot-Loaded High-Sensitivity Microstrip Patch Sensor Antenna "
                 "for Relative Permittivity Measurement",
        "citation": "Sensors 19 (2019), 4660. Copyright 2019 by the authors. The layouts and "
                    "data are adapted under https://creativecommons.org/licenses/by/4.0/.",
        "files": [
            {"path": "https://mdpi-res.com/d_attachment/sensors/sensors-19-04660/article_deploy/"
                     "sensors-19-04660.pdf",
             "sha256": "26900848ffa04a0e38fe0198e081bf38dcb20ab09935b83e2b10d34a684374c0"},
            {"path": "https://mdpi-res.com/sensors/sensors-19-04660/article_deploy/html/images/"
                     "sensors-19-04660-g011.png",
             "sha256": "bc03fbb55a3c2462c1dcf8b1b78c7124539fa06b76e47308d69e0bc08d0d14ad"},
        ],
    })
    manifest = {
        "id": case.name,
        "title": f"{title}, 2.5 GHz, RF-35",
        "family": "antenna",
        "domain": "pcb",
        "source": source,
        "stack": "yeo_rf35",
        "layout": {"file": "layout.gds", "provenance": "reconstructed", "outline_layer": [100, 0]},
        "ports": [{"name": "P1", "kind": "edge", "layer": "TOP", "reference": "bottom_boundary",
                   "segment": segment, "z0_ohm": 50}],
        "reference_ports": [{"name": "P1", "kind": "vertical", "from": "bottom_boundary",
                             "to": "TOP", "segment": [p.copy() for p in segment], "z0_ohm": 50}],
        "measurements": [{
            "label": "unloaded",
            "file": "measured/unloaded.csv",
            "quantity": "magnitude_db",
            "reference_plane": "Figure 7 shows a coaxial launch. The authors do not state the "
                               "reference plane. The model starts at the board edge.",
            "calibration": "The authors do not report the calibration or de-embedding.",
            "instrument": "Agilent N5230A",
            "notes": f"The CSV samples the unloaded black trace in Figure 11{panel} near the first "
                     "resonance. The importer maps manually selected stroke centers to the linear "
                     "axes of the publisher PNG. Five pixels (half a stroke plus axis placement) "
                     f"correspond to about {df:.1f} MHz and {dy:.2f} dB on the respective axes. "
                     "These are reading uncertainties. The paper gives no VNA uncertainty or phase. "
                     f"Section 4 reports the measured resonance at {resonance} MHz.",
        }],
        "band": {"f_min_hz": int(rows[1].split(",")[0]), "f_max_hz": int(rows[-1].split(",")[0])},
        "notes": f"The copper follows Section 2 and Figure 1{panel}. The inset width denotes "
                 "the clearance on each side of the feed. The connector is omitted.",
    }
    (case / "case.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=98),
                                    encoding="ascii", newline="\n")


def main():
    patch = CASES / "yeo_rf35_patch"
    slot = CASES / "yeo_rf35_slot"
    meander = CASES / "yeo_rf35_meander"
    for case in (patch, slot, meander):
        (case / "measured").mkdir(parents=True, exist_ok=True)
    layout(patch, 40000, 31900, 24500, 2800, 9000)
    layout(slot, 31800, 25400, 27300, 2300, 12000, slot=29800)
    layout(meander, 22000, 17600, 31200, 1500, 4000, slot=20000, transformer=(600, 18300))

    # Figure 11a-c. Pixel coordinates start at the upper left of the publisher PNG.
    samples(patch, "a", "Inset-fed rectangular patch", 2528, (255, 53, 1571, 1001), (2250, 2650), -30, [
        (970, 90), (1000, 98), (1020, 106), (1040, 119), (1070, 149),
        (1089, 176), (1099, 196), (1113, 236), (1124, 276), (1132, 316),
        (1141, 376), (1146, 406), (1154, 476), (1156, 506), (1162, 566),
        (1164, 586), (1166, 606), (1169, 620), (1176, 606), (1178, 586),
        (1184, 526), (1187, 506), (1192, 446), (1195, 426), (1203, 366),
        (1208, 336), (1220, 276), (1225, 256), (1232, 236), (1247, 196),
        (1257, 176), (1270, 156), (1300, 124), (1330, 107), (1380, 89), (1410, 85),
    ])
    samples(slot, "b", "Rectangular slot-loaded patch", 2509, (2010, 53, 3327, 1001), (1800, 2700), -20, [
        (2955, 72), (2970, 75), (2995, 88), (3005, 100), (3015, 129),
        (3024, 166), (3027, 186), (3030, 226), (3032, 256), (3036, 306),
        (3038, 356), (3041, 416), (3047, 467), (3049, 446), (3051, 386),
        (3052, 356), (3055, 306), (3057, 266), (3062, 206), (3065, 176),
        (3076, 126), (3085, 104), (3110, 81), (3125, 77), (3145, 73),
    ])
    samples(meander, "c", "Meander slot-loaded patch", 2506, (1132, 1343, 2450, 2290), (1500, 2600), -20, [
        (2295, 1365), (2305, 1370), (2314, 1387), (2322, 1427),
        (2326, 1467), (2330, 1527), (2332, 1587), (2335, 1696),
        (2338, 1637), (2340, 1627), (2343, 1517), (2346, 1467),
        (2351, 1417), (2358, 1387), (2365, 1371), (2370, 1370),
    ])


if __name__ == "__main__":
    main()
