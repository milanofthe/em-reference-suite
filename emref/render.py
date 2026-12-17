"""The two README figures of a case: the layout seen from the top, and the
source S-parameters with the 3D references on top.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style
from .case import Case, union
from .validate import converged


def layout(case: Case, path: Path) -> Path:
    style.setup()
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    stack = case.stack
    layers, _ = case.geometry()
    # Metals bottom-up so an underpass stays visible; vias on top, they are small.
    order = sorted(layers, key=lambda n: (stack.conductor(n)["kind"] == "via", stack.z(n)[0]))
    metals = [n for n in order if stack.conductor(n)["kind"] == "metal"]

    fig, ax = plt.subplots(figsize=style.FIG_SIZE)
    for name in order:
        if stack.conductor(name)["kind"] == "via":
            face, alpha = style.INK, 0.9
        else:
            face, alpha = style.SERIES[metals.index(name) % len(style.SERIES)], 0.85
        ax.add_collection(PolyCollection(layers[name], facecolors=face, edgecolors=face,
                                         linewidths=0.3, alpha=alpha, label=name))
    for poly in case.outline() or []:
        ax.add_collection(PolyCollection([poly], facecolors="none", edgecolors=style.INK,
                                         linewidths=0.8, label="board outline"))
    for p in case.ports():
        if p.deembed_um:
            plane = _shifted(p, layers[p.layer])
            ax.plot(*zip(*plane), color=style.INK, lw=1, ls="--", zorder=5)
        for segment in (p.segment, p.target_segment):
            if segment:
                ax.plot(*zip(*segment), color=style.INK, lw=3, solid_capstyle="butt", zorder=5)
        ax.plot(*p.midpoint, marker="o", ms=4, color=style.INK, zorder=5)
        ax.annotate(p.name, p.midpoint, textcoords="offset points", xytext=(5, -10),
                    color=style.INK, fontsize=style.FONT_SIZE)
    ax.autoscale_view()
    ax.margins(0.06)
    # A long line drawn to scale is a hairline. Beyond MAX_ASPECT the y axis is
    # stretched, and the label says by how much.
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    ratio = max((x1 - x0) / (y1 - y0), (y1 - y0) / (x1 - x0))
    stretch = ratio / MAX_ASPECT if ratio > MAX_ASPECT else 1.0
    wide = (x1 - x0) >= (y1 - y0)
    ax.set_aspect(stretch if wide else 1 / stretch)
    ax.set_xlabel("x [um]" + ("" if wide or stretch == 1 else f", stretched x{stretch:.0f}"))
    ax.set_ylabel("y [um]" + ("" if not wide or stretch == 1 else f", stretched x{stretch:.0f}"))
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=style.FONT_SIZE - 1)
    fig.tight_layout()
    style.save(fig, path, tight=True)
    plt.close(fig)
    return path


MAX_ASPECT = 3.0       # longest-to-shortest side of a layout plot


def _shifted(port, polygons) -> list[tuple[float, float]]:
    """The reference plane of a de-embedded line port: the segment moved by
    deembed_um along its normal, towards the metal."""
    from shapely.geometry import Point
    (ax, ay), (bx, by) = port.segment
    length = np.hypot(bx - ax, by - ay)
    nx, ny = (ay - by) / length, (bx - ax) / length
    mx, my = port.midpoint
    metal = union(polygons)
    if not metal.contains(Point(mx + nx * 1e-3 * length, my + ny * 1e-3 * length)):
        nx, ny = -nx, -ny
    d = port.deembed_um
    return [(ax + nx * d, ay + ny * d), (bx + nx * d, by + ny * d)]


def _curves(nports: int) -> list[tuple[int, int]]:
    """First column of S: reflection at port 1 and transmission from it. For a
    reciprocal structure this is the information a README row has room for."""
    return [(j, 0) for j in range(min(nports, 4))]


def sparams(case: Case, path: Path) -> Path:
    style.setup()
    import matplotlib.pyplot as plt

    f_min, f_max = case.band
    curves = [(m.network(), None, "", m.meta.get("parameter")) for m in case.measurements() if not m.magnitude_only]
    curves += [(s.network(), None, f" {s.label}", None) for s in case.simulations()]
    refs = case.references()
    curves += [(r.network(), style.SOLVER[r.solver], f" {r.solver}", None) for r in refs]
    if curves:
        fig, (mag, pha) = plt.subplots(2, 1, figsize=style.FIG_SIZE, sharex=True,
                                       gridspec_kw={"height_ratios": [3, 2]})
    else:
        fig, mag = plt.subplots(figsize=style.FIG_SIZE)
        pha = None
    traces = [m for m in case.measurements() if m.magnitude_only]
    for m in traces:
        f, data = m.magnitudes()
        for key, db in data.items():
            label = f"{key} {m.label}" if len(traces) > 1 else key
            mag.plot(f / 1e9, db, color=style.SERIES[(int(key[1]) - 1) % len(style.SERIES)],
                     marker=".", label=label)
    for net, solver_color, suffix, parameter in curves:
        keep = (net.f >= f_min) & (net.f <= f_max)
        f = net.f[keep] / 1e9
        for k, (i, j) in enumerate(_curves(net.nports)):
            s = net.s[keep, i, j]
            if parameter:
                k = (int(parameter[1]) - 1) % len(style.SERIES)
            color, ls = ((style.SERIES[k], "-") if solver_color is None
                         else (solver_color, style.DASHES[k]))
            mag.plot(f, 20 * np.log10(np.abs(s)), ls=ls, color=color,
                     label=parameter or f"S{i + 1}{j + 1}{suffix}")
            pha.plot(f, np.degrees(np.angle(s)), ls=ls, color=color)
    for ax in fig.axes:
        ax.grid(True)
        ax.set_xlim(f_min / 1e9, f_max / 1e9)
    mag.set_ylabel("|S| [dB]")
    if pha is not None:
        pha.set_ylabel("phase [deg]")
        pha.set_ylim(-180, 180)
        pha.set_yticks([-180, -90, 0, 90, 180])
    fig.axes[-1].set_xlabel("f [GHz]")
    mag.legend(loc="best", fontsize=style.FONT_SIZE - 1)
    title = {(True, False): "measured", (False, True): "3D references",
             (True, True): "measured (solid) and 3D references (dashed)"}
    pending = any(not converged(r.meta) for r in refs)
    if case.simulations():
        heading = "Measured and published simulation" if case.measurements() else "Published simulation"
        if refs:
            heading += " and 3D results (dashed)"
            if pending:
                heading += " (not converged)"
    elif pending:
        heading = "Measurement and 3D simulation (not converged)" if case.measurements() else "3D simulation (not converged)"
    else:
        heading = title[bool(case.measurements()), bool(refs)]
    mag.set_title(heading if curves else "Measured magnitude digitized from the paper", loc="left")
    fig.tight_layout()
    style.save(fig, path)
    plt.close(fig)
    return path

