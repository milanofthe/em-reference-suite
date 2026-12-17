"""Generate a standalone RapidMoM project for the measurements or a Palace comparison."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.constants import c

from .case import Case, Port

# RapidMoM's documented mesh rule and the sweep and table tolerances of its
# example projects. The explicit cell uses the stated dielectric constants.
CELLS_PER_WAVELENGTH = 15
TOLERANCE_CELL_SHARE = 0.02
SWEEP_TOL = 1e-3
TABLE_TOL = 1e-4
PROJECT = "rapidmom.toml"


def _material(d: dict, band: tuple[float, float], notes: list[str]) -> str:
    er, loss = d["er"], d["tand"]
    sigma = d.get("sigma_s_per_m", 0)
    if sigma:
        if loss:
            raise ValueError(f"{d['name']} has both dielectric and conductive losses")
        return f'model = "conductive", eps_r = {er}, sigma = {sigma}'
    if not loss:
        return f'model = "lossless", eps_r = {er}'
    freq = d.get("f_ref_hz")
    if freq is None:
        freq = sum(band) / 2
        notes.append(f"The loss tangent of {d['name']} is specified without a frequency. "
                     f"The dispersion model uses the band centre ({freq:g} Hz).")
    params = f'model = "djordjevic_sarkar", eps_r = {er}, tan_d = {loss}, freq = {freq}'
    for key, name in (("f_low_hz", "f1"), ("f_high_hz", "f2")):
        if key in d:
            params += f", {name} = {d[key]}"
    return params


def _ports(ports: list[Port], notes: list[str]) -> tuple[list[str], int]:
    def contact(p):
        return f'{{ metal = {json.dumps(p.layer)}, at = {json.dumps(p.target_segment or p.segment)} }}'

    if len(ports) == 2 and all(p.reference == "common_node" for p in ports):
        a, b = ports
        notes.append("The two terminals share a floating reference. The project computes "
                     "one series port. Compare its impedance with Z11 + Z22 - Z12 - Z21.")
        return ["", "[[port]]", f"name = {json.dumps(a.name + '-' + b.name)}",
                'kind = "between"', f"plus = {contact(a)}", f"minus = {contact(b)}"], 1
    lines = []
    if any(p.z0_ohm == "line" for p in ports):
        notes.append("The measurements use the line impedance. The project uses 50 ohms. "
                     "Renormalize before comparing S-parameters.")
    for p in ports:
        lines += ["", "[[port]]", f"name = {json.dumps(p.name)}"]
        if p.reference == "bottom_boundary":
            lines += ['kind = "grounded"', f"metal = {json.dumps(p.layer)}",
                      f"at = {json.dumps(p.segment)}"]
            if p.kind == "line":
                lines.append("calibrated = true")
        elif p.lumped:
            lines += ['kind = "between"', f"plus = {contact(p)}",
                      f"minus = {{ metal = {json.dumps(p.reference)}, at = {json.dumps(p.segment)} }}"]
        else:
            raise ValueError(f"Unsupported reference for {p.name}: {p.reference}")
        if p.deembed_um:
            notes.append(f"The simulated plane for {p.name} is at the drawn edge. "
                         f"The measured plane is {p.deembed_um:g} um inside it.")
        if p.z0_ohm != "line":
            lines.append(f"z0 = {p.z0_ohm}")
    return lines, len(ports)


def _sweep(case: Case, reference_ports: bool) -> list[str]:
    lo, hi = case.band
    if reference_ports:
        # Both solvers can run independently, before the reference is available.
        from .solvers.palace import FREQ_POINTS
        return [f"band = [{lo}, {hi}]", f"points = {FREQ_POINTS}"]
    grids = [m.frequencies() for m in case.source_data()]
    if not grids:
        grids = [case.references()[0].network().f]
    freqs = np.unique(np.concatenate(grids))
    freqs = freqs[(freqs >= lo) & (freqs <= hi)]
    if len(freqs) >= 2 and np.allclose(freqs, np.linspace(lo, hi, len(freqs)), rtol=1e-12, atol=0):
        return [f"band = [{lo}, {hi}]", f"points = {len(freqs)}"]
    if len(freqs) < 2:
        raise ValueError(f"{case.id} needs at least two in-band samples")
    return ["frequencies = [", *[f"    {f:.15g}," for f in freqs], "]"]


def project(case: Case, *, reference_ports: bool = False, directory: Path | None = None) -> str:
    terminals = case.reference_ports() if reference_ports else case.ports()
    if reference_ports and any(not p.lumped for p in terminals):
        raise ValueError(f"{case.id} needs vertical or coplanar lumped ports for a Palace comparison")
    stack = case.stack
    layers, unknown = case.geometry()
    if unknown:
        raise ValueError(f"{case.id} has unmapped GDS layers {unknown}")
    notes = []
    lines = [f"name = {json.dumps(case.id)}", "", "[units]", 'length = "um"', "", "[stack]"]
    if stack.boundaries["top"] != "open":
        raise ValueError(f"{case.id} has a closed top")
    if stack.boundaries["bottom"] != "open":
        if isinstance(stack.boundaries["bottom"], dict):
            notes.append("The planar ground is a PEC. The stack specifies finite conductivity.")
        lines += ["", "[[stack.layer]]", 'name = "ground"', "z = 0", 'material = { model = "pec" }']
    if stack.raw.get("lateral") == "outline":
        notes.append("The dielectric layers extend beyond the board outline. Any PEC boundary is infinite.")
    # Extend the host material of a top-metal coating across the plane.
    spans = stack.dielectric_spans()
    for shell in stack.conformal:
        if shell["over"] not in layers:
            continue
        bottom, top = stack.shell_z(shell)
        host = next(d for d, z, end in spans if z <= bottom < end)
        if (host["er"], host["tand"]) != (shell["er"], shell["tand"]):
            raise ValueError(f"{case.id} has a coating distinct from its host")
        host["thickness_um"] += max(0, top - stack.height_um)
        notes.append(f"The {shell['name']} coating is planarized to the top of the shell.")
    for d, z, _ in stack.dielectric_spans():
        lines += ["", "[[stack.layer]]", f"name = {json.dumps(d['name'])}", f"z = {z:.12g}",
                  f"thickness = {d['thickness_um']:.12g}",
                  f"material = {{ {_material(d, case.band, notes)} }}"]
    for metal in stack.conductors:
        name = metal["name"]
        if name not in layers:
            continue
        lo, hi = stack.z(name)
        lines += ["", "[[stack.metal]]", f"name = {json.dumps(name)}", f"gds = {json.dumps(metal['gds'])}",
                  f"z = {lo:.12g}", f"thickness = {hi - lo:.12g}",
                  "rho = 0" if metal.get("pec") else f"sigma = {metal['sigma_s_per_m']}"]
        if metal["kind"] == "via":
            lines.append('model = "none/faces"')
    layout = case.raw["layout"]
    gds = layout["file"] if directory is None else Path(os.path.relpath(case.gds_path, directory)).as_posix()
    lines += ["", "[layout]", f"gds = {json.dumps(gds)}"]
    if "cell" in layout:
        lines.append(f"cell = {json.dumps(layout['cell'])}")
    ports, count = _ports(terminals, notes)
    er = max(d["er"] for d in stack.dielectrics)
    cell = c * 1e6 / (CELLS_PER_WAVELENGTH * case.band[1] * math.sqrt(er))
    # Limit the mesher's reading length to the terminal width even on
    # electrically short structures. Keep holes larger than the same outline tolerance.
    width = min(math.dist(*p.segment) for p in terminals)
    tolerance = min(cell, width) * TOLERANCE_CELL_SHARE
    lines += ports + ["", "[mesh]", f"cell = {cell:.12g}", f"tolerance = {tolerance:.12g}",
                      f"fill_holes = {tolerance:.12g}", "", "[sweep]", *_sweep(case, reference_ports),
                      f"tol = {SWEEP_TOL}", "", "[gf]", 'store = "rapidmom.gf"', f"tol = {TABLE_TOL}",
                      "", "[output]", f'touchstone = "rapidmom.s{count}p"', ""]
    command = f"rapidmom {case.id}" if reference_ports else "build"
    header = [f"# Generated from case.yaml and the stack by python -m emref {command}.",
              *("# " + note for note in notes)]
    return "\n".join(header + lines)
