"""SKY130 interconnect R and C per wire segment, from the PDK's own extraction data (no hand values).

Sheet resistance: skywater-pdk docs/rules/rcx/resistance-values.tsv (copied to docs/references/sky130_rcx/).
Capacitance: Magic tech file sky130A.tech (open_pdks, lines ~5324-5348): area and perimeter (fringe) capacitance
to substrate, and sidewall coupling to a neighbouring wire at the listed spacing.
An array wire has a neighbour line on both sides (the adjacent wordline / bitline), so it gets two sidewalls.
"""
from __future__ import annotations

# layer: (sheet ohm/sq, area aF/um^2, perimeter aF/um, sidewall aF/um, sidewall spacing um, min width um)
LAYERS = {
    "met1": (0.125, 25.78, 40.57, 44.0, 0.25, 0.14),
    "met2": (0.125, 17.5, 37.76, 50.0, 0.30, 0.14),
    "met3": (0.047, 12.37, 40.99, 74.0, 0.40, 0.30),     # Magic lines ~5373-5376
    "met4": (0.047, 8.42, 36.68, 94.0, 0.57, 0.30),      # ~5406-5408
    "met5": (0.029, 6.32, 38.85, 155.0, 0.50, 1.60),     # ~5443-5445 (thick top metal)
}


def wire_rc(layer: str, length_um: float, width_um: float | None = None) -> tuple[float, float]:
    """(R in ohm, C in F) of one straight array wire segment with neighbours on both sides at min spacing."""
    rs, ca, cp, cs, _, wmin = LAYERS[layer]
    w = width_um or wmin
    r = rs * length_um / w
    c_per_um = w * ca + 2 * cp + 2 * cs          # aF/um
    return r, c_per_um * length_um * 1e-18
