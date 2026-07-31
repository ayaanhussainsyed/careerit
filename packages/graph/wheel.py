"""The connections diagram: you in the middle, your sources around you.

Deliberately not a force simulation. With at most a handful of nodes a physics
layout is worse than a placed one — it wobbles, it settles differently every
visit, and it cannot guarantee that labels do not collide. Trigonometry gives a
stable, symmetrical figure that looks the same every time you open the page,
which is what "neat" means at this size.

Everything is computed server-side and rendered as plain SVG, so the diagram is
in the HTML: no request, no flash of nothing, and it still draws with JavaScript
turned off.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

W, H = 640.0, 340.0
CX, CY = W / 2, H / 2
RX, RY = 232.0, 118.0        # an ellipse, because the panel is wider than tall

HUB_R = 15.0
MIN_R, MAX_R = 7.0, 19.0


@dataclass(frozen=True)
class Spoke:
    kind: str
    label: str
    x: float
    y: float
    r: float
    found: int
    connected: bool
    label_anchor: str
    label_y: float


def layout(sources: list[dict]) -> list[Spoke]:
    """Place each source on an ellipse around the centre.

    `sources` is `[{kind, label, found, connected}]`. Connected ones are placed
    first so they take the readable positions — the sides, rather than directly
    above or below the hub where the label has to fight the spoke.
    """
    if not sources:
        return []

    ordered = sorted(sources, key=lambda s: (not s["connected"], -s["found"], s["label"]))
    biggest = max((s["found"] for s in ordered), default=0)
    n = len(ordered)

    spokes: list[Spoke] = []
    for i, source in enumerate(ordered):
        # Start at the left and go clockwise; the half-step keeps anything from
        # landing exactly on the vertical axis, where its label would sit on top
        # of its own spoke.
        angle = math.pi + (i + 0.5) * (2 * math.pi / n)
        x = CX + math.cos(angle) * RX
        y = CY + math.sin(angle) * RY

        share = (source["found"] / biggest) if biggest else 0.0
        radius = MIN_R + (MAX_R - MIN_R) * math.sqrt(share) if source["connected"] else MIN_R * 0.7

        spokes.append(Spoke(
            kind=source["kind"],
            label=source["label"],
            x=round(x, 1),
            y=round(y, 1),
            r=round(radius, 1),
            found=source["found"],
            connected=source["connected"],
            # Labels lean away from the hub so they never overlap it.
            label_anchor="end" if x < CX - 20 else "start" if x > CX + 20 else "middle",
            label_y=round(y + (radius + 15 if y >= CY else -radius - 9), 1),
        ))
    return spokes
