"""The derivation, as a binary tree.

Every answer this tab gives is text *and* a tree, and the tree is not decoration
— it is the same answer with the reasoning left in. Text can say "you are
credited with distributed consensus"; only the tree can show that the credit
came through Raft, from a repository, at one inferential hop, while the sibling
branch that would have reached Byzantine fault tolerance was cut.

## Why binary, when the graph is not

A profile is n-ary and irregular: a skill has however many pieces of evidence it
has. Rendering that as a general tree gives you a hairball with no stable
geometry — nodes jump between renders, the depth axis stops meaning anything,
and there is no clean way to animate a traversal.

The fix is the **left-child / right-sibling transform**, which is the standard,
lossless way to represent any ordered forest as a binary tree:

    left  edge  = "descend into this"     (first child)
    right edge  = "and also, at my level" (next sibling)

    skill                     skill
    ├── evidence A     ->     └left── evidence A
    ├── evidence B                     └right── evidence B
    └── evidence C                              └right── evidence C

Nothing is discarded and nothing is invented; the two edge kinds carry the two
relationships that were already in the graph. What it buys is that the result is
a genuine binary tree, so the layout can be the textbook one — in-order
traversal assigns x, depth assigns y — which is guaranteed non-overlapping,
stable between renders, and walks in a single well-defined order that an
animation can follow.

## Truncation is visible

`MAX_NODES` is a real limit and it is reported rather than applied quietly. A
tree that dropped eleven pieces of evidence and does not say so is claiming the
profile is smaller than it is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Past this the picture stops being readable. Chosen against the widest real
# profile shape — one cluster, eight skills, four proofs each — plus headroom.
MAX_NODES = 96

# How many children any one node may show before the rest are folded into a
# single "+n more" node. Depth is what makes an LC-RS tree unreadable, and a
# node with fourteen siblings is fourteen levels of right-spine.
MAX_FANOUT = 5


@dataclass
class Node:
    """A node of the n-ary derivation, before binarisation."""

    id: str                    # unique within this tree; may be path-prefixed
    label: str
    kind: str                  # root | cluster | skill | evidence | artifact | more
    #: The graph key this node stands for, unprefixed — `skill:kubernetes`,
    #: `evidence:github:a1f3:0`. Distinct from `id` because the same skill can
    #: appear under two clusters and needs two ids but one identity: clicking a
    #: citation in the prose lights every node that *is* that thing.
    key: str = ""
    detail: str = ""
    score: float = 0.0
    hops: int = 0
    tier: str | None = None
    inferred: bool = False
    refused: bool = False
    href: str | None = None
    children: list["Node"] = field(default_factory=list)

    def add(self, child: "Node") -> "Node":
        self.children.append(child)
        return child


def _payload(node: Node, edge: str) -> dict:
    return {
        "id": node.id,
        "key": node.key or node.id,
        "label": node.label,
        "kind": node.kind,
        "detail": node.detail,
        "score": round(node.score, 3),
        "hops": node.hops,
        "tier": node.tier,
        "inferred": node.inferred,
        "refused": node.refused,
        "href": node.href,
        # How this node hangs off its parent in the binary tree. The renderer
        # draws the two differently, because they mean different things.
        "edge": edge,
        "left": None,
        "right": None,
    }


def binarise(root: Node, *, max_nodes: int = MAX_NODES) -> dict:
    """Left-child / right-sibling. Returns the binary tree plus a report.

    The budget is spent breadth-first over the *original* tree rather than
    depth-first over the binary one: running out of room should cost the least
    important evidence of the last skill, not every skill after the third.
    """
    counted = _budget(root, max_nodes)

    def convert(node: Node, siblings: list[Node], index: int, edge: str) -> dict:
        out = _payload(node, edge)
        kids = [c for c in node.children if id(c) in counted]
        if kids:
            out["left"] = convert(kids[0], kids, 0, "child")
        if index + 1 < len(siblings):
            nxt = [s for s in siblings[index + 1 :] if id(s) in counted]
            if nxt:
                out["right"] = convert(nxt[0], nxt, 0, "sibling")
        return out

    tree = convert(root, [root], 0, "root")
    total = _count(root)
    return {
        "tree": tree,
        "nodes": len(counted),
        "truncated": max(total - len(counted), 0),
        "max_nodes": max_nodes,
    }


def _count(node: Node) -> int:
    return 1 + sum(_count(c) for c in node.children)


def _budget(root: Node, max_nodes: int) -> set[int]:
    """Which nodes survive, breadth-first. Identity-keyed: labels repeat."""
    keep: set[int] = {id(root)}
    queue: list[Node] = [root]
    while queue and len(keep) < max_nodes:
        node = queue.pop(0)
        for child in node.children:
            if len(keep) >= max_nodes:
                break
            keep.add(id(child))
            queue.append(child)
    return keep


def fold(children: list, *, limit: int = MAX_FANOUT, noun: str = "more") -> list:
    """Keep the first `limit`, and say out loud how many were folded away.

    Takes and returns whatever the composer is iterating — `Credit`, `Proof`,
    `Mastery` — with at most one `Node` sentinel appended. Composers test for
    that sentinel with `isinstance`, which keeps the folding rule in one place
    instead of once per composer.
    """
    if len(children) <= limit:
        return children
    hidden = len(children) - limit
    tail = Node(
        id=f"more-{id(children[0])}",
        label=f"+{hidden} {noun}",
        kind="more",
        detail=f"{hidden} not shown — the answer above counts all of them.",
    )
    return [*children[:limit], tail]


# --- composers ----------------------------------------------------------------
#
# One per shape of answer. They exist here rather than in `answer.py` because
# they are all decisions about what the picture should say, and keeping them
# together is what stops four subtly different ideas of "a skill node" existing.


def _skill_node(credit, *, prefix: str = "") -> Node:
    return Node(
        id=f"{prefix}{credit.skill_key}",
        key=credit.skill_key,
        label=credit.label,
        kind="skill",
        detail=credit.basis,
        score=credit.mastery,
        hops=credit.hops,
        inferred=credit.is_inferred,
        href=f"/skill/{credit.skill_key}",
    )


def _proof_node(proof, *, prefix: str = "") -> Node:
    node = Node(
        id=f"{prefix}{proof.evidence_key}",
        key=proof.evidence_key,
        label=_clip(proof.claim, 78),
        kind="evidence",
        detail=proof.why_strong,
        score=proof.score,
        hops=proof.via_hops,
        tier=proof.tier,
        inferred=proof.via_hops > 0,
    )
    if proof.artifact_title:
        node.add(
            Node(
                id=f"{prefix}{proof.artifact_key or proof.evidence_key}-art",
                key=proof.artifact_key or "",
                label=_clip(proof.artifact_title, 60),
                kind="artifact",
                detail=proof.source_kind or "",
                href=proof.external_url,
                score=proof.score,
            )
        )
    return node


def for_skill(skill_label: str, skill_key: str, proofs: list, *, refusal=None) -> Node:
    """One skill at the root, its evidence hanging beneath, strongest first."""
    root = Node(
        id=skill_key,
        key=skill_key,
        label=skill_label,
        kind="root",
        detail=f"{len(proofs)} piece{'' if len(proofs) == 1 else 's'} of evidence",
        refused=refusal is not None,
        score=1.0,
    )
    if refusal is not None:
        root.detail = refusal.reason
        root.hops = refusal.hops
        root.inferred = True
    for proof in fold(proofs, noun="pieces of evidence"):
        root.children.append(
            proof if isinstance(proof, Node) else _proof_node(proof)
        )
    return root


def for_credits(credits: list, proofs_by_skill: dict, *, refused: list | None = None,
                title: str = "You") -> Node:
    """Skills at the first level, each one's best evidence beneath it."""
    root = Node(id="you", label=title, kind="root", score=1.0,
                detail=f"{len(credits)} skill{'' if len(credits) == 1 else 's'} credited")
    for credit in fold(credits, noun="skills"):
        if isinstance(credit, Node):      # the "+n more" sentinel from fold()
            root.children.append(credit)
            continue
        node = _skill_node(credit)
        for proof in fold(proofs_by_skill.get(credit.skill_key, [])[:3], limit=3,
                          noun="pieces of evidence"):
            node.children.append(
                proof if isinstance(proof, Node) else _proof_node(proof, prefix=f"{credit.skill_key}/")
            )
        root.children.append(node)

    for refusal in fold(refused or [], limit=3, noun="refusals"):
        if isinstance(refusal, Node):
            root.children.append(refusal)
            continue
        root.children.append(
            Node(
                id=f"refused-{refusal.skill_key}",
                key=refusal.skill_key,
                label=refusal.label,
                kind="skill",
                detail=refusal.reason,
                score=refusal.mastery,
                hops=refusal.hops,
                inferred=True,
                refused=True,
            )
        )
    return root


def for_shape(shape, *, title: str = "You") -> Node:
    """Clusters at the first level, their skills beneath. The identity answer."""
    root = Node(
        id="you", label=title, kind="root", score=1.0, detail=shape.headline()
    )
    for cluster in fold(shape.spine or shape.clusters, noun="clusters"):
        if isinstance(cluster, Node):
            root.children.append(cluster)
            continue
        node = Node(
            id=f"cluster:{cluster.cluster}",
            key=f"cluster:{cluster.cluster}",
            label=cluster.label,
            kind="cluster",
            detail=f"{cluster.weight:.0%} of what you're credited with"
                   + (f" · {cluster.evidence_count} piece"
                      f"{'' if cluster.evidence_count == 1 else 's'} of evidence"
                      if cluster.evidence_count else ""),
            score=cluster.weight,
        )
        for credit in fold(cluster.skills, limit=4, noun="skills"):
            node.children.append(
                credit if isinstance(credit, Node)
                else _skill_node(credit, prefix=f"{cluster.cluster}/")
            )
        root.children.append(node)
    return root


def for_snapshot(diff, *, label: str) -> Node:
    """Then on the left, what has happened since on the right."""
    then = diff.then
    root = Node(
        id="asof",
        label=label or str(then.at.date()),
        kind="root",
        score=1.0,
        detail=f"{then.evidence_total} piece"
               f"{'' if then.evidence_total == 1 else 's'} of evidence, "
               f"{then.citable_count} checkable",
    )

    had = Node(id="had", label="what you had then", kind="cluster",
               detail=f"{len(then.skills)} skill{'' if len(then.skills) == 1 else 's'}",
               score=0.9)
    for m in fold(then.skills[:6], noun="skills"):
        had.children.append(
            m if isinstance(m, Node) else Node(
                id=f"then/{m.skill_key}", key=m.skill_key, label=m.label, kind="skill",
                detail="stated directly" if not m.is_inferred
                       else f"inferred, {m.nearest_hop} hop"
                            f"{'' if m.nearest_hop == 1 else 's'}",
                score=m.mastery, hops=m.nearest_hop, inferred=m.is_inferred,
                href=f"/skill/{m.skill_key}",
            )
        )
    root.children.append(had)

    if diff.gained:
        since = Node(id="since", label="added since", kind="cluster",
                     detail=f"{len(diff.gained)} new", score=0.8)
        for m in fold(diff.gained[:6], noun="skills"):
            since.children.append(
                m if isinstance(m, Node) else Node(
                    id=f"gained/{m.skill_key}", key=m.skill_key, label=m.label, kind="skill",
                    detail="not credited then", score=m.mastery,
                    hops=m.nearest_hop, inferred=m.is_inferred,
                    href=f"/skill/{m.skill_key}",
                )
            )
        root.children.append(since)

    if diff.lost:
        gone = Node(id="lost", label="no longer credited", kind="cluster",
                    detail=f"{len(diff.lost)} dropped", score=0.4, refused=True)
        for m in fold(diff.lost[:4], limit=4, noun="skills"):
            gone.children.append(
                m if isinstance(m, Node) else Node(
                    id=f"lost/{m.skill_key}", key=m.skill_key, label=m.label, kind="skill",
                    detail="the evidence behind it was retired",
                    score=m.mastery, refused=True, inferred=m.is_inferred,
                )
            )
        root.children.append(gone)

    return root


def empty(message: str = "nothing to draw yet") -> dict:
    """A valid tree for the case where there is nothing. The renderer needs one."""
    return binarise(Node(id="empty", label=message, kind="root", detail=""))


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
