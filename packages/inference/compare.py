"""Two professions, side by side — and whether they are related at all.

    your field (from the graph)  +  a profession you named
        │
        ├─ search ───────  both, independently, for what each asks for
        ├─ read ─────────  the pages, not the snippets
        ├─ profile ──────  skills, pay, outlook, entry, adjacent careers
        ├─ anchor ───────  every named skill mapped onto the ontology
        ├─ relate ───────  the overlap, computed — not asserted
        └─ join ─────────  which of either you can already prove

**Relatedness is computed, never asked for.** The obvious build is to hand two
job titles to a model and ask how close they are, and it would produce a fluent
number that changes between runs and cannot be checked. Instead every skill
either profession names is anchored onto `packages/graph/ontology` — the same
index that resolves "k8s" to Kubernetes — and the answer falls out of set
arithmetic over those keys: which skills both need, which clusters they share,
whether they sit in the same domain at all.

That makes "these are unrelated" a *finding* rather than an opinion. It also
makes it falsifiable, which is the property this whole product is arranged
around: the shared skills are named, so a reader who disagrees can look at the
list and see exactly what the claim rests on.

The model's job is narrower and is the part a model is good at: reading a dozen
pages and saying what each profession asks for, pays, and leads to. Anything it
says that cannot be anchored is still shown — the ontology does not know every
job in the world — it just does not count toward relatedness.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field as dc_field
from datetime import datetime, timezone

from packages.agents import client as agents
from packages.inference import field as field_mod
from packages.inference import hops, identity, market as market_mod, tree
from packages.ingest import store as ingest_store
from packages.market import fetch as fetch_mod
from packages.market import search as search_mod
from packages.retrieval import rewrite as rewrite_mod

logger = logging.getLogger(__name__)

#: Sources read per profession. Six each is enough for agreement to show and
#: keeps the single extraction prompt inside a sane budget.
SOURCES_EACH = 6
PAGE_BUDGET = 3_000

#: Skills profiled per profession, and adjacent careers branched off each.
MAX_SKILLS = 10
MAX_ADJACENT = 4

#: How much shared ontology surface counts as what. Jaccard over anchored skill
#: keys, so these are thresholds on a real ratio rather than on a model's
#: adjective.
CLOSE = 0.34
ADJACENT = 0.12
DISTANT = 0.02

#: Anchored skills needed on EACH side before a verdict is stated at all.
#:
#: A Jaccard over two items against two items is noise wearing a percentage. It
#: showed up immediately: data scientist against product manager anchored two
#: skills a side — the ontology has no vocabulary for "prioritisation" or
#: "strategic thinking" — they happened not to intersect, and the page announced
#: "unrelated", which is both wrong and stated with total confidence.
#:
#: Three a side is still thin, and it is the point at which a non-overlap is
#: more likely to be about the professions than about the ontology's coverage.
#: Below it the honest answer is that this was not measurable, which `unknown`
#: says and the prose explains.
MIN_ANCHORS = 3

OUTLOOKS = ("growing", "steady", "declining", "unknown")

_SCHEMA = {
    "type": "object",
    "properties": {
        "professions": {
            "type": "array",
            "description": "Exactly two, in the order given: slug 'a' then 'b'.",
            "items": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string", "enum": ["a", "b"]},
                    "title": {"type": "string", "description": "The profession, as the market names it."},
                    "summary": {
                        "type": "string",
                        "description": "One sentence on what the job actually is, "
                                       "day to day. Not a definition.",
                    },
                    "core_skills": {
                        "type": "array",
                        "description": "What this profession is asked for. Short "
                                       "names, two to four words.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "skill": {"type": "string"},
                                "why": {"type": "string", "description": "One clause."},
                                "sources": {"type": "array", "items": {"type": "integer"}},
                            },
                        },
                    },
                    "pay": {
                        "type": "object",
                        "properties": {
                            "range": {
                                "type": "string",
                                "description": "What the sources say, with the "
                                               "currency and region they said it "
                                               "for. Empty when none of them said.",
                            },
                            "note": {"type": "string", "description": "One clause of context."},
                            "sources": {"type": "array", "items": {"type": "integer"}},
                        },
                    },
                    "outlook": {
                        "type": "object",
                        "properties": {
                            "direction": {"type": "string", "enum": list(OUTLOOKS)},
                            "note": {"type": "string"},
                            "sources": {"type": "array", "items": {"type": "integer"}},
                        },
                    },
                    "entry": {
                        "type": "string",
                        "description": "How people actually get into this, in one clause.",
                    },
                    "adjacent": {
                        "type": "array",
                        "description": "Careers people move into from here. Real "
                                       "moves the sources describe, not every job "
                                       "sharing a word.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "why": {"type": "string", "description": "One clause: what carries over."},
                                "skills": {
                                    "type": "array",
                                    "description": "Two or three skills that carry over.",
                                    "items": {"type": "string"},
                                },
                            },
                        },
                    },
                },
            },
        },
        "differences": {
            "type": "array",
            "description": "Axes on which the two genuinely differ. Skip any axis "
                           "where they are the same — a row saying 'both need "
                           "communication' is a row nobody needed.",
            "items": {
                "type": "object",
                "properties": {
                    "axis": {
                        "type": "string",
                        "description": "What is being compared: 'day to day', "
                                       "'what you're measured on', 'entry route', "
                                       "'pay ceiling', 'who you work with'.",
                    },
                    "a": {"type": "string", "description": "One clause."},
                    "b": {"type": "string", "description": "One clause."},
                    "sources": {"type": "array", "items": {"type": "integer"}},
                },
            },
        },
    },
}


# --- shapes -------------------------------------------------------------------


@dataclass
class Skill:
    """One thing a profession asks for, anchored onto the ontology if possible."""

    name: str
    why: str = ""
    sources: list[int] = dc_field(default_factory=list)
    #: The ontology key this resolved to, or empty. Only anchored skills count
    #: toward relatedness — the arithmetic has to be over one vocabulary.
    key: str = ""
    label: str = ""
    cluster: str = ""
    #: From the person's own graph: 'held' | 'refused' | 'absent'.
    standing: str = "absent"
    mastery: float = 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name, "why": self.why, "sources": list(self.sources),
            "key": self.key, "label": self.label, "cluster": self.cluster,
            "standing": self.standing, "mastery": round(self.mastery, 2),
        }


@dataclass
class Adjacent:
    title: str
    why: str = ""
    skills: list[str] = dc_field(default_factory=list)

    def to_dict(self) -> dict:
        return {"title": self.title, "why": self.why, "skills": list(self.skills)}


@dataclass
class Profession:
    title: str
    summary: str = ""
    skills: list[Skill] = dc_field(default_factory=list)
    pay: dict = dc_field(default_factory=dict)
    outlook: dict = dc_field(default_factory=dict)
    entry: str = ""
    adjacent: list[Adjacent] = dc_field(default_factory=list)
    #: True when this is the field read off the person's own graph.
    is_yours: bool = False
    #: Where the field came from, when it is theirs: 'graph' | 'profile'.
    basis: str = ""

    @property
    def keys(self) -> set[str]:
        return {s.key for s in self.skills if s.key}

    @property
    def clusters(self) -> set[str]:
        return {s.cluster for s in self.skills if s.cluster}

    @property
    def held(self) -> list[Skill]:
        return [s for s in self.skills if s.standing == "held"]

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "summary": self.summary,
            "skills": [s.to_dict() for s in self.skills],
            "pay": dict(self.pay),
            "outlook": dict(self.outlook),
            "entry": self.entry,
            "adjacent": [a.to_dict() for a in self.adjacent],
            "is_yours": self.is_yours,
            "basis": self.basis,
            "held": len(self.held),
            "anchored": len(self.keys),
        }


@dataclass
class Relation:
    """How close the two are, and the evidence for saying so."""

    #: The figure the verdict is read off: `max(skill_overlap, cluster_overlap)`.
    #: See `relate` for why it is a max rather than a blend.
    overlap: float = 0.0
    #: Jaccard over anchored skill keys — the strong signal. Two professions
    #: asked for literally the same thing.
    skill_overlap: float = 0.0
    #: Jaccard over the clusters those skills belong to — the weak signal. Two
    #: professions asked for different things of the same kind.
    cluster_overlap: float = 0.0
    same_domain: bool = False
    shared: list[Skill] = dc_field(default_factory=list)
    only_a: list[Skill] = dc_field(default_factory=list)
    only_b: list[Skill] = dc_field(default_factory=list)
    verdict: str = "unknown"        # close | adjacent | distant | unrelated | unknown

    @property
    def headline(self) -> str:
        """Said in words, composed from the numbers. No model involved."""
        n = len(self.shared)
        if self.verdict == "unknown":
            return (
                f"Too few of these skills are in the ontology to measure how "
                f"close they are — {len(self.only_a) + n} anchored on one side, "
                f"{len(self.only_b) + n} on the other, and it takes "
                f"{MIN_ANCHORS} each. Everything below is still what the sources "
                f"said; the closeness figure is the part I won't guess at."
            )
        if self.verdict == "unrelated":
            return (
                "These two share nothing the ontology can see. Not a judgement "
                "about either — it means the skills one is asked for and the "
                "skills the other is asked for do not intersect at all."
            )
        shape = {
            "close": "These are close",
            "adjacent": "These are adjacent",
            "distant": "These are distant",
        }[self.verdict]
        # Which signal carried it is more use than the number. "No exact skill
        # in common but both are AI work" is a sentence somebody can act on;
        # "17% overlap" is not.
        if n:
            because = (
                f"{n} of the skills asked for are literally the same "
                f"({self.skill_overlap:.0%} of everything either needs)"
            )
        else:
            because = (
                f"they share no skill outright, but {self.cluster_overlap:.0%} of "
                f"the areas they draw on are the same kind of work"
            )
        return (
            f"{shape}: {because}"
            + (", and they sit in the same domain." if self.same_domain
               else ", in different domains.")
        )

    def to_dict(self) -> dict:
        return {
            "overlap": round(self.overlap, 3),
            "skill_overlap": round(self.skill_overlap, 3),
            "cluster_overlap": round(self.cluster_overlap, 3),
            "same_domain": self.same_domain,
            "verdict": self.verdict,
            "headline": self.headline,
            "shared": [s.to_dict() for s in self.shared],
            "only_a": [s.to_dict() for s in self.only_a],
            "only_b": [s.to_dict() for s in self.only_b],
        }


@dataclass
class Comparison:
    a: Profession
    b: Profession
    relation: Relation = dc_field(default_factory=Relation)
    differences: list[dict] = dc_field(default_factory=list)
    sources: list[search_mod.Result] = dc_field(default_factory=list)
    search: search_mod.SearchReport = dc_field(default_factory=search_mod.SearchReport)
    usage: agents.Usage = dc_field(default_factory=agents.Usage)
    model_used: bool = False
    ms: int = 0
    error: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.a.skills and not self.b.skills

    def to_dict(self) -> dict:
        return {
            "a": self.a.to_dict(),
            "b": self.b.to_dict(),
            "relation": self.relation.to_dict(),
            "differences": list(self.differences),
            "sources": [
                {"n": i, **r.to_dict()} for i, r in enumerate(self.sources, start=1)
            ],
            "search": self.search.to_trace(),
            "model_used": self.model_used,
            "ms": self.ms,
            "error": self.error,
            "tree": build_tree(self),
        }


# --- the pipeline -------------------------------------------------------------


def run(
    tenant_id: str,
    target: str,
    *,
    bundle: dict | None = None,
    now: datetime | None = None,
    on_stage=None,
) -> Comparison:
    """Compare the person's own field against a profession they named."""
    started = time.monotonic()

    def stage(name: str, detail: dict | None = None) -> None:
        if on_stage is None:
            return
        try:
            on_stage(name, detail or {})
        except Exception:  # noqa: BLE001
            pass

    # --- who they are, from the graph ---------------------------------------
    stage("field", {})
    adjudication = hops.adjudicate(tenant_id)
    shape = None
    if adjudication.credited:
        shape = identity.shape_of(
            adjudication, evidence_rows=ingest_store.evidence_rows(tenant_id, limit=None)
        )
    who = field_mod.detect(adjudication, shape=shape, profile=(bundle or {}).get("profile") or {})
    mine = who.role or "your field"
    theirs = " ".join((target or "").split())[:80]
    stage("field_known", {**who.to_dict(), "target": theirs})

    comparison = Comparison(
        a=Profession(title=mine, is_yours=True, basis=who.basis),
        b=Profession(title=theirs),
    )
    if not theirs:
        comparison.error = "Name a profession to compare against."
        return comparison

    # --- read both ----------------------------------------------------------
    year = str((now or datetime.now(timezone.utc)).year)
    stage("searching", {"provider": search_mod.provider_name(), "a": mine, "b": theirs})
    sources, report = _read_both(mine, theirs, year)
    comparison.sources = sources
    comparison.search = report
    stage("searched_web", {**report.to_trace(), "usable": len(sources)})

    if not sources:
        comparison.error = report.error or "no sources"
        comparison.ms = int((time.monotonic() - started) * 1000)
        return comparison

    # --- what each one is ---------------------------------------------------
    if agents.is_available():
        stage("profiling", {})
        try:
            _profile(comparison, sources)
            comparison.model_used = True
        except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
            logger.warning("comparison profiling fell back: %s", exc)
            stage("degraded", {"reason": str(exc)[:200]})
            comparison.error = f"Could not read the sources: {str(exc)[:160]}"

    # --- anchor, relate, join ------------------------------------------------
    stage("anchoring", {})
    for prof in (comparison.a, comparison.b):
        _anchor(prof)
        _join(prof, adjudication)

    comparison.relation = relate(comparison.a, comparison.b)
    comparison.ms = int((time.monotonic() - started) * 1000)
    stage("related", {
        "verdict": comparison.relation.verdict,
        "overlap": round(comparison.relation.overlap, 3),
        "shared": len(comparison.relation.shared),
    })
    return comparison


def _read_both(mine: str, theirs: str, year: str) -> tuple[list, search_mod.SearchReport]:
    """Search each profession separately, then merge, keeping both halves.

    Searched separately and capped separately on purpose. A single merged query
    set returns whatever ranks best across both, and the profession with the
    louder SEO presence takes every slot — which produces a confident comparison
    against six pages about one job and none about the other.
    """
    queries_a = [
        f"{mine} skills required {year}",
        f"{mine} salary and career outlook {year}",
    ]
    queries_b = [
        f"{theirs} skills required {year}",
        f"{theirs} salary and career outlook {year}",
        f"{theirs} vs {mine} career difference",
    ]

    found_a, report_a = search_mod.search_all(queries_a, per_query=5, cap=SOURCES_EACH)
    found_b, report_b = search_mod.search_all(queries_b, per_query=5, cap=SOURCES_EACH)

    seen, merged = set(), []
    for r in [*found_a[:SOURCES_EACH], *found_b[:SOURCES_EACH]]:
        if r.url in seen:
            continue
        seen.add(r.url)
        merged.append(r)

    merged = fetch_mod.enrich(merged, limit=len(merged))
    report = search_mod.SearchReport(
        provider=report_a.provider,
        queries=[*report_a.queries, *report_b.queries],
        results=len(merged),
        ms=report_a.ms + report_b.ms,
        error="" if merged else (report_a.error or report_b.error or "no results"),
    )
    return merged, report


def _profile(c: Comparison, sources: list) -> None:
    """One model pass over every page, producing both profiles and the diff."""
    blocks = [
        f"[{i}] {r.title} — {r.host}\n{r.text[:PAGE_BUDGET]}\n"
        for i, r in enumerate(sources, start=1)
    ]
    user = (
        f"PROFESSION A (this is the reader's own field, read from their "
        f"knowledge graph): {c.a.title}\n"
        f"PROFESSION B (the one they asked to compare against): {c.b.title}\n\n"
        f"SOURCES — cite these by number:\n\n" + "\n".join(blocks)
    )
    completion = agents.complete_json(agents.Stage.COMPARE, "compare", user, _SCHEMA)
    data = completion.data or {}
    c.usage = completion.usage

    by_slug = {}
    for row in (data.get("professions") or []):
        slug = (row.get("slug") or "").strip().lower()
        if slug in ("a", "b"):
            by_slug.setdefault(slug, row)

    n = len(sources)
    for slug, prof in (("a", c.a), ("b", c.b)):
        row = by_slug.get(slug) or {}
        # The title stays ours. `a` is read off the graph and `b` is what the
        # person typed; letting the model rename either means the comparison
        # quietly becomes about a job nobody asked about.
        prof.summary = market_mod.clip_words(row.get("summary") or "", 220)
        prof.entry = market_mod.clip_words(row.get("entry") or "", 200)
        prof.skills = [
            Skill(
                name=market_mod.clip_words(s.get("skill") or "", 48),
                why=market_mod.clip_words(s.get("why") or "", 150),
                sources=_cites(s.get("sources"), n),
            )
            for s in (row.get("core_skills") or [])
            if (s.get("skill") or "").strip()
        ][:MAX_SKILLS]
        prof.adjacent = [
            Adjacent(
                title=market_mod.clip_words(a.get("title") or "", 48),
                why=market_mod.clip_words(a.get("why") or "", 150),
                skills=[market_mod.clip_words(x, 40) for x in (a.get("skills") or [])][:3],
            )
            for a in (row.get("adjacent") or [])
            if (a.get("title") or "").strip()
        ][:MAX_ADJACENT]
        prof.pay = _fact(row.get("pay"), n, "range")
        prof.outlook = _fact(row.get("outlook"), n, "direction", allowed=OUTLOOKS)

    c.differences = [
        {
            "axis": market_mod.clip_words(d.get("axis") or "", 40),
            "a": market_mod.clip_words(d.get("a") or "", 200),
            "b": market_mod.clip_words(d.get("b") or "", 200),
            "sources": _cites(d.get("sources"), n),
        }
        for d in (data.get("differences") or [])
        if (d.get("axis") or "").strip() and (d.get("a") or "").strip()
    ][:8]


def _cites(values, n: int) -> list[int]:
    return [v for v in (values or []) if isinstance(v, int) and 1 <= v <= n][:4]


def _fact(row, n: int, main: str, allowed: tuple[str, ...] = ()) -> dict:
    """A sourced scalar — a pay range, an outlook. Dropped when uncited.

    Same rule as `market`: an unsourced figure about money is exactly the kind
    of confident nonsense this is supposed to not produce, and there is no
    softer handling than dropping it.
    """
    row = row or {}
    value = (row.get(main) or "").strip()
    if allowed:
        value = value.lower() if value.lower() in allowed else "unknown"
    cited = _cites(row.get("sources"), n)
    if not value or (not cited and value != "unknown"):
        return {}
    return {
        main: market_mod.clip_words(value, 90),
        "note": market_mod.clip_words(row.get("note") or "", 160),
        "sources": cited,
    }


# --- anchoring and relatedness ------------------------------------------------


#: How much of a skill's name the ontology term has to account for before the
#: match counts.
#:
#: The alias index matches on containment, which is right for retrieval — a
#: document mentioning "monitoring" anywhere is worth surfacing for a query
#: about observability — and too loose for arithmetic. Measured on a real
#: comparison: a registered nurse's **"Patient monitoring"** anchored onto
#: `skill:observability`, because "monitoring" is one of its aliases. That is a
#: nurse acquiring a software skill through a substring, and it would have
#: counted toward how related nursing is to data science.
#:
#: 0.6 keeps "EHR documentation" → technical writing (0.76) and rejects
#: "Patient monitoring" → observability (0.55). An unanchored skill is still
#: shown; it simply does not vote.
MIN_ANCHOR_COVERAGE = 0.6


def _anchor(prof: Profession) -> None:
    """Resolve each named skill onto the ontology, where the match is strong.

    Through the alias index rather than by string equality — the same thing
    `market._join` relies on — because one page says "PyTorch", another says
    "deep learning frameworks", and set arithmetic over raw strings would find
    an overlap of zero between two professions that need the same thing.
    """
    ontology = _skill_index()
    for skill in prof.skills:
        matched = rewrite_mod.match_skills(skill.name, limit=1)
        if not matched:
            continue
        key, label = matched[0]
        if _coverage(skill.name, key, label) < MIN_ANCHOR_COVERAGE:
            logger.debug("dropping weak anchor %r -> %s", skill.name, key)
            continue
        skill.key = key
        skill.label = label
        skill.cluster = ontology.get(key, "")


def _coverage(name: str, key: str, label: str) -> float:
    """What share of the skill's name the matched ontology term accounts for.

    Measured against the LONGEST of the term's names that actually appears in
    the text — the index matches the longest needle first, but it returns the
    canonical label rather than the alias that matched, so the alias that did
    the work has to be found again here.
    """
    hay = rewrite_mod._normalise(name)
    if not hay.strip():
        return 0.0
    candidates = [label, *_aliases().get(key, [])]
    best = max(
        (len(rewrite_mod._normalise(c).strip())
         for c in candidates
         if rewrite_mod._normalise(c) in hay),
        default=0,
    )
    return best / len(hay.strip())


_ALIASES: dict[str, list[str]] | None = None


def _aliases() -> dict[str, list[str]]:
    global _ALIASES
    if _ALIASES is None:
        from packages.graph.ontology import load_files

        skills, _ = load_files("v1")
        _ALIASES = {s["key"]: list(s.get("aliases") or []) for s in skills}
    return _ALIASES


def _join(prof: Profession, adjudication: hops.Adjudication) -> None:
    """Mark which of this profession's skills the person can already prove."""
    credited = {c.skill_key: c for c in adjudication.credited}
    refused = {r.skill_key for r in adjudication.refused}
    for skill in prof.skills:
        if not skill.key:
            continue
        credit = credited.get(skill.key)
        if credit is not None:
            skill.standing = "held"
            skill.mastery = credit.mastery
        elif skill.key in refused:
            skill.standing = "refused"


def relate(a: Profession, b: Profession) -> Relation:
    """The overlap, as arithmetic over ontology keys.

    Jaccard rather than "how many of A's skills does B share": the asymmetric
    form makes a profession with three named skills look enormously related to
    one with twenty, purely because the small set is easier to cover. Jaccard
    asks the symmetric question, which is the one being answered.
    """
    ka, kb = a.keys, b.keys
    if len(ka) < MIN_ANCHORS or len(kb) < MIN_ANCHORS:
        # Too little anchored to measure. Saying "unrelated" here would be a
        # measurement failure reported as a finding, which is the one thing this
        # module must not do — and the failure mode is not rare: the ontology
        # covers 126 skills and has no words for large parts of some
        # professions. The shared list is still computed and shown, so a reader
        # can see what little there was.
        return Relation(
            verdict="unknown",
            shared=[s for s in a.skills if s.key and s.key in kb],
            only_a=[s for s in a.skills if s.key and s.key not in kb],
            only_b=[s for s in b.skills if s.key and s.key not in ka],
        )

    shared_keys = ka & kb
    skill_overlap = len(shared_keys) / len(ka | kb)

    ca, cb = a.clusters, b.clusters
    cluster_overlap = (len(ca & cb) / len(ca | cb)) if (ca and cb) else 0.0

    # The verdict reads off whichever signal is stronger, not a blend.
    #
    # Exact-key overlap alone was too strict, and it failed on the most obvious
    # pair there is: data scientist against machine learning engineer came back
    # "unrelated" at 0%, because one list said "Machine learning" and "Python"
    # while the other said "Deep learning" and "Programming". Not one key in
    # common, and plainly the same corner of the world.
    #
    # The ontology already models that: those pairs sit in the same clusters,
    # which is exactly what a cluster is for. So clusters are the fallback
    # signal — weaker, because sharing a cluster is a claim about the KIND of
    # work rather than about the work.
    #
    # `max` and not an average: averaging drags a real skill-level match down
    # for having narrow cluster coverage, which punishes the strongest evidence
    # there is. Whichever channel found the relationship gets to report it.
    overlap = max(skill_overlap, cluster_overlap)

    verdict = (
        "close" if overlap >= CLOSE
        else "adjacent" if overlap >= ADJACENT
        else "distant" if overlap >= DISTANT
        else "unrelated"
    )

    by_key = {s.key: s for s in a.skills if s.key}
    by_key_b = {s.key: s for s in b.skills if s.key}
    return Relation(
        overlap=overlap,
        skill_overlap=skill_overlap,
        cluster_overlap=cluster_overlap,
        # Domains are coarse — "software" covers a lot — so this is reported
        # beside the overlap rather than folded into it.
        same_domain=bool(ca & cb),
        shared=[by_key[k] for k in sorted(shared_keys)],
        only_a=[by_key[k] for k in sorted(ka - kb)],
        only_b=[by_key_b[k] for k in sorted(kb - ka)],
        verdict=verdict,
    )


_INDEX: dict[str, str] | None = None


def _skill_index() -> dict[str, str]:
    """skill key -> cluster, from the ontology."""
    global _INDEX
    if _INDEX is None:
        from packages.graph.ontology import load_files

        skills, _ = load_files("v1")
        _INDEX = {s["key"]: s["cluster"] for s in skills}
    return _INDEX


# --- the picture --------------------------------------------------------------


def build_tree(c: Comparison) -> dict:
    """The comparison as a tree: two professions, what bridges them, what each
    leads to.

    Laid out as three branches under one root — yours, the shared ground, theirs
    — because that IS the finding. A reader looking at a thin middle branch has
    understood "these barely overlap" before reading a word of the prose.
    """
    if c.is_empty:
        return tree.empty("nothing read about either profession")

    root = tree.Node(
        id="cmp",
        label=f"{c.a.title} ↔ {c.b.title}",
        kind="root",
        detail=c.relation.headline,
        score=c.relation.overlap,
    )

    def branch(prof: Profession, side: str) -> None:
        node = root.add(
            tree.Node(
                id=f"p:{side}",
                label=prof.title + (" (you)" if prof.is_yours else ""),
                kind="cluster",
                detail=prof.summary or prof.entry,
                score=1.0,
            )
        )
        only = c.relation.only_a if side == "a" else c.relation.only_b
        # Unique skills first — the shared ones already have their own branch,
        # and repeating them here would make both sides look identical.
        unique = only or [s for s in prof.skills if not s.key]
        skills = node.add(
            tree.Node(id=f"p:{side}:skills", label=f"asks for {len(prof.skills)}",
                      kind="skill", detail="only this side needs these")
        )
        for i, s in enumerate(tree.fold(unique, limit=5, noun="skills")):
            if isinstance(s, tree.Node):
                skills.add(s)
                continue
            skills.add(
                tree.Node(
                    id=f"p:{side}:s:{i}",
                    label=s.label or s.name,
                    kind="evidence",
                    key=s.key,
                    detail=s.why,
                    inferred=s.standing == "held",
                    refused=s.standing == "refused",
                )
            )
        if prof.adjacent:
            near = node.add(
                tree.Node(id=f"p:{side}:adj", label=f"leads to {len(prof.adjacent)}",
                          kind="artifact", detail="careers people move into from here")
            )
            for i, adj in enumerate(tree.fold(prof.adjacent, limit=4, noun="careers")):
                if isinstance(adj, tree.Node):
                    near.add(adj)
                    continue
                leaf = near.add(
                    tree.Node(id=f"p:{side}:a:{i}", label=adj.title, kind="cluster",
                              detail=adj.why)
                )
                for j, carried in enumerate(adj.skills[:3]):
                    leaf.add(
                        tree.Node(id=f"p:{side}:a:{i}:{j}", label=carried,
                                  kind="artifact", detail="carries over")
                    )

    branch(c.a, "a")

    bridge = root.add(
        tree.Node(
            id="shared",
            label=f"shared · {len(c.relation.shared)}",
            kind="cluster",
            detail=c.relation.headline,
            score=c.relation.overlap,
            # Nothing in common is drawn the way the rest of the product draws
            # something it will not stand behind.
            refused=c.relation.verdict in ("unrelated", "unknown"),
        )
    )
    if c.relation.shared:
        for i, s in enumerate(tree.fold(c.relation.shared, limit=6, noun="shared")):
            if isinstance(s, tree.Node):
                bridge.add(s)
                continue
            bridge.add(
                tree.Node(
                    id=f"shared:{i}", label=s.label or s.name, kind="skill", key=s.key,
                    detail=("you can prove this" if s.standing == "held"
                            else "both are asked for it"),
                    inferred=s.standing == "held",
                )
            )
    else:
        bridge.add(
            tree.Node(id="shared:none", label="nothing in common", kind="more",
                      detail="no skill either is asked for appears in both")
        )

    branch(c.b, "b")
    return tree.binarise(root)
