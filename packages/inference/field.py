"""What field is this person in?

Nobody should have to answer that. It is written all over their graph — the
ontology tags every skill with a domain and a cluster, the closure says which of
those they are actually credited for, and `identity.shape_of` already computes
the weighting. "What's new in my field?" is answerable without a follow-up
question, and asking one when the answer is already in the database is the
product failing at the thing it exists to do.

The result is deliberately *several* strings rather than one label. A market
search needs a role name ("machine learning engineer") to find postings, a topic
list ("deep learning, computer vision") to find trend pieces, and a domain
("software") to disambiguate — and no single phrase does all three. Collapsing
them early is how a search for a data scientist's field returns results about
laboratory science.

Everything here is deterministic. There is no model call in this module: the
inputs are already-computed graph facts, and a model asked to name a field from
a list of skills would sometimes name a different one for the same list, which
would make the same question return different markets on different days.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

from packages.inference import identity
from packages.inference.hops import Adjudication, Credit

#: Domain → the role words a job market actually uses.
#:
#: Both of these tables are keyed on the REAL values in
#: `packages/graph/ontology/v1/skills.jsonl` and have to stay that way. The
#: first version was written from memory — `machine-learning`, `backend`,
#: `nursing` — and not one of those keys exists in the ontology, so every
#: lookup missed silently and every field in the system resolved to its
#: domain's generic role. A mapping that cannot match is indistinguishable from
#: no mapping at all, and it fails without an error.
DOMAIN_ROLES: dict[str, str] = {
    "software": "software engineer",
    "analytics": "data analyst",
    "finance": "financial analyst",
    "marketing": "marketing manager",
    "healthcare": "registered nurse",
    "education": "teacher",
    "design": "product designer",
    "operations": "operations manager",
    "management": "engineering manager",
    "communication": "content strategist",
    "arts": "creative professional",
}

#: Cluster → the role that cluster implies, where it implies one strongly enough
#: to beat the domain. Somebody whose credited mass sits in `ai` is not looking
#: at "software engineer" postings, and searching for them returns a market they
#: are not in.
#:
#: Only the clusters that genuinely name a role are here. `collaboration`,
#: `communication`, `management` and `delivery` appear in every profession —
#: they say how somebody works, not what they are — so they are deliberately
#: absent and fall through to the domain.
CLUSTER_ROLES: dict[str, str] = {
    "ai": "machine learning engineer",
    "data": "data engineer",
    "quantitative": "financial analyst",
    "research-method": "data scientist",
    "distributed-systems": "backend engineer",
    "infrastructure": "platform engineer",
    "web": "full stack developer",
    "software-craft": "software engineer",
    "software-design": "software engineer",
    "programming-languages": "software engineer",
    "systems": "systems engineer",
    "clinical": "registered nurse",
    "instruction": "teacher",
    "go-to-market": "growth marketer",
    "design-craft": "visual designer",
    "design-method": "ux designer",
    "media": "motion designer",
    "compliance": "compliance officer",
}

#: Below this share of credited mass, a cluster is not what somebody does.
LEAD_SHARE = 0.18


@dataclass
class Field:
    """Where this person works, said three ways because three are needed."""

    #: The market-facing role phrase. What goes into a search for postings.
    role: str = ""
    #: The ontology domain. Disambiguates "engineer" and "analyst".
    domain: str = ""
    #: Cluster labels, heaviest first — the topics to search for trends in.
    topics: list[str] = dc_field(default_factory=list)
    #: The skill labels the person is actually credited for, heaviest first.
    skills: list[str] = dc_field(default_factory=list)
    #: Cluster keys behind `topics`, for citing back into the graph.
    cluster_keys: list[str] = dc_field(default_factory=list)
    #: 'graph' | 'profile' | 'none' — where `role` came from. Shown to the
    #: person, because a field guessed from an onboarding dropdown and a field
    #: read off sixteen credited skills deserve different confidence.
    basis: str = "none"

    @property
    def known(self) -> bool:
        return bool(self.role or self.topics)

    def label(self) -> str:
        """One line, for prose. Never used for searching."""
        if not self.known:
            return "your field"
        if self.topics:
            return f"{self.role} ({', '.join(self.topics[:2])})"
        return self.role

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "domain": self.domain,
            "topics": list(self.topics),
            "skills": list(self.skills[:12]),
            "cluster_keys": list(self.cluster_keys),
            "basis": self.basis,
            "label": self.label(),
        }


def detect(
    adjudication: Adjudication,
    *,
    shape: identity.Shape | None = None,
    profile: dict | None = None,
) -> Field:
    """Read the field off the graph, falling back to the onboarding answer.

    `shape` is optional because the caller usually already has one and a second
    computation is a wasted pass over the closure; when it is absent the
    weighting is redone here from the credits alone.
    """
    credits = adjudication.credited
    if not credits:
        return _from_profile(profile)

    # Cluster mass, and the domain that carries the most of it. Recomputed from
    # credits rather than trusted from `shape` when shape is absent, so this
    # works from an `Adjudication` alone — which is what `market` has.
    if shape is not None and shape.clusters:
        ordered = [(c.cluster, c.label, c.weight) for c in shape.clusters]
        domains = shape.domains
    else:
        ordered, domains = _weigh(credits)

    labels = identity.cluster_labels()
    topics = [label or key for key, label, weight in ordered if weight >= LEAD_SHARE / 2]
    cluster_keys = [key for key, _, weight in ordered if weight >= LEAD_SHARE / 2]

    domain = max(domains, key=domains.get) if domains else ""

    # The lead cluster names the role when it is genuinely the centre of gravity;
    # otherwise the domain does. A person split evenly across four clusters is
    # not a specialist in the first one alphabetically.
    role = ""
    for key, _, weight in ordered:
        if weight >= LEAD_SHARE and key in CLUSTER_ROLES:
            role = CLUSTER_ROLES[key]
            break
    if not role:
        role = DOMAIN_ROLES.get(domain, "")
    if not role and ordered:
        role = (labels.get(ordered[0][0]) or ordered[0][0]).replace("-", " ")

    return Field(
        role=role,
        domain=domain,
        topics=[t.replace("-", " ") for t in topics[:4]],
        skills=[c.label for c in sorted(credits, key=lambda c: -c.mastery)],
        cluster_keys=cluster_keys[:4],
        basis="graph",
    )


def _weigh(credits: list[Credit]) -> tuple[list[tuple[str, str, float]], dict[str, float]]:
    """Cluster and domain mass from credits alone. Mirrors `identity.shape_of`."""
    labels = identity.cluster_labels()
    by_cluster: dict[str, float] = {}
    by_domain: dict[str, float] = {}
    for c in credits:
        if c.cluster:
            by_cluster[c.cluster] = by_cluster.get(c.cluster, 0.0) + c.mastery
        if c.domain:
            by_domain[c.domain] = by_domain.get(c.domain, 0.0) + c.mastery

    total = sum(by_cluster.values()) or 1.0
    ordered = sorted(
        ((k, labels.get(k, k), v / total) for k, v in by_cluster.items()),
        key=lambda t: -t[2],
    )
    domain_total = sum(by_domain.values()) or 1.0
    return ordered, {k: v / domain_total for k, v in by_domain.items()}


def _from_profile(profile: dict | None) -> Field:
    """The onboarding answer, when the graph has nothing to say yet.

    Marked `basis='profile'` so callers can say "based on what you told us at
    signup" rather than implying it was worked out — which is the same
    distinction the rest of this product draws between stated and inferred.
    """
    hint = ((profile or {}).get("domain_hint") or "").strip().lower()
    if not hint:
        return Field()
    return Field(
        role=DOMAIN_ROLES.get(hint, hint),
        domain=hint,
        topics=[],
        basis="profile",
    )


# --- turning a field into searches --------------------------------------------


def queries(f: Field, question: str = "", *, year: str = "") -> list[str]:
    """The web searches that answer "what is happening in my field".

    Written as queries a *person* would type, not as the question restated. The
    same lesson as `packages.retrieval.rewrite`: the corpus is written in a
    different vocabulary from the question, and searching the question verbatim
    finds the question.

    The person's own words go first when they gave any — if they asked about
    something specific, that is the search, and the field only widens it.
    """
    out: list[str] = []
    suffix = f" {year}" if year else ""

    asked = _topic_of(question)
    if asked:
        out.append(f"{asked} skills in demand{suffix}")
        if f.role:
            out.append(f"{asked} {f.role} hiring requirements")

    if f.role:
        out.append(f"{f.role} skills in demand{suffix}")
        out.append(f"{f.role} job requirements most requested skills")
        out.append(f"emerging skills {f.role}{suffix} salary")
    for topic in f.topics[:2]:
        out.append(f"{topic} skills trending{suffix}")

    if not out:
        out.append(f"most in demand technical skills{suffix}")

    seen, unique = set(), []
    for q in out:
        norm = " ".join(q.lower().split())
        if norm not in seen:
            seen.add(norm)
            unique.append(q)
    return unique[:4]


#: Question scaffolding, stripped so what is left is the subject. Same idea as
#: `rewrite._SCAFFOLD` and deliberately not shared with it: that one is tuned to
#: expose evidence-language, this one to expose a search topic, and merging them
#: would make each worse at its own job.
_DROP = frozenset({
    "what", "whats", "new", "things", "happening", "going", "on",
    "in", "my", "me", "the", "field", "is", "are", "now", "right", "currently",
    "tell", "about", "any", "there", "and", "for", "of", "to", "a", "an",
    "which", "skills", "skill", "should", "i", "learn", "how", "do", "does",
    "with", "latest", "trends", "trending", "hot", "worth", "market", "at",
    "by", "it", "so", "get", "getting", "into", "break", "breaking", "be",
    "can", "could", "would", "need", "want", "am", "as", "if", "that", "this",
    "anything", "something", "stuff", "much", "going", "look", "like", "up",
})

#: Short tokens that are real subjects rather than noise. A two-character
#: minimum would be the obvious rule and it is wrong: "what should I learn to
#: break into ML?" is a question about ML, and dropping tokens shorter than
#: three characters turned it into a search for "break into skills in demand" —
#: a query about nothing, sent to the web, with a straight face.
_SHORT_SUBJECTS = frozenset({
    "ml", "ai", "ux", "ui", "qa", "bi", "hr", "vr", "ar", "3d", "go", "r",
    "c", "js", "ts", "db", "os", "ci", "cd", "np", "gm", "pm", "se", "sw",
})


def _topic_of(question: str) -> str:
    """The subject of the question, if it named one distinct from the field.

    "What's new in my field?" names nothing — every word is scaffolding, and the
    field supplies the subject. "What's new in transformers?" names something,
    and it must not be widened into a generic search for the person's field.
    """
    words = [
        w for w in "".join(
            ch if ch.isalnum() or ch in "+#-. " else " " for ch in (question or "").lower()
        ).split()
        if w not in _DROP and (len(w) > 2 or w in _SHORT_SUBJECTS)
    ]
    return " ".join(words[:5])
