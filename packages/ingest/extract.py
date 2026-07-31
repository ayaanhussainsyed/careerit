"""Stage 4 — turning one artifact into evidence.

Invariant 1 of the funnel is a type here, not a convention: `ExtractionRequest`
holds exactly one artifact, so a request's size is bounded by construction and
no amount of corpus growth can change that.

Two extractors, and the deterministic one is not a poor relation:

  rules   Matches the ontology's own alias table against the artifact's text,
          and reads structure directly — a `.github/workflows/` directory is
          evidence of CI/CD in a way no prose assertion is. It needs no key, no
          network, and no trust. Its ceiling is that it can only find skills
          somebody already named or structured.

  model   One request per artifact. Finds the skill nobody named: a document
          describing how a rollout was staged and rolled back is incident
          response whether or not those words appear.

Both are constrained the same way and neither can fabricate. The claim's
numerals must trace to measured signals, the skills must exist in the ontology,
and `commit_delta` re-checks both at the write path — so a bug here is caught
rather than committed.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from packages.agents import client as agents
from packages.graph.closure import depth_weight
from packages.graph.ontology import load_files
from packages.ingest.artifact import Artifact
from packages.ingest.funnel import (
    ExtractionRequest,
    build_extraction_request,
)

MAX_SKILLS_PER_EVIDENCE = 12
MAX_LOCUS = 20

# Numerals standing alone in the source text. Same shape as the writer's gate,
# so what counts as a figure means one thing in both places.
_FIGURE = re.compile(r"(?<![A-Za-z0-9])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9])")
MAX_STATED_FIGURES = 40

# Verbs near a skill mention, mapped to how deeply it was exercised. Ordered
# strongest first: "designed and used" is designed.
#
# Matched on word boundaries, never as substrings. The first version used plain
# `in` and quietly upgraded half the corpus: "led" matches inside "Untitled",
# "settled", "handled", "compiled", "scheduled" — so almost any document was
# read as having been designed by its author.
DEPTH_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("taught", ("taught", "trained", "mentored", "coached", "tutored", "ran a workshop",
                "onboarded", "instructed", "supervised")),
    ("designed", ("designed", "redesigned", "architected", "authored", "specified",
                  "defined", "led", "owned", "established", "planned", "restructured",
                  "reorganised", "reorganized", "scoped")),
    # Re-doing something is building it. Every "re-" form has to be listed
    # separately: `\brewrote\b` and `\bwrote\b` are different tokens, so a cue
    # list of only the base verbs reads "rewrote the protocol" as no verb at
    # all and silently falls through to the weakest depth.
    ("built", ("built", "rebuilt", "implemented", "wrote", "rewrote", "developed",
               "created", "shipped", "delivered", "migrated", "automated",
               "refactored", "revised", "overhauled", "introduced", "launched",
               "produced", "drafted", "configured", "set up")),
    ("used", ("used", "applied", "worked with", "ran", "maintained", "supported",
              "contributed", "assisted", "helped", "followed", "attended")),
)
DEFAULT_DEPTH = "used"

# Repository structure that evidences a skill without anyone writing it down.
# Each entry carries its justification, for the same reason ontology edges do:
# an unexplained inference is one nobody can review.
FILE_PATTERNS: tuple[tuple[str, str, str, str], ...] = (
    (r"^\.github/workflows/.+\.ya?ml$", "skill:ci-cd", "built",
     "a workflow file is a pipeline the author configured"),
    (r"^(?:.*/)?Dockerfile$|^(?:.*/)?docker-compose\.ya?ml$", "skill:containers", "built",
     "a Dockerfile is a container image the author defined"),
    (r"^(?:.*/)?(?:tests?|spec)/|(?:^|/)test_[^/]+\.py$|_test\.go$|\.test\.[jt]sx?$",
     "skill:testing", "built", "test files the author wrote"),
    (r"^(?:.*/)?migrations?/.+\.sql$|\.sql$", "skill:sql", "built",
     "hand-written SQL, usually schema work"),
    (r"^(?:.*/)?(?:openapi|swagger)\.(?:ya?ml|json)$|^(?:.*/)?(?:routes?|api|endpoints)/",
     "skill:api-design", "designed", "an interface definition, not just its use"),
    (r"^(?:.*/)?(?:k8s|kubernetes|charts|helm)/", "skill:kubernetes", "used",
     "cluster manifests in the repository"),
    (r"^(?:docs?|documentation)/.+\.(?:md|rst)$", "skill:technical-writing", "built",
     "documentation kept alongside the code"),
)

_WORD_CHARS = re.compile(r"[a-z0-9]")

# One word-boundary pattern per depth, built once at import.
_DEPTH_PATTERNS: tuple[tuple[str, re.Pattern], ...] = tuple(
    (depth, re.compile(r"\b(?:" + "|".join(re.escape(c) for c in cues) + r")\b"))
    for depth, cues in DEPTH_CUES
)


@dataclass
class Match:
    skill_key: str
    label: str
    depth: str
    strength: float
    phrase: str
    where: str


@dataclass
class Extracted:
    """One artifact's contribution to the graph."""

    artifact_key: str
    delta: dict
    signals: dict
    evidence_count: int
    by: str                                  # 'rules' | 'model'
    skills: list[str] = field(default_factory=list)
    note: str = ""
    request: ExtractionRequest | None = None


# --- the ontology alias index -------------------------------------------------

_INDEX: list[tuple[str, str, str, re.Pattern]] | None = None
_SKILL_META: dict[str, dict] | None = None


def _index() -> list[tuple[str, str, str, re.Pattern]]:
    """(key, label, domain, pattern) for every skill, matched on word boundaries.

    Built from the ontology file itself rather than a second hand-maintained
    list, so a skill added there is immediately findable here and the two cannot
    drift.
    """
    global _INDEX, _SKILL_META
    if _INDEX is not None:
        return _INDEX

    skills, _ = load_files("v1")
    _SKILL_META = {s["key"]: s for s in skills}
    index = []
    for s in skills:
        # `match` overrides label+aliases when a skill's own name is a common
        # English word. Without it "go through the care plan" credited Go,
        # "react to changes in their condition" credited React, and "used a rag
        # to clean the samples" credited retrieval-augmented generation — all
        # three from one nurse's shift note. A language whose name is a verb is
        # still credited properly, just through the language statistics GitHub
        # measures rather than through prose that happens to contain the word.
        if s.get("match") is not None:
            phrases = {p.lower() for p in s["match"]}
            if not phrases:
                continue                       # signals-only skill: never matched as text
        else:
            phrases = {s["label"].lower(), *(a.lower() for a in s.get("aliases", []))}
        # Longest first so "a/b test" wins over "test" when both could match.
        alternatives = "|".join(
            re.escape(p) for p in sorted(phrases, key=len, reverse=True)
        )
        # Two things here, both learned from misses on real text:
        #
        # \b fails next to punctuation like "a/b" or "p&l", so the boundary is
        # spelled out as "not preceded/followed by a word character".
        #
        # `s?` allows the plural. Without it "ran split tests" did not match the
        # alias "split test", "authored care plans" missed "care plan", and
        # "built dashboards" missed "dashboards" — people write about their work
        # in the plural constantly, and every one of those was a skill silently
        # not credited. A full stemmer would catch more ("line managed" still
        # misses "line management"), but plurals are most of the loss for one
        # character of pattern.
        pattern = re.compile(
            rf"(?<![a-z0-9])(?:{alternatives})s?(?![a-z0-9])", re.IGNORECASE
        )
        index.append((s["key"], s["label"], s.get("domain", ""), pattern))
    _INDEX = index
    return index


def skill_meta(key: str) -> dict:
    _index()
    return (_SKILL_META or {}).get(key, {})


def candidate_skills() -> list[dict]:
    """The list handed to the model. Volatile per request, so it goes in the
    user message rather than the cached system prefix."""
    skills, _ = load_files("v1")
    return [
        {"key": s["key"], "label": s["label"], "domain": s["domain"]} for s in skills
    ]


# --- keys ---------------------------------------------------------------------


def artifact_key(artifact: Artifact) -> str:
    """A stable graph key for an artifact.

    Hashed because a source id can be anything — a path with spaces, a URL, a
    ticket reference — and a key format that varies with the source is one more
    thing two modules have to agree about forever.
    """
    stable = hashlib.sha256(
        f"{artifact.source_kind}:{artifact.source_id}".encode()
    ).hexdigest()[:16]
    return f"artifact:{artifact.source_kind}:{stable}"


def evidence_key(artifact: Artifact, index: int) -> str:
    return f"evidence:{artifact_key(artifact).removeprefix('artifact:')}:{index}"


# --- deterministic extraction -------------------------------------------------


def _depth_for(text: str, position: int, window: int = 90) -> str:
    """Depth from the words immediately before a skill mention.

    A window rather than the whole document: "I led the migration" three
    paragraphs above an unrelated mention of SQL should not make the person a
    database architect.
    """
    start = max(0, position - window)
    before = text[start:position].lower()
    for depth, pattern in _DEPTH_PATTERNS:
        if pattern.search(before):
            return depth
    return DEFAULT_DEPTH


def _heading_before(text: str, position: int) -> str:
    """Nearest markdown heading above a match — a locus a reader can find."""
    head = text[:position]
    matches = re.findall(r"^#{1,6}\s+(.{3,80})$", head, re.MULTILINE)
    if matches:
        return matches[-1].strip()
    line = head.count("\n") + 1
    return f"line {line}"


def match_skills(artifact: Artifact, body: str | None) -> list[Match]:
    """Alias matching over the artifact's own text."""
    text = f"{artifact.title}\n{body or ''}"
    if not _WORD_CHARS.search(text.lower()):
        return []

    found: dict[str, Match] = {}
    for key, label, _domain, pattern in _index():
        hits = list(pattern.finditer(text))
        if not hits:
            continue
        first = hits[0]
        depth = _depth_for(text, first.start())
        # More mentions is weak evidence of more centrality, and deliberately
        # capped low: repetition is not depth.
        strength = min(0.75, 0.35 + 0.08 * len(hits))
        found[key] = Match(
            skill_key=key,
            label=label,
            depth=depth,
            strength=round(strength, 2),
            phrase=first.group(0),
            where=_heading_before(text, first.start()),
        )
    return sorted(found.values(), key=lambda m: -m.strength)


def _file_paths(body: str) -> list[str]:
    """The paths listed under `## Files`, and nothing after that section.

    Bounded at the next `## ` heading because the manifests that follow are file
    CONTENT, and treating their lines as paths produced matches for files that
    do not exist. The first version of this also used `A and B or C`, whose
    precedence silently excluded every top-level path — so `Dockerfile` was
    never seen and containerisation was never credited to anyone.
    """
    section = body.split("## Files", 1)[1]
    paths: list[str] = []
    for line in section.splitlines()[1:]:
        candidate = line.strip()
        if candidate.startswith("## "):
            break
        if candidate and " " not in candidate:
            paths.append(candidate)
    return paths


def match_structure(artifact: Artifact, body: str | None) -> list[Match]:
    """Skills evidenced by repository layout rather than by words.

    Only meaningful for sources whose body is a file listing, so it is a no-op
    everywhere else rather than a special case at the call site.
    """
    if not body or "## Files" not in body:
        return []
    paths = _file_paths(body)
    if not paths:
        return []

    out: dict[str, Match] = {}
    for regex, key, depth, why in FILE_PATTERNS:
        pattern = re.compile(regex, re.IGNORECASE)
        hits = [p for p in paths if pattern.search(p)]
        if not hits:
            continue
        out[key] = Match(
            skill_key=key,
            label=skill_meta(key).get("label", key),
            depth=depth,
            strength=round(min(0.7, 0.4 + 0.05 * len(hits)), 2),
            phrase=hits[0],
            where=hits[0],
        )
    return list(out.values())


# --- skills a repository evidences without anyone writing prose ---------------
#
# The three matchers below exist because a repository is mostly not prose. A
# weekend project with a one-line README used to reach the graph carrying
# nothing, and the honest reading of that is not "this person demonstrated no
# skill" — it is "we only looked in the one place they hadn't written."
#
# What a repository does carry is stronger than prose anyway. GitHub measures
# the bytes of each language itself, so a language share is a fact from a system
# of record rather than a claim by the author; a dependency in a manifest is
# something the code cannot run without.

# GitHub's own language names, left-hand side, verbatim as the API returns them.
# Unmapped languages are simply not credited — silence is better than inventing
# a skill for a language the ontology has no considered position on.
LANGUAGE_SKILLS: dict[str, str] = {
    "python": "skill:python",
    "jupyter notebook": "skill:python",
    "typescript": "skill:typescript",
    "javascript": "skill:javascript",
    "rust": "skill:rust",
    "go": "skill:golang",
    "java": "skill:java-lang",
    "c++": "skill:cpp",
    "c#": "skill:csharp",
    "swift": "skill:swift-lang",
    "kotlin": "skill:kotlin",
    "ruby": "skill:ruby-lang",
    "shell": "skill:shell-scripting",
    "makefile": "skill:shell-scripting",
    "html": "skill:frontend",
    "css": "skill:frontend",
    "scss": "skill:frontend",
    "vue": "skill:frontend",
    "svelte": "skill:frontend",
    "sql": "skill:sql",
    "plpgsql": "skill:sql",
    "dockerfile": "skill:containers",
    "dart": "skill:mobile-development",
    "objective-c": "skill:mobile-development",
}

# What a repository is mostly written in, versus what it merely contains. The
# floor matters: every web project has a sliver of CSS, and crediting front-end
# development for forty lines of it would make the label meaningless.
LANGUAGE_PRIMARY_SHARE = 0.35
LANGUAGE_MIN_SHARE = 0.08

# Packages whose presence in a manifest is unambiguous. This is where React and
# PyTorch are properly credited: `"react"` inside package.json is a dependency
# the build resolves, not a word that happened to appear in a sentence.
DEPENDENCY_SKILLS: dict[str, str] = {
    "react": "skill:react", "react-dom": "skill:react", "next": "skill:react",
    "react-native": "skill:mobile-development", "flutter": "skill:mobile-development",
    "torch": "skill:pytorch", "tensorflow": "skill:pytorch", "keras": "skill:pytorch",
    "transformers": "skill:nlp", "spacy": "skill:nlp", "nltk": "skill:nlp",
    "torchvision": "skill:computer-vision", "opencv-python": "skill:computer-vision",
    "scikit-learn": "skill:machine-learning", "xgboost": "skill:machine-learning",
    "lightgbm": "skill:machine-learning",
    "pandas": "skill:data-analysis", "numpy": "skill:data-analysis",
    "polars": "skill:data-analysis",
    "matplotlib": "skill:data-visualisation", "seaborn": "skill:data-visualisation",
    "plotly": "skill:data-visualisation", "d3": "skill:data-visualisation",
    "openai": "skill:llm-applications", "anthropic": "skill:llm-applications",
    "langchain": "skill:llm-applications", "llama-index": "skill:llm-applications",
    "pgvector": "skill:embeddings", "faiss-cpu": "skill:embeddings",
    "chromadb": "skill:embeddings", "pinecone-client": "skill:embeddings",
    "sentence-transformers": "skill:embeddings",
    "pytest": "skill:testing", "jest": "skill:testing", "vitest": "skill:testing",
    "playwright": "skill:testing",
    "fastapi": "skill:api-design",
    "flask": "skill:backend", "django": "skill:backend", "express": "skill:backend",
    "sqlalchemy": "skill:sql", "psycopg": "skill:sql", "psycopg2": "skill:sql",
    "prisma": "skill:sql", "alembic": "skill:sql",
}

_DEPENDENCY_PATTERN = re.compile(
    r"(?<![a-z0-9._-])(?:"
    + "|".join(re.escape(p) for p in sorted(DEPENDENCY_SKILLS, key=len, reverse=True))
    + r")(?![a-z0-9_-])",
    re.IGNORECASE,
)

# A section heading in the repository body that is a filename rather than a
# narrative heading — that is where dependencies live.
_MANIFEST_HEADING = re.compile(
    r"^(?:[\w.-]+\.(?:json|txt|toml|mod|xml|gradle|ya?ml)|Dockerfile|Gemfile)$"
)


def match_signals(artifact: Artifact) -> list[Match]:
    """Skills the hosting platform measured, rather than anyone described."""
    signals = artifact.signals
    out: dict[str, Match] = {}

    by_bytes: dict[str, int] = signals.get("language_bytes") or {}
    total = sum(by_bytes.values())
    if total:
        for language, count in by_bytes.items():
            key = LANGUAGE_SKILLS.get(language.strip().lower())
            share = count / total
            if not key or share < LANGUAGE_MIN_SHARE:
                continue
            primary = share >= LANGUAGE_PRIMARY_SHARE
            out[key] = Match(
                skill_key=key,
                label=skill_meta(key).get("label", key),
                depth="built" if primary else "used",
                strength=round(min(0.8, 0.45 + 0.4 * share), 2),
                phrase=f"{language}, {round(share * 100)}% of the code",
                where="the repository's language breakdown",
            )
    elif signals.get("primary_language"):
        key = LANGUAGE_SKILLS.get(str(signals["primary_language"]).strip().lower())
        if key:
            out[key] = Match(
                skill_key=key, label=skill_meta(key).get("label", key),
                depth="built", strength=0.6,
                phrase=str(signals["primary_language"]),
                where="the repository's primary language",
            )

    # Topics are labels the author chose, so they are self-assertion and scored
    # like it — real enough to notice, never enough to outrank a measurement.
    for topic in signals.get("topics") or []:
        text = str(topic).replace("-", " ")
        for key, label, _domain, pattern in _index():
            if key in out or not pattern.search(text):
                continue
            out[key] = Match(
                skill_key=key, label=label, depth="used", strength=0.45,
                phrase=str(topic), where="a topic the author tagged the repository with",
            )
    return list(out.values())


def _manifest_text(body: str) -> str:
    """The manifest sections of a repository body, with prose left out.

    Scoped to filename-headed sections on purpose: a README that says "we chose
    Django over Flask" mentions both and depends on neither, and reading the
    whole body would credit the road not taken.
    """
    chunks = []
    for chunk in body.split("\n## ")[1:]:
        heading, _, rest = chunk.partition("\n")
        if _MANIFEST_HEADING.match(heading.strip()):
            chunks.append(rest)
    return "\n".join(chunks)


def match_dependencies(artifact: Artifact, body: str | None) -> list[Match]:
    """Skills evidenced by what the code cannot run without."""
    if not body or "## " not in body:
        return []
    text = _manifest_text(body)
    if not text:
        return []

    out: dict[str, Match] = {}
    for hit in _DEPENDENCY_PATTERN.finditer(text):
        package = hit.group(0).lower()
        key = DEPENDENCY_SKILLS.get(package)
        if not key or key in out:
            continue
        out[key] = Match(
            skill_key=key,
            label=skill_meta(key).get("label", key),
            depth="used",
            strength=0.55,
            phrase=package,
            where="a dependency declared in the repository",
        )
    return list(out.values())


def _claim(artifact: Artifact, matches: list[Match]) -> str:
    """A factual sentence whose every numeral is already a measured signal.

    Built from templates rather than generated, because the deterministic path
    has no business writing prose it cannot substantiate. Each branch uses only
    values that exist in `artifact.signals`, which is what lets it pass the same
    attribution gate the model's output has to pass.
    """
    title = (artifact.title or "untitled").strip()
    s = artifact.signals
    # Labels verbatim. Lower-casing them read as "evidencing python, sql and
    # ci/cd pipelines" — three proper nouns demoted mid-sentence, which looks
    # like a typo in the one part of the profile a reader is most likely to
    # copy into an application.
    labels = [m.label for m in matches[:3]]
    evidencing = f", evidencing {_join(labels)}" if labels else ""

    # Somebody else wrote this ABOUT the user. Saying they "authored" it would
    # be false on the face of it, and false in the one direction that matters —
    # it turns an attestation into a self-description. Caught by running a real
    # LinkedIn export, where a colleague's recommendation came back as
    # "Authored the document ...".
    if s.get("written_by"):
        who = s["written_by"]
        role = f", {s['author_role']}" if s.get("author_role") else ""
        return f"{who}{role} wrote a recommendation describing this work{evidencing}."

    if artifact.source_kind == "github":
        mine = s.get("commits_by_user")
        total = s.get("total_commits")
        lang = s.get("primary_language")
        where = f" in {lang}" if lang else ""
        commits = "commit" if mine == 1 else "commits"
        if mine and total and total > mine:
            return f"Authored {mine} of {total} commits to the repository “{title}”{where}{evidencing}."
        if mine:
            return f"Authored {mine} {commits} to the repository “{title}”{where}{evidencing}."
        return f"Maintained the repository “{title}”{where}{evidencing}."

    if s.get("self_reported"):
        return f"Recorded a written account of “{title}”{evidencing}."

    revisions = s.get("revision_count")
    authors = s.get("author_count")
    if revisions and authors and authors > 1:
        return f"Authored “{title}” across {revisions} revisions with {authors} contributors{evidencing}."
    if revisions and revisions > 1:
        return f"Authored “{title}” across {revisions} revisions{evidencing}."
    words = s.get("word_count")
    if words:
        return f"Authored the document “{title}”, {words} words{evidencing}."
    return f"Produced “{title}”{evidencing}."


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _evidence_kind(artifact: Artifact, allowed: tuple[str, ...]) -> str:
    """Pick a vocabulary term the person's life stage actually uses."""
    preferred = {
        "github": ("open_source", "independent_project", "work_project", "course_project"),
        "notes": ("work_project", "independent_project", "class_project", "coursework"),
        "document_upload": ("work_project", "class_project", "coursework", "portfolio"),
    }.get(artifact.source_kind, ("work_project",))
    for candidate in preferred:
        if candidate in allowed:
            return candidate
    return allowed[0] if allowed else "work_project"


def extract_rules(
    artifact: Artifact, body: str | None, allowed_kinds: tuple[str, ...]
) -> list[dict]:
    """One evidence object, or none. No model involved."""
    matches = (
        match_skills(artifact, body)
        + match_structure(artifact, body)
        + match_signals(artifact)
        + match_dependencies(artifact, body)
    )
    # Structural matches can duplicate textual ones; keep the stronger.
    best: dict[str, Match] = {}
    for m in matches:
        if m.skill_key not in best or m.strength > best[m.skill_key].strength:
            best[m.skill_key] = m
    ranked = sorted(best.values(), key=lambda m: -m.strength)[:MAX_SKILLS_PER_EVIDENCE]
    if not ranked:
        return []

    locus = [
        {"ref": m.where[:512], "detail": m.phrase[:256]} for m in ranked[:MAX_LOCUS]
    ]
    metric_refs = [
        k for k in (
            "commits_by_user", "total_commits", "revision_count", "author_count",
            "word_count", "edit_minutes", "stars", "contributor_count",
        )
        if k in artifact.signals
    ][:12]

    return [
        {
            "claim": _claim(artifact, ranked)[:400],
            "kind": _evidence_kind(artifact, allowed_kinds),
            "skills": [
                {"skill_key": m.skill_key, "depth": m.depth, "strength": m.strength}
                for m in ranked
            ],
            "locus": locus,
            "metric_refs": metric_refs,
            "verifiable_by": _verifiable(artifact),
            # Alias matching is a real signal and a shallow one. The number says
            # so, and it multiplies into mastery downstream.
            "confidence": round(min(0.75, 0.45 + 0.05 * len(ranked)), 2),
        }
    ]


_LANGUAGE_LOCUS = "the repository's language"


def _measured_evidence(
    artifact: Artifact, matches: list[Match], allowed_kinds: tuple[str, ...]
) -> dict:
    """One evidence object for the skills the platform measured directly.

    Its claim names the languages and stops. Nothing here is an assessment of
    how well the work was done, because a byte count is not one — it says what
    the repository is written in, which is a smaller and much more defensible
    thing to say than anything a reader might infer from a README.
    """
    ranked = sorted(matches, key=lambda m: -m.strength)[:MAX_SKILLS_PER_EVIDENCE]
    title = (artifact.title or "untitled").strip()
    languages = [m.label for m in ranked if m.where.startswith(_LANGUAGE_LOCUS)]
    others = [m.label for m in ranked if not m.where.startswith(_LANGUAGE_LOCUS)]

    claim = f"Wrote “{title}” in {_join(languages)}" if languages else f"Built “{title}”"
    if others:
        claim += f", evidencing {_join(others[:3])}"

    return {
        "claim": f"{claim}."[:400],
        "kind": _evidence_kind(artifact, allowed_kinds),
        "skills": [
            {"skill_key": m.skill_key, "depth": m.depth, "strength": m.strength}
            for m in ranked
        ],
        "locus": [
            {"ref": m.where[:512], "detail": m.phrase[:256]} for m in ranked[:MAX_LOCUS]
        ],
        "metric_refs": [
            k for k in ("commits_by_user", "total_commits", "contributor_count", "stars")
            if k in artifact.signals
        ],
        "verifiable_by": _verifiable(artifact),
        # Higher than alias matching, and deliberately so: this did not read a
        # word, it read a measurement.
        "confidence": 0.8,
    }


def _verifiable(artifact: Artifact) -> dict:
    if artifact.external_url:
        return {"kind": "url", "detail": artifact.external_url[:512]}
    if artifact.signals.get("self_reported"):
        return {"kind": "none"}
    return {"kind": "attestation", "detail": "the uploaded document itself"}


# --- model extraction ---------------------------------------------------------


def _output_schema(allowed_kinds: tuple[str, ...], skill_keys: list[str]) -> dict:
    """Loose at the API, strict at the write path.

    The API schema constrains shape and enumerations — enough that the model
    cannot invent a skill key or a vocabulary term. The full contract in
    `packages/contracts/evidence.json` is enforced by `commit_delta`, so a
    response that satisfies this and violates that is rejected before it lands
    rather than stored and trusted.
    """
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["evidence"],
        "properties": {
            "evidence": {
                "type": "array",
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["claim", "kind", "skills", "locus", "confidence"],
                    "properties": {
                        "claim": {"type": "string", "minLength": 8, "maxLength": 400},
                        "kind": {"type": "string", "enum": list(allowed_kinds)},
                        "skills": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": MAX_SKILLS_PER_EVIDENCE,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["skill_key", "depth", "strength"],
                                "properties": {
                                    "skill_key": {"type": "string", "enum": skill_keys},
                                    "depth": {
                                        "type": "string",
                                        "enum": ["exposed", "used", "built", "designed", "taught"],
                                    },
                                    "strength": {"type": "number", "minimum": 0, "maximum": 1},
                                },
                            },
                        },
                        "locus": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": MAX_LOCUS,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["ref"],
                                "properties": {
                                    "ref": {"type": "string", "maxLength": 512},
                                    "detail": {"type": "string", "maxLength": 256},
                                },
                            },
                        },
                        "metric_refs": {
                            "type": "array",
                            "maxItems": 12,
                            "items": {"type": "string", "maxLength": 64},
                        },
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                },
            }
        },
    }


def _user_content(artifact: Artifact, request: ExtractionRequest) -> str:
    """Everything volatile, in one place, after the cache breakpoint."""
    header = {
        "title": artifact.title,
        "source": artifact.source_kind,
        "url": artifact.external_url,
        "evidence_tier": artifact.tier,
        "tier_rationale": artifact.tier_rationale,
    }
    candidates = candidate_skills()
    return (
        "ARTIFACT\n"
        + json.dumps(header, ensure_ascii=False, indent=1)
        + "\n\nSIGNALS (the only quantities that exist)\n"
        + json.dumps(artifact.signals, ensure_ascii=False, indent=1, default=str)
        + "\n\nCANDIDATE SKILLS (copy keys exactly; do not invent)\n"
        + "\n".join(f"{c['key']}  {c['label']} ({c['domain']})" for c in candidates)
        + "\n\nCONTENT"
        + ("  [truncated to fit the request budget]" if request.truncated else "")
        + "\n"
        + request.body
    )


def extract_model(
    artifact: Artifact,
    body: str,
    allowed_kinds: tuple[str, ...],
    trace: agents.Trace,
) -> tuple[list[dict], ExtractionRequest]:
    request = build_extraction_request(artifact, body)
    schema = _output_schema(allowed_kinds, [c["key"] for c in candidate_skills()])
    completion = agents.complete_json(
        agents.Stage.EXTRACT, "extract", _user_content(artifact, request), schema
    )
    trace.record(completion)
    return list(completion.data.get("evidence") or []), request


# --- delta construction -------------------------------------------------------


def build_delta(
    artifact: Artifact, evidence: list[dict], *, actor: str, request_id: str | None = None
) -> dict:
    """Graph delta for one artifact and its evidence.

    The `extracted_from` edge is not decoration: `commit_delta` rejects any
    evidence node without one, on the grounds that evidence with no artifact
    behind it is unsourced by definition.
    """
    akey = artifact_key(artifact)
    nodes: list[dict] = [
        {
            "kind": "artifact",
            "key": akey,
            "props": {
                "title": artifact.title,
                "source_kind": artifact.source_kind,
                "source_id": artifact.source_id,
                "external_url": artifact.external_url,
                "mime_type": artifact.mime_type,
            },
            "embed_text": f"{artifact.title}\n{artifact.source_kind}",
        }
    ]
    edges: list[dict] = []

    for i, ev in enumerate(evidence):
        ekey = evidence_key(artifact, i)
        nodes.append(
            {
                "kind": "evidence",
                "key": ekey,
                # The artifact's tier is the evidence's ceiling and its floor:
                # provenance is a property of where something came from, and no
                # amount of eloquence in a claim changes it.
                "tier": artifact.tier,
                "confidence": float(ev.get("confidence", 0.6)),
                "props": ev,
                "embed_text": ev["claim"],
            }
        )
        edges.append({"src": ekey, "dst": akey, "rel": "extracted_from"})
        for skill in ev["skills"]:
            edges.append(
                {
                    "src": ekey,
                    "dst": skill["skill_key"],
                    "rel": "evidences",
                    "weight": float(skill["strength"]),
                    "props": {"depth_w": depth_weight(skill["depth"])},
                }
            )

    return {
        "actor": actor,
        "request_id": request_id,
        "nodes": nodes,
        "edges": edges,
    }


def stated_figures(body: str | None) -> list[str]:
    """Figures that appear in the source text itself.

    The attribution gate exists to stop the MODEL introducing a measurement.
    A number the person wrote is not an introduction, it is a quotation — and
    without this, "I have done 13+ hackathons" was rejected at the write path
    and the whole note was lost, because 13 matched no measured signal.

    These are deliberately kept distinct from measured signals. A commit count
    came from an API and is a measurement; a figure in a sentence came from
    whoever wrote the sentence and is a claim. The tier is what says which of
    those you are looking at, and `check_attribution` refuses to let one be
    passed off as the other in `metric_refs`.
    """
    if not body:
        return []
    seen: list[str] = []
    for raw in _FIGURE.findall(body):
        token = raw.replace(",", "")
        if token not in seen:
            seen.append(token)
        if len(seen) >= MAX_STATED_FIGURES:
            break
    return seen


def _prune_metric_refs(evidence: list[dict], signals: dict) -> set[str]:
    """Remove metric references that point at nothing. Returns what was dropped.

    A `metric_ref` is a pointer used later to substitute a measured value. One
    that resolves to nothing cannot substitute anything — it is inert. That
    makes it a different kind of mistake from a fabricated numeral in a claim,
    which a reader sees and believes, and which stays a hard rejection at the
    write path.

    The distinction is worth drawing because the write path rejects a whole
    delta, so a single invented key like `files` cost one repository all four of
    its evidence items. The pointer is dropped, the claim is untouched, and what
    was dropped is reported rather than swallowed — a model inventing keys is a
    defect and has to stay visible.
    """
    from packages.graph.writer import _resolves

    dropped: set[str] = set()
    for item in evidence:
        refs = item.get("metric_refs")
        if not refs:
            continue
        keep = [r for r in refs if r != "stated_figures" and _resolves(r, signals)]
        dropped.update(set(refs) - set(keep))
        item["metric_refs"] = keep
    return dropped


def extract_one(
    artifact: Artifact,
    body: str | None,
    *,
    allowed_kinds: tuple[str, ...],
    use_model: bool,
    trace: agents.Trace,
) -> Extracted | None:
    """Extract one artifact by whichever route is available.

    A model failure falls back to rules rather than losing the artifact. The
    result records which route ran, so "was a model involved in this claim" stays
    answerable after the fact.
    """
    akey = artifact_key(artifact)
    by = "rules"
    note = ""
    request: ExtractionRequest | None = None
    evidence: list[dict] = []

    if use_model and body and agents.is_available():
        try:
            evidence, request = extract_model(artifact, body, allowed_kinds, trace)
            by = "model"
        except agents.ModelRefused as exc:
            trace.refusals += 1
            note = f"model declined; used rules instead ({exc})"
        except (agents.ModelError, agents.ModelUnavailable) as exc:
            trace.errors += 1
            note = f"model unavailable; used rules instead ({exc})"

    if not evidence:
        if by == "model":
            note = note or "model found nothing citable; fell back to rules"
        evidence = extract_rules(artifact, body, allowed_kinds)
        by = "rules" if evidence else by

    if not evidence:
        return None

    # Measurements are not opinions, so they are not put to a vote. A language
    # byte count and a resolved dependency are facts the platform recorded; the
    # model reads prose and is good at it, but it has no standing to decide that
    # a repository three-quarters written in Rust does not evidence Rust. What
    # it missed is added as its own evidence, grounded in its own locus, rather
    # than edited into a sentence the model wrote.
    if by == "model":
        measured = (
            match_signals(artifact)
            + match_dependencies(artifact, body)
            + match_structure(artifact, body)
        )
        claimed = {s["skill_key"] for ev in evidence for s in ev["skills"]}
        missed = [m for m in measured if m.skill_key not in claimed]
        if missed:
            evidence.append(_measured_evidence(artifact, missed, allowed_kinds))

    # The body's own figures travel with the artifact's measured signals, so a
    # claim may quote what the source said without inventing anything.
    signals = dict(artifact.signals)
    quoted = stated_figures(body)
    if quoted:
        signals["stated_figures"] = quoted

    dangling = _prune_metric_refs(evidence, signals)
    if dangling:
        note = (note + "; " if note else "") + (
            f"dropped metric reference(s) {', '.join(sorted(dangling))} — no such "
            "measurement"
        )

    return Extracted(
        artifact_key=akey,
        delta=build_delta(artifact, evidence, actor=f"ingest:{by}"),
        signals={akey: signals},
        evidence_count=len(evidence),
        by=by,
        skills=sorted({s["skill_key"] for ev in evidence for s in ev["skills"]}),
        note=note,
        request=request,
    )
