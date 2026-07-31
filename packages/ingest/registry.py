"""The source registry — every place evidence can come from.

Code is the source of truth; `source_catalog` in Postgres is a synced mirror so
connections can carry a foreign key. Adding a source means adding a row here.

Three fields carry the weight:

  best_tier      The strongest evidence this source can yield. A Google Doc is
                 Tier C at best (self-authored, platform-corroborated); Google
                 Analytics is Tier A (a system of record the user cannot edit).
                 This is declared per source so the resume compiler can refuse a
                 metric whose provenance is too weak, without inspecting content.

  minor_allowed  Whether the source is offered to under-18s at all. Workplace
                 CRMs and personal mail are not, regardless of consent.

  access         How we reach it: an MCP server, a direct OAuth API, or a file
                 the user uploads. Uploads matter more than they look — they are
                 the only path that works for a student whose school runs
                 software we have no integration with.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from packages.ingest.profiles import AgeBand


class Category(str, Enum):
    CODE = "code"
    DOCS = "docs"
    SCHOOL = "school"
    TRACKING = "tracking"
    COMMS = "comms"
    DESIGN = "design"
    BUSINESS = "business"      # analytics / CRM / payments — systems of record
    PUBLISHED = "published"
    COMPETITION = "competition"
    CREDENTIAL = "credential"
    PORTFOLIO = "portfolio"
    UPLOAD = "upload"


class Access(str, Enum):
    MCP = "mcp"          # reached through an MCP server
    OAUTH = "oauth"      # direct OAuth API
    PUBLIC = "public"    # no auth: a public profile or feed
    UPLOAD = "upload"    # user supplies a file


ALL_BANDS = tuple(AgeBand)
STUDENT_BANDS = (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE, AgeBand.GRAD)
WORKING_BANDS = (AgeBand.COLLEGE, AgeBand.GRAD, AgeBand.EARLY_CAREER, AgeBand.PROFESSIONAL)
ADULT_WORK_BANDS = (AgeBand.EARLY_CAREER, AgeBand.PROFESSIONAL)


@dataclass(frozen=True)
class Source:
    kind: str
    label: str
    category: Category
    access: Access
    best_tier: str                      # 'a' | 'b' | 'c' | 'd'
    minor_allowed: bool
    bands: tuple[AgeBand, ...]
    yields: tuple[str, ...]             # evidence kinds it can produce
    scopes: tuple[str, ...] = ()
    mcp_server: str | None = None
    requires_guardian: bool = False     # even above the consent age
    default_enabled: bool = True        # False => explicit opt-in, never suggested
    notes: str = ""

    def __post_init__(self) -> None:
        if self.best_tier not in {"a", "b", "c", "d"}:
            raise ValueError(f"{self.kind}: best_tier must be a/b/c/d")
        if self.access is Access.MCP and not self.mcp_server:
            raise ValueError(f"{self.kind}: MCP access needs an mcp_server")
        if not self.bands:
            raise ValueError(f"{self.kind}: must apply to at least one band")
        if self.minor_allowed and self.category is Category.COMMS:
            raise ValueError(f"{self.kind}: comms sources are never offered to minors")


_SOURCES: tuple[Source, ...] = (
    # --- code ---------------------------------------------------------------
    Source("github", "GitHub", Category.CODE, Access.MCP, "a", True, ALL_BANDS,
           yields=("open_source", "independent_project", "course_project", "work_project"),
           scopes=("repo:read",), mcp_server="github",
           notes="Commits are immutable and third-party resolvable — the strongest tier we get."),
    Source("gitlab", "GitLab", Category.CODE, Access.OAUTH, "a", True, ALL_BANDS,
           yields=("open_source", "work_project"), scopes=("read_api",)),

    # --- school: the path most student products forget ----------------------
    Source("google_classroom", "Google Classroom", Category.SCHOOL, Access.OAUTH, "c", True,
           (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE),
           yields=("coursework", "class_project"),
           scopes=("classroom.courses.readonly", "classroom.coursework.me.readonly"),
           requires_guardian=True,
           notes="Submissions carry teacher-set assignments and due dates — corroboration the student did not author."),
    Source("canvas", "Canvas LMS", Category.SCHOOL, Access.OAUTH, "c", True,
           (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE, AgeBand.GRAD),
           yields=("coursework", "class_project", "capstone"),
           scopes=("url:GET|/api/v1/courses",), requires_guardian=True),
    Source("blackboard", "Blackboard", Category.SCHOOL, Access.OAUTH, "c", True,
           (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE), yields=("coursework",),
           requires_guardian=True),

    # --- docs ---------------------------------------------------------------
    Source("gdrive", "Google Drive", Category.DOCS, Access.MCP, "c", True, ALL_BANDS,
           yields=("class_project", "coursework", "work_project", "portfolio", "capstone"),
           scopes=("drive.readonly",), mcp_server="google_drive", requires_guardian=True,
           notes="Revision history and collaborator lists are platform-generated: that is what lifts a self-authored doc to Tier C."),
    Source("notion", "Notion", Category.DOCS, Access.MCP, "c", False, WORKING_BANDS,
           yields=("work_project", "process_improvement", "strategy"),
           scopes=("read_content",), mcp_server="notion"),
    Source("confluence", "Confluence", Category.DOCS, Access.MCP, "c", False, ADULT_WORK_BANDS,
           yields=("work_project", "architecture"), mcp_server="atlassian"),
    Source("onedrive", "OneDrive", Category.DOCS, Access.OAUTH, "c", True, ALL_BANDS,
           yields=("coursework", "work_project"), scopes=("Files.Read",),
           requires_guardian=True),

    # --- work tracking ------------------------------------------------------
    Source("linear", "Linear", Category.TRACKING, Access.MCP, "c", False, ADULT_WORK_BANDS,
           yields=("shipped_feature", "work_project", "incident_response"),
           mcp_server="linear",
           notes="Assignment and closure are recorded by the system, not claimed by the user."),
    Source("jira", "Jira", Category.TRACKING, Access.MCP, "c", False, ADULT_WORK_BANDS,
           yields=("shipped_feature", "work_project", "migration"), mcp_server="atlassian"),
    Source("asana", "Asana", Category.TRACKING, Access.MCP, "c", False, ADULT_WORK_BANDS,
           yields=("work_project", "process_improvement"), mcp_server="asana"),

    # --- comms: adults only, opt-in, never suggested ------------------------
    Source("slack", "Slack", Category.COMMS, Access.MCP, "c", False, ADULT_WORK_BANDS,
           yields=("work_project", "incident_response", "mentoring"),
           mcp_server="slack", default_enabled=False,
           notes="Highest privacy cost of any source. Off by default; only decision threads are ever summarised, and messages are never retained."),
    Source("gmail", "Gmail", Category.COMMS, Access.OAUTH, "c", False, ADULT_WORK_BANDS,
           yields=("client_delivery", "work_project"), scopes=("gmail.readonly",),
           default_enabled=False),

    # --- design -------------------------------------------------------------
    Source("figma", "Figma", Category.DESIGN, Access.MCP, "c", True, ALL_BANDS,
           yields=("portfolio", "work_project", "class_project"),
           scopes=("file_read",), mcp_server="figma", requires_guardian=True),

    # --- systems of record: the only place non-technical METRICS come from ---
    Source("ga4", "Google Analytics", Category.BUSINESS, Access.OAUTH, "a", False, ADULT_WORK_BANDS,
           yields=("work_project", "process_improvement"),
           scopes=("analytics.readonly",),
           notes="A conversion number read from here is Tier A. The same number typed into a doc is Tier D and cannot reach a resume."),
    Source("hubspot", "HubSpot", Category.BUSINESS, Access.MCP, "a", False, ADULT_WORK_BANDS,
           yields=("client_delivery", "work_project"), mcp_server="hubspot"),
    Source("salesforce", "Salesforce", Category.BUSINESS, Access.MCP, "a", False, ADULT_WORK_BANDS,
           yields=("client_delivery", "budget_ownership"), mcp_server="salesforce"),
    Source("stripe", "Stripe", Category.BUSINESS, Access.MCP, "a", False, ADULT_WORK_BANDS,
           yields=("work_project", "budget_ownership"), mcp_server="stripe"),

    # --- published work: independently verifiable by anyone -----------------
    Source("google_scholar", "Google Scholar", Category.PUBLISHED, Access.PUBLIC, "a", True,
           (AgeBand.COLLEGE, AgeBand.GRAD, AgeBand.EARLY_CAREER, AgeBand.PROFESSIONAL),
           yields=("publication", "preprint")),
    Source("orcid", "ORCID", Category.PUBLISHED, Access.PUBLIC, "a", True,
           (AgeBand.GRAD, AgeBand.EARLY_CAREER, AgeBand.PROFESSIONAL),
           yields=("publication",)),
    Source("arxiv", "arXiv", Category.PUBLISHED, Access.PUBLIC, "a", True,
           (AgeBand.COLLEGE, AgeBand.GRAD, AgeBand.PROFESSIONAL), yields=("preprint",)),
    Source("personal_site", "Your website or blog", Category.PUBLISHED, Access.PUBLIC,
           "c", True, ALL_BANDS,
           yields=("publication", "portfolio", "independent_project", "work_project",
                   "research", "public_speaking"),
           notes="Point us at the address and we read it, then follow the handful of "
                 "internal links that usually hold the substance. Published under your "
                 "own name where anyone can look, which is real corroboration — but "
                 "still something you wrote about yourself, so it stops short of a commit."),
    Source("substack", "Substack", Category.PUBLISHED, Access.PUBLIC, "a", True, ALL_BANDS,
           yields=("publication",)),
    Source("youtube", "YouTube", Category.PUBLISHED, Access.PUBLIC, "a", True, ALL_BANDS,
           yields=("publication", "public_speaking", "portfolio")),

    # --- competitions: judged by someone else = strong evidence -------------
    Source("kaggle", "Kaggle", Category.COMPETITION, Access.PUBLIC, "a", True,
           (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE, AgeBand.GRAD, AgeBand.EARLY_CAREER),
           yields=("competition",)),
    Source("devpost", "Devpost / hackathons", Category.COMPETITION, Access.PUBLIC, "a", True,
           ALL_BANDS, yields=("competition",)),
    Source("codeforces", "Codeforces", Category.COMPETITION, Access.PUBLIC, "a", True,
           (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE), yields=("competition",)),
    Source("science_fair", "Science fair / olympiad result", Category.COMPETITION, Access.UPLOAD,
           "b", True, (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE),
           yields=("competition", "science_fair"),
           notes="Judged placement is a third-party statement about the student."),

    # --- credentials --------------------------------------------------------
    Source("coursera", "Coursera", Category.CREDENTIAL, Access.OAUTH, "a", True, ALL_BANDS,
           yields=("certification", "coursework")),
    Source("edx", "edX", Category.CREDENTIAL, Access.OAUTH, "a", True, ALL_BANDS,
           yields=("certification", "coursework")),
    Source("cloud_cert", "Cloud certification (AWS/Azure/GCP)", Category.CREDENTIAL,
           Access.UPLOAD, "a", True, WORKING_BANDS, yields=("certification",),
           notes="Verified by credential ID against the issuer, not by the uploaded image."),
    Source("licensure", "Professional licence", Category.CREDENTIAL, Access.UPLOAD, "a", False,
           ADULT_WORK_BANDS, yields=("certification",),
           notes="Nursing, teaching, accounting, engineering boards — publicly verifiable by licence number."),

    # --- portfolio ----------------------------------------------------------
    Source("behance", "Behance", Category.PORTFOLIO, Access.PUBLIC, "a", True, ALL_BANDS,
           yields=("portfolio",)),
    Source("dribbble", "Dribbble", Category.PORTFOLIO, Access.PUBLIC, "a", True, ALL_BANDS,
           yields=("portfolio",)),
    Source("itch_io", "itch.io", Category.PORTFOLIO, Access.PUBLIC, "a", True, ALL_BANDS,
           yields=("portfolio", "independent_project")),

    # --- uploads: the universal fallback ------------------------------------
    # These two carry the product's promise that it works for everyone. A nurse,
    # a teacher and a site manager have no API we can integrate with; they have
    # documents and they have what they can type. Everything else in this
    # registry is an optimisation on top of these two.
    Source("document_upload", "Work or study document", Category.UPLOAD, Access.UPLOAD,
           "c", True, ALL_BANDS,
           yields=("work_project", "class_project", "coursework", "capstone",
                   "portfolio", "process_improvement", "research", "client_delivery"),
           notes="Ceiling, not a floor: an office document carries its own revision "
                 "count and author list, and only those lift it above self-assertion."),
    # Every platform operating under GDPR, UK GDPR or CCPA must hand you a
    # machine-readable copy of your data on request. That makes an export the
    # one integration path that works for a platform we have never heard of —
    # and it is the reason "connect to anything" is answerable at all.
    Source("linkedin_export", "LinkedIn (your data export)", Category.UPLOAD,
           Access.UPLOAD, "b", True, ALL_BANDS,
           yields=("work_project", "independent_project", "publication", "certification",
                   "competition", "volunteering", "coursework", "leadership_role",
                   "client_delivery", "mentoring"),
           notes="LinkedIn has no API that returns a profile. Your own export does, "
                 "and it carries more: positions, projects, honours, publications and "
                 "recommendations. Most of it is what you typed — Tier D. The "
                 "recommendations other people wrote about you are Tier B."),
    Source("archive_upload", "Data export from any platform", Category.UPLOAD,
           Access.UPLOAD, "c", True, ALL_BANDS,
           yields=("work_project", "class_project", "coursework", "portfolio",
                   "independent_project", "research", "capstone"),
           notes="Google Takeout, Notion, Slack, Obsidian, anything. Every readable "
                 "document inside is ingested and tiered on its own metadata; the "
                 "rest is listed as skipped rather than silently dropped."),
    Source("notes", "Notes, journal, or write-up", Category.UPLOAD, Access.UPLOAD, "d", True,
           ALL_BANDS,
           yields=("work_project", "class_project", "independent_project", "coursework",
                   "volunteering", "leadership_role", "club", "part_time_job"),
           notes="Tier D by construction — you typed it. Valuable anyway: it surfaces "
                 "claims as unproven and names the source that would prove them."),
    Source("resume_upload", "Résumé or CV", Category.UPLOAD, Access.UPLOAD, "d", True,
           ALL_BANDS,
           yields=("work_project", "coursework", "certification", "leadership_role",
                   "independent_project", "volunteering"),
           notes="Tier D by definition: you typed it. Bootstraps the graph but is never citable."),
    # Offered to every band, still refused to minors. The two are different
    # questions: an eighteen-year-old in their last year of school is in the
    # high-school band and is not a minor, and there was no reason they could
    # not add their own Instagram archive when someone a year older could.
    Source("social_export", "Instagram, TikTok or X", Category.PUBLISHED,
           Access.UPLOAD, "d", False, ALL_BANDS,
           yields=("publication", "portfolio", "independent_project", "public_speaking"),
           default_enabled=False,
           notes="Your own archive, which is the only way to reach a private account — "
                 "no platform offers an API that reads one, with or without permission. "
                 "Captions and bios are things you wrote, so Tier D: they colour the "
                 "picture, they never prove anything."),
    Source("transcript_upload", "Transcript", Category.UPLOAD, Access.UPLOAD, "b", True,
           STUDENT_BANDS, yields=("coursework",), requires_guardian=True,
           notes="Issued by the institution, so it is a third-party statement — Tier B."),
    Source("attestation_upload", "Reference, review, or testimonial", Category.UPLOAD,
           Access.UPLOAD, "b", True, ALL_BANDS,
           yields=("work_project", "leadership_role", "volunteering", "mentoring"),
           notes="Someone else wrote it about you. The main route to Tier B for non-technical work."),
    Source("portfolio_upload", "Portfolio file", Category.UPLOAD, Access.UPLOAD, "c", True,
           ALL_BANDS, yields=("portfolio", "class_project", "work_project")),
    Source("activity_upload", "Activity or volunteering record", Category.UPLOAD, Access.UPLOAD,
           "b", True, (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE),
           yields=("volunteering", "club", "athletics", "arts", "leadership_role"),
           notes="Signed hours or a coach/advisor letter — third-party attested."),
)

BY_KIND: dict[str, Source] = {s.kind: s for s in _SOURCES}


def all_sources() -> tuple[Source, ...]:
    return _SOURCES


def get(kind: str) -> Source:
    try:
        return BY_KIND[kind]
    except KeyError:
        raise KeyError(f"Unknown source {kind!r}. Known: {sorted(BY_KIND)}") from None


def available_for(
    band: AgeBand | str,
    *,
    is_minor: bool,
    include_opt_in: bool = True,
) -> tuple[Source, ...]:
    """Sources offered to this person.

    Minors get an allow-list, not a deny-list: a new source is unavailable to
    them until someone explicitly marks it `minor_allowed`. Failing closed is the
    only safe default when the cost of a mistake is a child's data.
    """
    band = AgeBand(band)
    out = []
    for s in _SOURCES:
        if band not in s.bands:
            continue
        if is_minor and not s.minor_allowed:
            continue
        if not include_opt_in and not s.default_enabled:
            continue
        out.append(s)
    return tuple(out)


def suggested_for(band: AgeBand | str, *, is_minor: bool) -> tuple[Source, ...]:
    """Sources worth surfacing unprompted — excludes anything opt-in."""
    return available_for(band, is_minor=is_minor, include_opt_in=False)


def sources_yielding(evidence_kind: str) -> tuple[Source, ...]:
    """Which sources could corroborate this kind of claim.

    Powers "your claim is unproven — connect one of these to fix it", which is
    the mechanism that moves a profile from Tier D toward Tier A/B/C.
    """
    return tuple(s for s in _SOURCES if evidence_kind in s.yields)


def strongest_tier_for(evidence_kind: str, *, is_minor: bool = False) -> str | None:
    """Best tier reachable for this evidence kind given who is asking."""
    tiers = [
        s.best_tier
        for s in sources_yielding(evidence_kind)
        if not (is_minor and not s.minor_allowed)
    ]
    return min(tiers) if tiers else None   # 'a' < 'b' < 'c' < 'd'


def mcp_servers() -> tuple[str, ...]:
    seen: list[str] = []
    for s in _SOURCES:
        if s.mcp_server and s.mcp_server not in seen:
            seen.append(s.mcp_server)
    return tuple(seen)


def sync_catalog() -> int:
    """Mirror the registry into `source_catalog` so connections can key off it."""
    from packages.graph.db import connect

    rows = [
        (
            s.kind, s.label, s.category.value, s.best_tier, s.minor_allowed,
            s.requires_guardian, s.default_enabled, list(s.scopes),
        )
        for s in _SOURCES
    ]
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(
            """
            insert into source_catalog
              (kind, label, category, default_tier, minor_allowed,
               requires_guardian, default_enabled, scopes, synced_at)
            values (%s, %s, %s, %s, %s, %s, %s, %s, now())
            on conflict (kind) do update set
              label = excluded.label,
              category = excluded.category,
              default_tier = excluded.default_tier,
              minor_allowed = excluded.minor_allowed,
              requires_guardian = excluded.requires_guardian,
              default_enabled = excluded.default_enabled,
              scopes = excluded.scopes,
              synced_at = now()
            """,
            rows,
        )
        conn.commit()
    return len(rows)
