"""Market Intelligence and Gap Analysis, offline.

The web is stubbed throughout — these test the parts that decide what an answer
says, which are all local: which field was read off the graph, which searches
that produces, how a market finding is matched back against the closure, and the
two rules the modes are judged on.

The rules, restated because every test below is one of them:

  a market claim with no source is dropped, not softened;
  a skill somebody already holds is never returned as a gap.
"""
import pytest

from packages.agents import client as agents
from packages.inference import field as field_mod
from packages.inference import gap as gap_mod
from packages.inference import market as market_mod
from packages.inference.hops import Adjudication, Credit, Refusal
from packages.market import search as search_mod


def credit(key, label, *, cluster="ai", domain="software", mastery=0.7, hops=0, proven=True):
    return Credit(skill_key=key, label=label, domain=domain, cluster=cluster,
                  mastery=mastery, hops=hops, proven=proven)


def refusal(key, label, *, reason="the chain thinned out"):
    return Refusal(skill_key=key, label=label, mastery=0.16, hops=3,
                   ground="weak", reason=reason)


def result(url, title="T", snippet="s", body=""):
    return search_mod.Result(title=title, url=url, snippet=snippet, body=body)


def signal(**kw):
    base = dict(skill="Kubernetes", trend="rising", weight="must_have",
                demand=0.8, sources=[1])
    base.update(kw)
    return market_mod.Signal(**base)


# --- the field ----------------------------------------------------------------


def test_the_field_is_read_off_the_graph_not_asked_for():
    """"What's new in my field?" is answerable without a follow-up question.
    Asking one when the answer is in the database is the product failing."""
    adj = Adjudication(credited=[
        credit("skill:machine-learning", "Machine learning", cluster="ai"),
        credit("skill:deep-learning", "Deep learning", cluster="ai"),
        credit("skill:computer-vision", "Computer vision", cluster="ai"),
    ])
    f = field_mod.detect(adj)
    assert f.role == "machine learning engineer"
    assert f.basis == "graph"
    assert f.known


def test_the_role_tables_are_keyed_on_the_real_ontology():
    """The first version of these tables was written from memory —
    `machine-learning`, `backend`, `nursing` — and not one of those keys exists.
    Every lookup missed silently and every field fell back to its domain."""
    from packages.graph.ontology import load_files

    skills, _ = load_files("v1")
    clusters = {s["cluster"] for s in skills}
    domains = {s["domain"] for s in skills}

    unknown_clusters = set(field_mod.CLUSTER_ROLES) - clusters
    unknown_domains = set(field_mod.DOMAIN_ROLES) - domains
    assert not unknown_clusters, f"cluster keys that cannot match: {unknown_clusters}"
    assert not unknown_domains, f"domain keys that cannot match: {unknown_domains}"


def test_a_scattered_profile_falls_back_to_its_domain():
    """A lead cluster names the role only when it is genuinely the centre of
    gravity. Somebody spread evenly is not a specialist in whichever cluster
    sorted first."""
    adj = Adjudication(credited=[
        credit("skill:a", "A", cluster="collaboration", mastery=0.3),
        credit("skill:b", "B", cluster="communication", mastery=0.3),
        credit("skill:c", "C", cluster="delivery", mastery=0.3),
        credit("skill:d", "D", cluster="management", mastery=0.3),
    ])
    assert field_mod.detect(adj).role == "software engineer"   # the domain


def test_an_empty_graph_falls_back_to_what_they_said_at_signup():
    f = field_mod.detect(Adjudication(), profile={"domain_hint": "healthcare"})
    assert f.role == "registered nurse"
    assert f.basis == "profile"      # shown, so the reader can weigh it


def test_nothing_at_all_is_admitted_rather_than_guessed():
    f = field_mod.detect(Adjudication(), profile={})
    assert not f.known
    assert f.basis == "none"


# --- turning a field into searches --------------------------------------------


def test_a_question_naming_nothing_searches_the_field():
    f = field_mod.Field(role="data scientist", topics=["statistics"], basis="graph")
    qs = field_mod.queries(f, "what's new in my field?", year="2026")
    assert any("data scientist" in q for q in qs)
    assert all("my field" not in q for q in qs)


def test_a_two_letter_subject_is_not_thrown_away():
    """"What should I learn to break into ML?" is a question about ML. A
    three-character minimum turned it into a search for "break into skills in
    demand" — a query about nothing, sent to the web with a straight face."""
    assert field_mod._topic_of("what should I learn to break into ML?") == "ml"
    f = field_mod.Field(role="data scientist", basis="graph")
    assert any(q.startswith("ml ") for q in field_mod.queries(f, "break into ML?"))


def test_a_named_subject_is_not_widened_into_the_generic_field():
    f = field_mod.Field(role="data scientist", basis="graph")
    qs = field_mod.queries(f, "what's new in transformers?")
    assert any("transformers" in q for q in qs)


# --- the join: web findings against the graph ---------------------------------


def test_a_market_signal_matching_a_credited_skill_is_marked_held():
    report = market_mod.MarketReport(
        question="q", field=field_mod.Field(), signals=[signal(skill="Kubernetes")]
    )
    adj = Adjudication(credited=[credit("skill:kubernetes", "Kubernetes",
                                        cluster="infrastructure")])
    market_mod._join(report, adj)
    s = report.signals[0]
    assert s.standing == "held"
    assert s.graph_key == "skill:kubernetes"
    assert s.mastery == pytest.approx(0.7)


def test_the_join_matches_through_ontology_aliases_not_string_equality():
    """The market says "k8s", the graph says "Kubernetes". Naive comparison
    reports a gap in something they have evidence for."""
    report = market_mod.MarketReport(
        question="q", field=field_mod.Field(), signals=[signal(skill="k8s")]
    )
    adj = Adjudication(credited=[credit("skill:kubernetes", "Kubernetes",
                                        cluster="infrastructure")])
    market_mod._join(report, adj)
    assert report.signals[0].standing == "held"


def test_a_refused_skill_is_near_rather_than_absent():
    """"The market wants this and your graph nearly got there" is a different
    instruction from "you have never touched this"."""
    report = market_mod.MarketReport(
        question="q", field=field_mod.Field(), signals=[signal(skill="Kubernetes")]
    )
    adj = Adjudication(refused=[refusal("skill:kubernetes", "Kubernetes")])
    market_mod._join(report, adj)
    s = report.signals[0]
    assert s.standing == "refused"
    assert s.refusal_reason
    assert s.is_gap


def test_an_unmatched_skill_is_absent():
    report = market_mod.MarketReport(
        question="q", field=field_mod.Field(),
        signals=[signal(skill="Quantum cryptography")],
    )
    market_mod._join(report, Adjudication())
    assert report.signals[0].standing == "absent"


# --- sourcing -----------------------------------------------------------------


def test_a_signal_with_no_source_is_dropped(monkeypatch):
    """The rule the whole mode rests on. An unsourced market claim is exactly
    what this exists not to produce, so there is no softer handling."""
    from types import SimpleNamespace

    monkeypatch.setattr(agents, "complete_json", lambda *a, **k: SimpleNamespace(
        data={
            "headline": "h",
            "signals": [
                {"skill": "Sourced", "trend": "rising", "weight": "must_have",
                 "demand": 0.8, "pay_signal": "unknown", "why": "w", "sources": [1]},
                {"skill": "Unsourced", "trend": "rising", "weight": "must_have",
                 "demand": 0.9, "pay_signal": "unknown", "why": "w", "sources": []},
            ],
        },
        usage=agents.Usage(),
    ))
    _, signals, _ = market_mod._extract(
        "q", field_mod.Field(), [result("https://a.com", body="x" * 400)]
    )
    assert [s.skill for s in signals] == ["Sourced"]


def test_a_source_number_that_does_not_exist_is_dropped(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(agents, "complete_json", lambda *a, **k: SimpleNamespace(
        data={"headline": "h", "signals": [
            {"skill": "Invented", "trend": "rising", "weight": "must_have",
             "demand": 0.8, "pay_signal": "unknown", "why": "w", "sources": [7]},
        ]},
        usage=agents.Usage(),
    ))
    _, signals, _ = market_mod._extract(
        "q", field_mod.Field(), [result("https://a.com", body="x" * 400)]
    )
    assert signals == []


def test_a_long_skill_name_is_clipped_on_a_word_boundary():
    """A schema description asking for two to four words is a request, not a
    constraint. A hard slice produced "…(DevOps/SRE practices absorbed b"."""
    clipped = market_mod.clip_words(
        "Production automation, CI/CD, and observability practices absorbed by developers", 52
    )
    assert len(clipped) <= 53
    assert not clipped.rstrip("…").endswith(" ")
    assert "absorbed b" not in clipped


# --- gaps ---------------------------------------------------------------------


def test_a_skill_they_hold_can_never_be_returned_as_a_gap(monkeypatch):
    """The rule the mode is judged on. Being told to learn something you have
    shipped is the fastest way to lose a reader."""
    from types import SimpleNamespace

    held = signal(skill="Kubernetes", standing="held", graph_key="skill:kubernetes")
    missing = signal(skill="Rust", standing="absent")
    report = market_mod.MarketReport(
        question="q", field=field_mod.Field(), signals=[held, missing]
    )
    adj = Adjudication(credited=[credit("skill:kubernetes", "Kubernetes")])

    monkeypatch.setattr(agents, "complete_json", lambda *a, **k: SimpleNamespace(
        data={"verdict": "v", "gaps": [
            {"skill": "Kubernetes", "effort": "weeks", "proof": "p",
             "builds_on": [], "why_now": "w"},          # they hold this
            {"skill": "Rust", "effort": "weekend", "proof": "p",
             "builds_on": [], "why_now": "w"},
        ]},
        usage=agents.Usage(),
    ))
    # Only the missing signal is a candidate; the held one never gets that far.
    _, gaps, _ = gap_mod._rank("q", report, adj, report.gaps)
    assert [g.skill for g in gaps] == ["Rust"]


def test_an_invented_gap_is_dropped(monkeypatch):
    from types import SimpleNamespace

    missing = signal(skill="Rust", standing="absent")
    report = market_mod.MarketReport(
        question="q", field=field_mod.Field(), signals=[missing]
    )
    monkeypatch.setattr(agents, "complete_json", lambda *a, **k: SimpleNamespace(
        data={"verdict": "v", "gaps": [
            {"skill": "Blockchain", "effort": "weeks", "proof": "p",
             "builds_on": [], "why_now": "w"},
        ]},
        usage=agents.Usage(),
    ))
    _, gaps, _ = gap_mod._rank("q", report, Adjudication(), report.gaps)
    assert gaps == []


def test_builds_on_only_ever_names_skills_they_actually_hold(monkeypatch):
    """A hallucinated key here would claim they have a skill, through the back
    door of a recommendation."""
    from types import SimpleNamespace

    report = market_mod.MarketReport(
        question="q", field=field_mod.Field(),
        signals=[signal(skill="Rust", standing="absent")],
    )
    adj = Adjudication(credited=[credit("skill:python", "Python")])
    monkeypatch.setattr(agents, "complete_json", lambda *a, **k: SimpleNamespace(
        data={"verdict": "v", "gaps": [
            {"skill": "Rust", "effort": "weekend", "proof": "p",
             "builds_on": ["skill:python", "skill:invented"], "why_now": "w"},
        ]},
        usage=agents.Usage(),
    ))
    _, gaps, _ = gap_mod._rank("q", report, adj, report.gaps)
    assert gaps[0].builds_on == ["skill:python"]


def test_an_unprovable_gap_ranks_below_everything_actionable_and_is_kept():
    """Not dropped. "This is wanted and you cannot demonstrate it alone" is a
    real finding, and hiding it implies the list was complete."""
    cheap = gap_mod.Gap(skill="Rust", signal=signal(demand=0.5), effort="weekend")
    blocked = gap_mod.Gap(skill="Petabyte scale", signal=signal(demand=0.9),
                          effort="unprovable")
    for g in (cheap, blocked):
        g.priority = gap_mod._priority(g)
    assert cheap.priority > blocked.priority
    assert blocked.unprovable


def test_a_gap_the_graph_already_reached_ranks_above_one_it_never_did():
    """Reached and refused is the shortest distance in the list: the
    surrounding evidence exists and only the proof is missing."""
    near = gap_mod.Gap(skill="A", signal=signal(standing="refused"), effort="weekend")
    far = gap_mod.Gap(skill="B", signal=signal(standing="absent"), effort="weekend")
    assert gap_mod._priority(near) > gap_mod._priority(far)


# --- degrading ----------------------------------------------------------------


def test_no_model_still_produces_sourced_findings():
    """The floor: count ontology terms across the fetched pages. Crude, and
    every count is a real occurrence in a real page."""
    pages = [
        result("https://a.com", body="We use Kubernetes and Python everywhere. " * 12),
        result("https://b.com", body="Kubernetes skills and Python are required. " * 12),
    ]
    headline, signals = market_mod._deterministic(field_mod.Field(role="x"), pages)
    assert headline
    names = {s.skill for s in signals}
    assert "Kubernetes" in names
    # It cannot tell rising from common, so it never claims to.
    assert all(s.trend == "steady" for s in signals)
    assert all(s.sources for s in signals)


def test_a_term_in_one_page_only_is_not_a_market_signal():
    pages = [
        result("https://a.com", body="Kubernetes Kubernetes Kubernetes. " * 12),
        result("https://b.com", body="Something else entirely here. " * 12),
    ]
    _, signals = market_mod._deterministic(field_mod.Field(), pages)
    assert "Kubernetes" not in {s.skill for s in signals}


def test_a_search_outage_is_reported_as_a_search_problem(monkeypatch):
    """Not as a finding about the market, and never as a finding about them."""
    report = market_mod.MarketReport(question="q", field=field_mod.Field(role="x"))
    text = market_mod.compose(report)
    assert "search" in text.lower()
    assert "nothing usable" in text.lower() or "not a finding" in text.lower()


def test_search_never_raises_when_a_provider_dies(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("dns is on fire")

    monkeypatch.setitem(search_mod._PROVIDERS, "duckduckgo", boom)
    monkeypatch.setenv("SEARCH_PROVIDER", "duckduckgo")
    results, problem = search_mod.search("anything")
    assert results == []
    assert "dns is on fire" in problem


def test_being_throttled_is_reported_differently_from_finding_nothing(monkeypatch):
    """An empty list cannot distinguish "the market has nothing to say" from
    "the free provider blocked us", and those are different sentences to put in
    front of somebody."""
    def throttled(*a, **k):
        raise search_mod.RateLimited("DuckDuckGo is throttling this machine.")

    monkeypatch.setitem(search_mod._PROVIDERS, "duckduckgo", throttled)
    monkeypatch.setenv("SEARCH_PROVIDER", "duckduckgo")
    _, report = search_mod.search_all(["a", "b", "c"])
    assert "throttling" in report.error

    report_obj = market_mod.MarketReport(
        question="q", field=field_mod.Field(role="data scientist"), search=report
    )
    text = market_mod.compose(report_obj)
    assert "throttling" in text
    # And explicitly not a claim about the market or about them.
    assert "nothing here is a finding" in text


def test_a_throttled_run_stops_asking_rather_than_collecting_the_same_refusal(monkeypatch):
    calls = []

    def throttled(query, limit):
        calls.append(query)
        raise search_mod.RateLimited("throttled")

    monkeypatch.setitem(search_mod._PROVIDERS, "duckduckgo", throttled)
    monkeypatch.setenv("SEARCH_PROVIDER", "duckduckgo")
    search_mod.search_all(["a", "b", "c", "d"])
    assert len(calls) == 1


def test_search_can_be_switched_off_entirely(monkeypatch):
    """A deployment that firewalls outbound HTTP gets the honest degraded path
    instead of a timeout per question."""
    monkeypatch.setenv("SEARCH_PROVIDER", "none")
    assert search_mod.is_available() is False
    assert search_mod.search("anything") == ([], "")


# --- the two namespaces -------------------------------------------------------


def test_web_sources_and_graph_skills_occupy_different_citation_namespaces():
    """A skill a hiring page mentions is not a skill anybody holds. One
    namespace would let the prose imply that it is."""
    report = market_mod.MarketReport(
        question="q",
        field=field_mod.Field(cluster_keys=["ai"]),
        signals=[signal(graph_key="skill:kubernetes")],
        sources=[result("https://a.com"), result("https://b.com")],
    )
    keys = report.allowed_keys()
    assert {"source:1", "source:2"} <= keys
    assert "skill:kubernetes" in keys
    assert "source:3" not in keys


def test_a_source_citation_is_matched_by_the_citation_gate():
    from packages.inference.quality import citations_in

    assert citations_in("Employers ask for it [[source:2]].") == ["source:2"]
