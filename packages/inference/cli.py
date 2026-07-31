"""Inference commands: `flask route`.

An inspection tool, not application surface — the same reason
`packages/graph/cli.py` exists. Routing is the one decision in this tab that is
invisible when it is right and expensive when it is wrong: a market question
answered out of the graph produces a fluent, confident, entirely graph-shaped
answer, and nothing about it looks like a failure.

So it needs to be checkable without a browser, without a database and without a
model. `modes.route` is a pure function of a string, which is what makes that
possible and is most of why it was written that way.
"""
from __future__ import annotations

import click
from flask.cli import with_appcontext

from packages.inference import modes
from packages.inference.modes import AVAILABLE, Mode

#: The battery. Every line is a question somebody would actually type, paired
#: with the mode it must be recognised as — including the four that were wrong
#: at some point during development and are here so they cannot go wrong again
#: quietly.
BANK: tuple[tuple[str, Mode], ...] = (
    # --- your own graph -------------------------------------------------------
    ("What am I credited with?", Mode.SKILL),
    ("Do I have evidence for Kubernetes?", Mode.SKILL),
    ("What's my strongest evidence for Python, ranked?", Mode.SKILL),
    ("What kind of engineer am I?", Mode.SKILL),
    ("What did my profile look like in March?", Mode.SKILL),
    ("Which skills did you refuse to credit, and why?", Mode.SKILL),

    # --- the market -----------------------------------------------------------
    ("Which skills are rising in my field?", Mode.MARKET),
    ("What pays best in data engineering right now?", Mode.MARKET),
    ("Who is hiring for Rust?", Mode.MARKET),
    ("Is Kubernetes still worth learning?", Mode.MARKET),
    ("Pull the requirements out of this job description.", Mode.MARKET),
    ("What's the salary range for a staff engineer in London?", Mode.MARKET),

    # --- the distance between them --------------------------------------------
    ("Am I ready for a senior backend role?", Mode.GAP),
    ("What's missing for this job?", Mode.GAP),
    ("What should I learn next?", Mode.GAP),
    ("Compare me against three target roles at once.", Mode.GAP),
    ("How far off am I from an ML engineer role?", Mode.GAP),
    ("Which of my gaps could produce hard proof in 48 hours?", Mode.GAP),

    # --- a document out --------------------------------------------------------
    ("Write my résumé for this role.", Mode.RESUME),
    ("Tailor my CV to the posting I attached.", Mode.RESUME),
    ("Draft a cover letter under the same evidence rules.", Mode.RESUME),
    ("Export it as a PDF.", Mode.RESUME),

    # --- the ones that are easy to get wrong ----------------------------------
    # Contains "which skills", which the graph-intent classifier claims. Was
    # genuinely misrouted to SKILL until the market rule learned bare
    # trajectory words.
    ("Which skills are rising in my field?", Mode.MARKET),
    # Names the market and is still a gap question: the market is the yardstick,
    # not the subject.
    ("What gaps do I have against the current market?", Mode.GAP),
    # About them, not about the field — so gap, not market.
    ("What should I learn to break into ML?", Mode.GAP),
    # About the field, not about them — so market, not gap.
    ("What's worth learning in security right now?", Mode.MARKET),
    # Mentions a technology and is still about their own evidence.
    ("Do I have anything that proves I know Postgres?", Mode.SKILL),
    # Two questions in one sentence, and the second is a comparison whose
    # subject is a pronoun. Answered as market — half the question — until the
    # gap rule learned "compare … to the market".
    ("What am I credited with, and how does that compare to what the market pays for?",
     Mode.GAP),
    # Three modes named at once. The most specific wins: they asked for a file.
    ("Which skills are rising in backend, what am I missing for a senior role, "
     "and can you write my résumé for it?", Mode.RESUME),
)


def _mark(routing: modes.Routing) -> str:
    if routing.redirected:
        return "->"          # detected something that cannot run yet
    return "  "


@click.command("route")
@click.argument("question", required=False)
@click.option("--mode", default=None,
              help="Simulate the picker being set to this mode.")
@click.option("--jd", is_flag=True,
              help="Simulate a job description attached to the turn.")
@click.option("--bank", is_flag=True,
              help="Run the built-in battery instead of one question.")
@with_appcontext
def route(question: str | None, mode: str | None, jd: bool, bank: bool) -> None:
    """Show which pipeline a question routes to.

    No database, no model, no browser — routing is a pure function of the text,
    so this is the fastest way to check it and the only way to check it in bulk.

        flask route "what pays best in my field?"
        flask route "thoughts?" --jd
        flask route "what am I credited with" --mode market
        flask route --bank
    """
    if bank:
        _run_bank()
        return

    if not question:
        raise click.ClickException(
            'Pass a question, or --bank to run the battery. '
            'e.g. flask route "am I ready for a senior role?"'
        )

    hints = ("job_description",) if jd else ()
    r = modes.route(question, requested=mode, attachment_hints=hints)

    click.echo(f"\n  {question}")
    if jd:
        click.echo("  (with a job description attached)")
    click.echo("")
    click.echo(f"  asked for   {r.requested.value}")
    click.echo(f"  looks like  {r.detected.value}  ({SPEC_LABEL(r.detected)})")
    click.echo(f"  will run    {r.mode.value}  ({SPEC_LABEL(r.mode)})")
    click.echo(f"  decided by  {r.basis}")
    if r.note:
        click.echo("")
        click.echo(click.wrap_text(r.note.replace("**", ""), width=74,
                                   initial_indent="  ! ", subsequent_indent="    "))
    click.echo("")


def SPEC_LABEL(mode: Mode) -> str:  # noqa: N802 - reads as a constant at the call site
    return modes.SPECS[mode].label


def _run_bank() -> None:
    """Every question in the battery, with a pass/fail against what it should be.

    "Correct" means the mode was *detected* right. Whether it then ran is a
    separate fact and shown separately, because a detection that is right and a
    pipeline that does not exist yet is the expected state of three of these
    modes — conflating the two would report the roadmap as a bug on every run.
    """
    click.echo("")
    click.echo(f"  {'QUESTION':<58} {'WANT':<8} {'SAW':<8} {'RUNS':<8}")
    click.echo(f"  {'-' * 58} {'-' * 8} {'-' * 8} {'-' * 8}")

    wrong = 0
    pending = 0
    for question, expected in BANK:
        r = modes.route(question)
        ok = r.detected is expected
        if not ok:
            wrong += 1
        if r.redirected:
            pending += 1
        text = question if len(question) <= 58 else question[:57] + "…"
        flag = " " if ok else "✗"
        click.echo(
            f"{flag} {text:<58} {expected.value:<8} {r.detected.value:<8} "
            f"{r.mode.value:<8}{_mark(r)}"
        )

    click.echo("")
    built = ", ".join(sorted(m.value for m in AVAILABLE))
    click.echo(f"  {len(BANK)} questions · {wrong} misrouted")
    click.echo(f"  built: {built}")
    click.echo(
        f"  {pending} detected a mode that is not built yet and were answered "
        f"from the graph instead (->)."
    )
    click.echo("")
    if wrong:
        raise click.ClickException(
            f"{wrong} question(s) routed to the wrong mode. The rules live in "
            f"packages/inference/modes.py."
        )


def register_cli(app) -> None:
    app.cli.add_command(route)
