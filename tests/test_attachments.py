"""Documents handed to the chat.

The line this module exists to hold is that an attachment is context for the
turn and never evidence about the person, so the tests that matter are the ones
that would catch that line moving:

  - a document's citation key must be quotable and must NOT be citable, which is
    the difference between "the answer was given this" and "a stranger could
    check this";
  - the prompt block must fence the text and must say, next to it, that nothing
    in it may be credited;
  - an unreadable file must produce a sentence, not a stack trace.
"""
import io
import zipfile

import pytest

from packages.inference import attachments as attach
from packages.inference.attachments import Attachment, AttachmentError


def doc(**kw) -> Attachment:
    base = dict(filename="a.txt", mime_type="text/plain", body="x" * 100, bytes=100)
    base.update(kw)
    return Attachment(**base)


# --- reading ------------------------------------------------------------------


def test_a_plain_text_file_is_read():
    a = attach.read("notes.txt", b"Ran the Thursday session for six first-years "
                                b"and wrote the handout that went with it.")
    assert "Thursday session" in a.body
    assert a.kind == "document"
    assert a.bytes > 0


def test_an_empty_file_says_so():
    with pytest.raises(AttachmentError, match="empty"):
        attach.read("empty.txt", b"")


def test_a_file_with_no_readable_text_says_so():
    with pytest.raises(AttachmentError, match="no readable text"):
        attach.read("tiny.txt", b"hello")


def test_an_oversized_file_names_the_limit_and_where_to_put_it():
    """The message is the whole error handling here — the person is holding a
    file and needs to know what to do with it."""
    with pytest.raises(AttachmentError) as exc:
        attach.read("huge.txt", b"x" * (attach.MAX_BYTES + 1))
    assert "Sources" in str(exc.value)


def test_an_unreadable_format_does_not_raise_something_uncaught():
    with pytest.raises(AttachmentError):
        attach.read("thing.exe", b"MZ\x00\x00" + b"\x00" * 500)


def test_a_corrupt_office_file_becomes_a_sentence():
    """`read_file` raises `ConnectorError` here; anything escaping as a bare
    exception would 500 the composer."""
    with pytest.raises(AttachmentError):
        attach.read("report.docx", b"not a zip at all, but long enough to try" * 20)


def test_a_real_docx_is_read():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            "<w:document><w:body><w:p><w:t>Designed the A/B test and computed "
            "the required sample size for the pricing experiment.</w:t></w:p>"
            "</w:body></w:document>",
        )
    a = attach.read("experiment.docx", buf.getvalue())
    assert "sample size" in a.body


def test_the_stored_text_is_capped():
    a = attach.read("big.txt", ("word " * 200_000).encode())
    assert a.chars <= attach.MAX_STORED_CHARS


# --- classification -----------------------------------------------------------


def test_a_job_description_is_recognised():
    text = (
        "About the role\n\nWe are looking for a backend engineer.\n\n"
        "Responsibilities\n- own the platform\n\n"
        "Requirements\n- 5 years of experience with Go\n\nBenefits\n- equity"
    )
    assert attach.classify_kind(text, "posting.pdf") == "job_description"


def test_a_resume_is_recognised():
    text = (
        "Curriculum Vitae\n\nProfessional Summary\nBackend engineer.\n\n"
        "Work experience\nAcme, 2022-2026\n\nEducation\nBSc"
    )
    assert attach.classify_kind(text, "ayaan-cv.pdf") == "resume"


def test_ordinary_prose_is_neither():
    assert attach.classify_kind("A long note about the ward handover process." * 20) == "document"


def test_a_filename_is_a_vote_and_not_a_decision():
    """`resume-feedback.docx` is not a résumé. One filename signal cannot reach
    the floor on its own."""
    assert attach.classify_kind("Some notes about a conversation." * 10,
                                "resume-feedback.docx") == "document"


def test_hints_are_deduplicated_in_order():
    docs = [doc(kind="job_description"), doc(kind="document"), doc(kind="job_description")]
    assert attach.hints(docs) == ("job_description", "document")


# --- what the model sees ------------------------------------------------------


def test_the_prompt_block_fences_the_text():
    """A document contains sentences in the imperative. The delimiter is what
    makes "you will own the roadmap" a quotation rather than an instruction."""
    block = attach.as_prompt([doc(body="You will own the platform roadmap.")])
    assert "<<<document" in block and "document>>>" in block
    assert "You will own the platform roadmap." in block


def test_the_prompt_block_forbids_crediting_and_permits_everything_else():
    block = attach.as_prompt([doc()])
    assert "not evidence" in block
    assert "may NOT credit" in block
    assert "quote it" in block          # the reason it was attached at all


def test_the_prompt_block_is_empty_when_nothing_is_attached():
    assert attach.as_prompt([]) == ""


def test_documents_are_numbered_from_one_to_match_the_chips():
    block = attach.as_prompt([doc(filename="jd.pdf"), doc(filename="notes.txt")])
    assert "[[doc:1]] jd.pdf" in block
    assert "[[doc:2]] notes.txt" in block


def test_a_long_document_is_truncated_for_the_prompt_but_says_so():
    block = attach.as_prompt([doc(body="y" * (attach.MAX_PROMPT_CHARS + 5_000))])
    assert "first" in block and "shown" in block
    assert block.count("y") <= attach.MAX_PROMPT_CHARS + 10


def test_no_more_than_the_per_turn_limit_reaches_the_prompt():
    block = attach.as_prompt([doc(filename=f"{i}.txt") for i in range(10)])
    assert f"[[doc:{attach.MAX_PER_TURN}]]" in block
    assert f"[[doc:{attach.MAX_PER_TURN + 1}]]" not in block


# --- the boundary that matters ------------------------------------------------


def test_document_keys_are_in_their_own_namespace():
    assert attach.keys([doc(), doc()]) == {"doc:1", "doc:2"}


def test_a_document_key_is_matched_by_the_citation_gate():
    """`quality.CITE` has to see `[[doc:1]]` for the allowed-keys check to apply
    to it at all — a key the gate cannot parse is a key nothing enforces."""
    from packages.inference.quality import citations_in

    assert citations_in("As [[doc:1]] says, they want Go.") == ["doc:1"]


def test_citing_a_document_is_allowed_and_does_not_make_it_checkable():
    """The one invariant. `allowed_keys` says the answer was given this;
    `citable_keys` says a stranger could verify it. A document handed over in a
    chat is the first and can never be the second."""
    from packages.inference.answer import Grounding
    from packages.inference.hops import Adjudication
    from packages.inference.intent import Intent
    from packages.retrieval.engine import Retrieval
    from packages.retrieval.rewrite import RewrittenQuery

    g = Grounding(
        tenant_id="t",
        question="q",
        intent=Intent.GENERAL,
        retrieval=Retrieval(
            question="q",
            rewrite=RewrittenQuery(original="q", canonical="q", intent=Intent.GENERAL),
        ),
        adjudication=Adjudication(),
        attachments=[doc(), doc()],
    )
    assert {"doc:1", "doc:2"} <= g.allowed_keys()
    assert not ({"doc:1", "doc:2"} & g.citable_keys())


def test_an_empty_profile_is_still_empty_with_a_document_attached():
    """A file does not make a profile non-empty. If it did, "you have nothing
    here yet" would become an answer that credits somebody for a PDF they
    uploaded thirty seconds ago."""
    from packages.inference.answer import Grounding
    from packages.inference.hops import Adjudication
    from packages.inference.intent import Intent
    from packages.retrieval.engine import Retrieval
    from packages.retrieval.rewrite import RewrittenQuery

    g = Grounding(
        tenant_id="t",
        question="q",
        intent=Intent.GENERAL,
        retrieval=Retrieval(
            question="q",
            rewrite=RewrittenQuery(original="q", canonical="q", intent=Intent.GENERAL),
        ),
        adjudication=Adjudication(),
        attachments=[doc()],
    )
    assert g.is_empty is True
    assert g.has_context is True
    facts = g.as_prompt()
    assert "NOTHING IN THE PROFILE" in facts
    assert "Do not describe them as having any of it." in facts
