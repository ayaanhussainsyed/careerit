"""The Inference tab: a conversation with your own graph, and — as the other
modes land — with the market it sits in.

The answer endpoint streams. That is not a flourish — the pipeline behind one
question is a query rewrite, three retrieval channels, a rerank, two or three
graph traversals, a synthesis pass and a quality check, and on a cold cache that
is several seconds. A spinner for several seconds reads as broken; the same wait
with `rewriting your question → searching 3 channels → checking the answer`
reads as work, and it is *true*, which is the part that matters here. Every
stage line the browser draws is a real stage that really ran.

Mechanically: `answer.ask` is synchronous and calls back as it goes, so it runs
on a worker thread and pushes stages onto a queue that the response generator
drains. The alternative — buffering the stages and flushing them at the end —
would produce the same bytes in the wrong order in time, which is the one thing
streaming exists to avoid.

Everything the generator needs is captured **before** it is returned. A Flask
generator body runs after the request context has been torn down, so `session`,
`g` and `request` are all gone by the time the first byte is written. That now
includes the loaded attachments and the routing decision, both of which are
resolved on the request thread for exactly this reason.
"""
from __future__ import annotations

import json
import logging
import queue
import threading

from flask import Response, jsonify, render_template, request, stream_with_context

from app.common.decorators import api_login_required, onboarding_required
from app.infer import bp
from app.services.tenant import current_tenant, request_bundle
from packages.inference import answer as answer_mod
from packages.inference import attachments as attach_mod
from packages.inference import modes as modes_mod
from packages.inference import store as infer_store
from packages.inference.modes import Mode

logger = logging.getLogger(__name__)

# Sent when the pipeline is slow enough that a proxy might otherwise close the
# connection. SSE comments are ignored by EventSource and cost two bytes.
HEARTBEAT = ": keep-alive\n\n"

# Total bytes one attach request may carry. Enforced here rather than as Flask's
# global `MAX_CONTENT_LENGTH` because the Sources upload path deliberately
# allows more, and a global cap would reject those with a bare 413 from the
# framework instead of the sentence the connector wants to say.
MAX_ATTACH_BYTES = 12 * 1024 * 1024

# The starter questions, per mode. One per capability, phrased the way somebody
# would actually type them rather than as a feature list. The unavailable modes
# carry theirs already: they are what the mode will do, and showing them is more
# honest than an empty panel that implies the mode does nothing.
STARTERS: dict[Mode, list[dict]] = {
    Mode.AUTO: [
        {"label": "What am I credited with?",
         "q": "What skills am I credited with, and which ones did you work out rather than read?"},
        {"label": "What kind of engineer am I?",
         "q": "What kind of engineer am I, overall?"},
        {"label": "Do I have evidence for…",
         "q": "Do I have evidence for distributed systems?"},
        {"label": "Rank my strongest proof",
         "q": "What is my strongest evidence for Python, ranked?"},
        {"label": "Back in March",
         "q": "What did my profile look like in March?"},
    ],
    Mode.SKILL: [
        {"label": "What am I credited with?",
         "q": "What skills am I credited with, and which ones did you work out rather than read?"},
        {"label": "What kind of engineer am I?",
         "q": "What kind of engineer am I, overall?"},
        {"label": "Do I have evidence for…",
         "q": "Do I have evidence for distributed systems?"},
        {"label": "Rank my strongest proof",
         "q": "What is my strongest evidence for Python, ranked?"},
        {"label": "What did you refuse?",
         "q": "Which skills did the graph reach and refuse to credit, and why?"},
        {"label": "Back in March",
         "q": "What did my profile look like in March?"},
    ],
    Mode.MARKET: [
        {"label": "What's rising in my field?",
         "q": "Which skills are rising in my field right now, not just which are common?"},
        {"label": "Pull requirements from a posting",
         "q": "Extract the weighted requirements from this job description and split must-haves from nice-to-haves."},
        {"label": "What pays most?",
         "q": "Which skills in my field carry the highest salary impact right now?"},
        {"label": "Who is hiring for this?",
         "q": "Which companies are currently posting for this skill set, and what do their stacks look like?"},
    ],
    Mode.GAP: [
        {"label": "Am I ready for this?",
         "q": "Am I ready for a senior backend role? Rank exactly what is missing."},
        {"label": "Compare me against several roles",
         "q": "Compare me against three target roles at once and show where I am closest."},
        {"label": "What can I prove in 48 hours?",
         "q": "Which of my gaps could actually produce hard proof inside 48 hours?"},
        {"label": "What nearly closes already?",
         "q": "Which gaps does my existing evidence nearly close?"},
    ],
    Mode.RESUME: [
        {"label": "Compile for a role",
         "q": "Compile a résumé from my graph for a backend engineering role."},
        {"label": "Tailor to this posting",
         "q": "Tailor a résumé to the posting I attached, citing only evidence that exists."},
        {"label": "Diff two versions",
         "q": "Diff the last two résumés you produced and show what changed."},
        {"label": "Cover letter",
         "q": "Write a cover letter under the same evidence rules."},
    ],
}


@bp.route("/infer")
@onboarding_required
def index():
    bundle = request_bundle()
    tenant_id = current_tenant()
    profile = bundle["profile"] or {}
    name = (profile.get("display_name") or "").split("@")[0] or "You"

    try:
        threads = infer_store.list_threads(tenant_id)
    except Exception:  # noqa: BLE001
        # The tab is useful with no history; it is useless if a listing error
        # takes the page down. Logged, and the rail simply renders empty.
        logger.exception("could not list inference threads")
        threads = []

    return render_template(
        "infer/index.html",
        threads=threads,
        modes=modes_mod.picker(),
        starters={m.value: s for m, s in STARTERS.items()},
        display_name=name,
        active_run=bundle["active_run"],
    )


# --- threads ------------------------------------------------------------------


@bp.route("/infer/threads", methods=["GET"])
@api_login_required
def threads():
    return jsonify({"threads": infer_store.list_threads(current_tenant())})


@bp.route("/infer/threads", methods=["POST"])
@api_login_required
def new_thread():
    payload = request.get_json(silent=True) or {}
    title = (payload.get("title") or "New thread").strip() or "New thread"
    mode = modes_mod.parse(payload.get("mode"))
    return jsonify(
        infer_store.create_thread(current_tenant(), title=title, mode=mode.value)
    ), 201


@bp.route("/infer/threads/<thread_id>", methods=["GET"])
@api_login_required
def thread_detail(thread_id: str):
    tenant_id = current_tenant()
    thread = infer_store.get_thread(tenant_id, thread_id)
    if not thread:
        return jsonify({"error": "No such thread."}), 404
    return jsonify({
        "thread": thread,
        "messages": infer_store.messages(tenant_id, thread_id),
        "attachments": [a.to_dict() for a in attach_mod.for_thread(tenant_id, thread_id)],
    })


@bp.route("/infer/threads/<thread_id>/mode", methods=["POST"])
@api_login_required
def thread_mode(thread_id: str):
    """Change an existing thread's mode. Persisted so a reload restores it."""
    tenant_id = current_tenant()
    if not infer_store.get_thread(tenant_id, thread_id):
        return jsonify({"error": "No such thread."}), 404
    mode = modes_mod.parse((request.get_json(silent=True) or {}).get("mode"))
    infer_store.set_mode(tenant_id, thread_id, mode.value)
    return jsonify({"thread_id": thread_id, "mode": mode.value})


@bp.route("/infer/threads/<thread_id>", methods=["DELETE"])
@api_login_required
def drop_thread(thread_id: str):
    if not infer_store.delete_thread(current_tenant(), thread_id):
        return jsonify({"error": "No such thread."}), 404
    return jsonify({"deleted": thread_id})


# --- attachments --------------------------------------------------------------


@bp.route("/infer/attach", methods=["POST"])
@api_login_required
def attach():
    """Read one or more documents for the next turn.

    Uploaded *before* the question is sent, which is why nothing here knows a
    thread id. The rows are bound to a thread by `ask`; anything never sent is
    collected by `attachments.sweep_orphans`.

    Partial success is a success. Three files where one is a scanned PDF should
    attach the two that read and say why the third did not — refusing all three
    because of one makes the person guess which.
    """
    tenant_id = current_tenant()
    uploads = [f for f in request.files.getlist("files") if f and f.filename]
    if not uploads:
        return jsonify({"error": "No file was received."}), 400
    if len(uploads) > attach_mod.MAX_PER_TURN:
        return jsonify({
            "error": f"That's more than {attach_mod.MAX_PER_TURN} files. Past that "
                     f"it's a corpus, and a corpus belongs in Sources where it "
                     f"gets read properly and tiered."
        }), 400

    saved, problems, total = [], [], 0
    for upload in uploads:
        data = upload.read()
        total += len(data)
        if total > MAX_ATTACH_BYTES:
            problems.append(
                f"{upload.filename}: over {MAX_ATTACH_BYTES // (1024 * 1024)} MB "
                f"in one go — send fewer at a time."
            )
            break
        try:
            attachment = attach_mod.read(upload.filename, data)
            saved.append(attach_mod.save(tenant_id, attachment).to_dict())
        except attach_mod.AttachmentError as exc:
            problems.append(str(exc))
        except Exception as exc:  # noqa: BLE001 - a bad file cannot 500 the composer
            logger.exception("attachment failed for %s", upload.filename)
            problems.append(f"{upload.filename} could not be read ({exc}).")

    if not saved:
        return jsonify({"error": " ".join(problems) or "Nothing could be read."}), 400
    return jsonify({"attachments": saved, "problems": problems})


# --- the answer ---------------------------------------------------------------


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@bp.route("/infer/ask", methods=["POST"])
@api_login_required
def ask():
    """Stream one answer. `text/event-stream`, one JSON object per event."""
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    attachment_ids = [
        str(i) for i in (payload.get("attachment_ids") or []) if i
    ][:attach_mod.MAX_PER_TURN]

    # A question is optional when a document came with it. Dropping a job
    # description in and pressing send is a complete request — "here, look at
    # this" — and demanding a sentence to go with it is the app asking the
    # person to restate what they just handed over.
    if not question and not attachment_ids:
        return jsonify({"error": "Ask something."}), 400
    if len(question) > 1000:
        return jsonify({"error": "That's too long — ask it in a sentence."}), 400

    # --- captured while the request context still exists ---------------------
    tenant_id = current_tenant()
    bundle = request_bundle()
    profile = bundle["profile"] or {}
    display_name = (profile.get("display_name") or "").split("@")[0] or "You"

    try:
        docs = attach_mod.load(tenant_id, attachment_ids)
    except Exception:  # noqa: BLE001
        # A document that cannot be re-read is a worse answer, not no answer.
        logger.exception("could not load attachments %s", attachment_ids)
        docs = []

    if not question and docs:
        question = _implied_question(docs)

    # The thread is resolved BEFORE routing, because routing now reads the mode
    # the last answer ran as — a follow-up like "export it as a PDF" or "and for
    # the senior role?" has no routing signal of its own, and continuing in the
    # mode the conversation was already in is the only correct reading. It also
    # means a bad thread id 404s before any work is done.
    requested = modes_mod.parse(payload.get("mode"))
    thread_id = (payload.get("thread_id") or "").strip()
    try:
        if thread_id:
            thread = infer_store.get_thread(tenant_id, thread_id)
            if not thread:
                return jsonify({"error": "No such thread."}), 404
            context = infer_store.context_for(tenant_id, thread_id)
        else:
            thread = infer_store.create_thread(
                tenant_id,
                title=infer_store.title_from(question),
                mode=requested.value,
            )
            thread_id = thread["id"]
            # A thread one statement old has no past. Skipping the query is not
            # a micro-optimisation here: it is a whole round trip on the first
            # question of every conversation, which is the one people judge.
            context = {"history": [], "last_mode": None}

        history = context["history"]
        routing = modes_mod.route(
            question,
            requested=requested,
            attachment_hints=attach_mod.hints(docs),
            previous=context["last_mode"],
        )

        user_message = infer_store.add_message(
            tenant_id, thread_id, role="user", body=question
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("could not open an inference thread")
        return jsonify({"error": f"Could not start that: {exc}"}), 500

    if attachment_ids:
        # Binding is what lets a reload draw a document under the turn it was
        # sent with. Its own try block, and outside the one above, because it is
        # the least important thing on this path: the documents have already been
        # read and are already in `docs`, so a failure here costs a detail on a
        # future reload and must not cost the answer somebody is waiting for.
        try:
            attach_mod.bind(
                tenant_id, attachment_ids,
                thread_id=thread_id,
                message_id=(user_message or {}).get("id"),
            )
        except Exception:  # noqa: BLE001
            logger.exception("could not bind attachments to %s", thread_id)

    events: queue.Queue = queue.Queue()
    DONE = object()

    def run() -> None:
        try:
            # `answer.respond` is the dispatch point, not this function. The
            # HTTP layer captures a request, starts a thread and streams what
            # comes back; which pipeline ran is not its business, and keeping it
            # that way is what makes adding a mode a change in one module.
            result = answer_mod.respond(
                tenant_id,
                question,
                routing=routing,
                history=history,
                display_name=display_name,
                bundle=bundle,
                attachments=docs,
                on_stage=lambda name, detail: events.put(("stage", {"name": name, "detail": detail})),
            )
            try:
                infer_store.add_message(
                    tenant_id, thread_id,
                    role="assistant",
                    body=result.text,
                    trace=result.trace,
                    tree=result.tree,
                    verdict=result.verdict,
                    mode=result.mode.value,
                )
            except Exception:  # noqa: BLE001
                # The answer is correct and the person is waiting for it.
                # Failing to persist it is a real problem and a loud log line;
                # it is not a reason to withhold what was computed.
                logger.exception("could not persist the answer")
            events.put(("answer", {**result.to_dict(), "thread_id": thread_id}))
        except Exception as exc:  # noqa: BLE001
            logger.exception("inference failed")
            events.put(("error", {"error": str(exc)[:400]}))
        finally:
            events.put((DONE, None))

    worker = threading.Thread(target=run, name="skill-inference", daemon=True)
    worker.start()

    @stream_with_context
    def stream():
        yield _sse("open", {"thread_id": thread_id, "question": question})
        # Emitted before any stage, because the mode decides what the stages
        # will be. Showing "walking your graph" first and revealing a second
        # later that a different machine was picked reads as a correction.
        yield _sse("routing", {
            **routing.to_trace(),
            "label": routing.mode.spec.label,
            "detected_label": routing.detected.spec.label,
            "attachments": [a.to_dict() for a in docs],
        })
        while True:
            try:
                name, data = events.get(timeout=10)
            except queue.Empty:
                yield HEARTBEAT
                continue
            if name is DONE:
                break
            yield _sse(name, data)
        yield _sse("close", {"thread_id": thread_id})

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            # nginx buffers `text/event-stream` by default and would hold the
            # whole response until the last stage, which is exactly the failure
            # this endpoint is shaped to avoid.
            "X-Accel-Buffering": "no",
        },
    )


def _implied_question(docs: list) -> str:
    """What a bare document means, said out loud.

    Written into the thread as the person's turn rather than left blank, because
    an empty user message renders as an empty bubble and reads as a bug on
    reload. Phrased by document kind: a job description sent with no words is a
    request to be measured against it, and a document that is anything else is a
    request to look at it.
    """
    names = ", ".join(d.filename for d in docs[:2])
    if any(d.kind == "job_description" for d in docs):
        return f"Here is a job description ({names}). How do I compare against it?"
    if any(d.kind == "resume" for d in docs):
        return f"Here is my résumé ({names}). What does it claim that my graph cannot back?"
    return f"Have a look at {names}."


@bp.route("/infer/tree/<thread_id>")
@api_login_required
def latest_tree(thread_id: str):
    """The last tree drawn in a thread — what the panel restores on reload."""
    tree = infer_store.latest_tree(current_tenant(), thread_id)
    if tree is None:
        return jsonify({"error": "Nothing drawn yet."}), 404
    return jsonify(tree)
