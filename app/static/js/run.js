/* Live ingestion progress.
 *
 * Polls a JSON endpoint that reads run state straight out of Postgres, so a
 * reload loses nothing and two tabs agree. Everything here is presentation —
 * if the script never runs, the server-rendered page is still correct, it just
 * stops updating.
 */
(function () {
  "use strict";

  var root = document.getElementById("run");
  if (!root) return;

  var url = root.dataset.statusUrl;
  var POLL_MS = 900;
  var MAX_QUIET_POLLS = 400; // ~6 minutes of no change before giving up

  var els = {
    state: document.getElementById("run-state"),
    title: document.getElementById("run-title"),
    lede: document.getElementById("run-lede"),
    error: document.getElementById("run-error"),
    funnel: document.getElementById("funnel"),
    spent: document.getElementById("tokens-spent"),
    fill: document.getElementById("budget-fill"),
    result: document.getElementById("run-result"),
    artifacts: document.getElementById("result-artifacts"),
    evidence: document.getElementById("result-evidence"),
    skills: document.getElementById("result-skills"),
    notesBlock: document.getElementById("run-notes"),
    notes: document.getElementById("notelist"),
  };

  // The stage a given run state is currently working on, so the funnel can show
  // one row as in-flight rather than the page looking frozen between writes.
  var ACTIVE_STAGE = {
    queued: "enumerate",
    enumerating: "enumerate",
    filtering: "filter",
    triaging: "relevance",
    extracting: "extract",
    committing: "extract",
  };

  var TERMINAL_COPY = {
    done: ["Done", "Everything below is what actually happened, stage by stage."],
    failed: ["That did not work", "Nothing partial was left behind — the run stopped where it failed."],
    budget_exceeded: ["Stopped at the budget", "A stage would have exceeded the token ceiling, so it declined to start."],
    cancelled: ["Cancelled", ""],
  };

  var quiet = 0;
  var lastSignature = "";

  function fmt(n) {
    return (n || 0).toLocaleString();
  }

  function chip(text, kind) {
    var span = document.createElement("span");
    span.className = "chip" + (kind ? " chip--" + kind : "");
    span.textContent = text;
    return span;
  }

  function renderStage(li, data, isActive) {
    li.classList.toggle("is-done", !!data);
    li.classList.toggle("is-active", isActive && !data);
    li.classList.toggle("is-waiting", !data && !isActive);

    var count = li.querySelector(".stage__count");
    var fill = li.querySelector(".stage__fill");
    var meta = li.querySelector(".stage__meta");

    if (!data) {
      if (count) count.textContent = isActive ? "working…" : "—";
      if (fill) fill.style.width = "0%";
      return;
    }

    if (count) count.textContent = data.items_in + " → " + data.items_out;
    if (fill) fill.style.width = data.items_out ? "100%" : "0%";
    if (!meta) return;

    meta.textContent = "";
    if (data.dropped) meta.appendChild(chip(data.dropped + " dropped"));
    Object.keys(data.drops || {}).forEach(function (reason) {
      meta.appendChild(chip(data.drops[reason] + " " + reason.replace(/_/g, " "), "quiet"));
    });
    meta.appendChild(chip(data.model || "no model", data.model ? "model" : "free"));
    if (data.input_tokens) meta.appendChild(chip(fmt(data.input_tokens) + " tokens in"));
    if (data.max_context_tokens) {
      meta.appendChild(chip("largest request " + fmt(data.max_context_tokens) + " tok"));
    }
  }

  function render(payload) {
    if (els.state) {
      els.state.textContent = payload.state;
      els.state.className = "state state--" + payload.state;
    }

    var byStage = {};
    (payload.stages || []).forEach(function (s) {
      byStage[s.stage] = s;
    });
    var active = ACTIVE_STAGE[payload.state];

    Array.prototype.forEach.call(els.funnel.children, function (li) {
      var key = li.dataset.stage;
      renderStage(li, byStage[key], key === active);
    });

    if (els.spent) els.spent.textContent = fmt(payload.tokens_spent);
    if (els.fill && payload.token_budget) {
      els.fill.style.width =
        Math.min(100, (payload.tokens_spent / payload.token_budget) * 100) + "%";
    }

    if (payload.notes && payload.notes.length && els.notes) {
      els.notes.textContent = "";
      payload.notes.forEach(function (note) {
        var li = document.createElement("li");
        li.textContent = note;
        els.notes.appendChild(li);
      });
      els.notesBlock.hidden = false;
    }

    if (!payload.done) return;

    var copy = TERMINAL_COPY[payload.state];
    if (copy) {
      if (els.title) els.title.textContent = copy[0];
      if (els.lede && copy[1]) els.lede.textContent = copy[1];
    }

    if (payload.error && els.error) {
      els.error.textContent = payload.error;
      els.error.hidden = false;
    }

    if (payload.state === "done" && els.result) {
      els.artifacts.textContent = payload.artifacts || 0;
      els.evidence.textContent = payload.evidence || 0;
      els.skills.textContent = (payload.skills || []).length;
      els.result.hidden = false;
    }
  }

  function poll() {
    fetch(url, { headers: { Accept: "application/json" } })
      .then(function (r) {
        if (!r.ok) throw new Error("status " + r.status);
        return r.json();
      })
      .then(function (payload) {
        // Only re-render on change: repainting every 900ms makes selection
        // impossible and the page feel jittery.
        var signature = JSON.stringify(payload);
        if (signature !== lastSignature) {
          lastSignature = signature;
          quiet = 0;
          render(payload);
        } else {
          quiet += 1;
        }
        if (!payload.done && quiet < MAX_QUIET_POLLS) {
          setTimeout(poll, POLL_MS);
        }
      })
      .catch(function () {
        // A dropped request is not a failed run. Back off and try again; the
        // run's real state is in the database either way.
        quiet += 1;
        if (quiet < MAX_QUIET_POLLS) setTimeout(poll, POLL_MS * 3);
      });
  }

  poll();
})();
