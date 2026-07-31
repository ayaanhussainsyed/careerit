/* Two professions, side by side.
 *
 * The tree comes from `tree.js` — the same drawing the Inference tab uses, with
 * different chrome around it. What is here is the form, the stream, and the
 * table: three profiles' worth of structured data that would be unreadable as
 * paragraphs and is trivial to scan as rows.
 *
 * Degrades. Without this file the page still renders, the form still posts, and
 * the server still answers; it just stops being live.
 */
(function () {
  "use strict";

  var root = document.getElementById("cmp");
  if (!root) return;

  var RUN_URL = root.dataset.runUrl;

  var els = {
    tree: document.getElementById("cmp-tree"),
    canvas: document.getElementById("tree-canvas"),
    note: document.getElementById("tree-note"),
    fit: document.getElementById("tree-fit"),
    zoomIn: document.getElementById("tree-in"),
    zoomOut: document.getElementById("tree-out"),
    full: document.getElementById("tree-full"),
    replay: document.getElementById("tree-replay"),
    grip: document.getElementById("inf-grip"),
    stream: document.getElementById("cmp-stream"),
    intro: document.getElementById("cmp-intro"),
    form: document.getElementById("cmp-form"),
    input: document.getElementById("cmp-input"),
    go: document.getElementById("cmp-go"),
    suggest: document.getElementById("cmp-suggest"),
    verdict: document.getElementById("cmp-verdict")
  };

  var Tree = window.DerivationTree(els.canvas, { note: els.note });
  var state = { busy: false, sources: [] };

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function el(tag, cls, html) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (html != null) node.innerHTML = html;
    return node;
  }

  var STAGE_WORDS = {
    field: "working out what field you're in",
    field_known: "read your field off the graph",
    searching: "searching the web for both",
    searched_web: "read the sources",
    profiling: "working out what each profession is",
    anchoring: "anchoring every skill onto the ontology",
    related: "measuring the overlap",
    degraded: "falling back"
  };

  // ==========================================================================
  // Rendering
  // ==========================================================================

  var Render = {
    all: function (data) {
      state.sources = data.sources || [];
      els.stream.innerHTML = "";

      els.stream.appendChild(Render.verdict(data));
      els.stream.appendChild(Render.profiles(data));
      if ((data.differences || []).length) {
        els.stream.appendChild(Render.differences(data));
      }
      els.stream.appendChild(Render.sources(data.sources));

      els.verdict.hidden = false;
      els.verdict.textContent = (data.relation || {}).verdict || "";
      els.verdict.className = "inf__chip inf__chip--" + ((data.relation || {}).verdict || "");

      if (Tree && data.tree) Tree.render(data.tree, { animate: true });
      els.stream.scrollTop = 0;
    },

    /* The finding, first and on its own. It is computed from set arithmetic over
     * the ontology rather than asserted by a model, so it is the one line on the
     * page that is checkable — and the shared list underneath it is the check. */
    verdict: function (data) {
      var r = data.relation || {};
      var wrap = el("section", "cmp__verdict cmp__verdict--" + (r.verdict || "unknown"));
      wrap.appendChild(el("div", "cmp__verdict-head",
        '<span class="cmp__verdict-word">' + esc(r.verdict || "unknown") + "</span>" +
        '<span class="cmp__verdict-num">' + Math.round((r.overlap || 0) * 100) + "% overlap</span>"));
      wrap.appendChild(el("p", "cmp__verdict-line", esc(r.headline || "")));

      if ((r.shared || []).length) {
        wrap.appendChild(el("div", "cmp__shared",
          '<span class="cmp__shared-label">both are asked for</span>' +
          r.shared.map(function (s) {
            return '<span class="chip' + (s.standing === "held" ? " chip--held" : "") + '">' +
              esc(s.label || s.name) + "</span>";
          }).join("")));
      }
      return wrap;
    },

    profiles: function (data) {
      var wrap = el("section", "cmp__cols");
      [data.a, data.b].forEach(function (p) {
        var col = el("div", "cmp__col" + (p.is_yours ? " cmp__col--yours" : ""));
        col.appendChild(el("h2", "cmp__title",
          esc(p.title) + (p.is_yours ? '<span class="cmp__tag">you</span>' : "")));
        if (p.summary) col.appendChild(el("p", "cmp__summary", esc(p.summary)));

        var facts = [];
        if (p.pay && p.pay.range) {
          facts.push(Render.fact("pay", p.pay.range, p.pay.note, p.pay.sources));
        }
        if (p.outlook && p.outlook.direction && p.outlook.direction !== "unknown") {
          facts.push(Render.fact("outlook", p.outlook.direction, p.outlook.note,
                                 p.outlook.sources, "chip--" + p.outlook.direction));
        }
        if (p.entry) facts.push(Render.fact("getting in", p.entry, "", []));
        if (facts.length) col.appendChild(el("div", "cmp__facts", facts.join("")));

        col.appendChild(el("div", "cmp__group", "asked for"));
        var list = el("ul", "cmp__skills");
        (p.skills || []).forEach(function (s) {
          var mark = s.standing === "held"
            ? '<span class="chip chip--held">you can prove this</span>'
            : s.standing === "refused"
              ? '<span class="chip chip--near">nearly</span>' : "";
          list.appendChild(el("li", "cmp__skill",
            '<span class="cmp__skill-name">' + esc(s.label || s.name) + "</span>" +
            mark + Render.cites(s.sources) +
            (s.why ? '<span class="cmp__skill-why">' + esc(s.why) + "</span>" : "")));
        });
        col.appendChild(list);

        if ((p.adjacent || []).length) {
          col.appendChild(el("div", "cmp__group", "leads to"));
          var near = el("ul", "cmp__skills");
          p.adjacent.forEach(function (a) {
            near.appendChild(el("li", "cmp__skill",
              '<span class="cmp__skill-name">' + esc(a.title) + "</span>" +
              (a.why ? '<span class="cmp__skill-why">' + esc(a.why) + "</span>" : "") +
              (a.skills || []).map(function (s) {
                return '<span class="chip">' + esc(s) + "</span>";
              }).join("")));
          });
          col.appendChild(near);
        }
        wrap.appendChild(col);
      });
      return wrap;
    },

    fact: function (label, value, note, sources, cls) {
      return '<div class="cmp__fact"><span class="cmp__fact-label">' + esc(label) +
        '</span><span class="cmp__fact-value ' + (cls || "") + '">' + esc(value) +
        "</span>" + (note ? '<span class="cmp__fact-note">' + esc(note) + "</span>" : "") +
        Render.cites(sources) + "</div>";
    },

    /* The table the two columns cannot be. A difference is a statement about
     * both at once, and reading it as two separate bullet lists means holding
     * one side in your head while you scroll the other. */
    differences: function (data) {
      var wrap = el("section", "cmp__diffs");
      wrap.appendChild(el("div", "cmp__group", "where they actually differ"));
      var table = el("table", "difftable");
      table.innerHTML =
        "<thead><tr><th></th><th>" + esc(data.a.title) +
        '<span class="cmp__tag">you</span></th><th>' + esc(data.b.title) +
        "</th></tr></thead>";
      var body = el("tbody");
      (data.differences || []).forEach(function (d) {
        body.appendChild(el("tr", null,
          "<th>" + esc(d.axis) + Render.cites(d.sources) + "</th>" +
          "<td>" + esc(d.a) + "</td><td>" + esc(d.b) + "</td>"));
      });
      table.appendChild(body);
      wrap.appendChild(table);
      return wrap;
    },

    cites: function (ns) {
      return (ns || []).slice(0, 3).map(function (n) {
        var src = state.sources[n - 1];
        return '<a class="cite cite--source" target="_blank" rel="noopener noreferrer" href="' +
          esc(src ? src.url : "#") + '" title="' + esc(src ? src.title : "source " + n) +
          '">' + esc(src ? src.host : String(n)) + "</a>";
      }).join("");
    },

    sources: function (list) {
      var wrap = el("section", "srcs");
      wrap.appendChild(el("div", "srcs__label",
        (list || []).length + " sources read just now"));
      var body = el("div", "srcs__list");
      (list || []).forEach(function (s) {
        var a = el("a", "src");
        a.href = s.url; a.target = "_blank"; a.rel = "noopener noreferrer";
        a.innerHTML = '<span class="src__n">[' + s.n + ']</span>' +
          '<span class="src__title">' + esc(s.title || s.url) + "</span>" +
          '<span class="src__host">' + esc(s.host) + "</span>";
        body.appendChild(a);
      });
      wrap.appendChild(body);
      return wrap;
    },

    working: function () {
      var box = el("section", "cmp__working");
      box.innerHTML =
        '<div class="msg__pending"><span class="inf__star" aria-hidden="true"></span>' +
        '<span class="msg__pending-word">starting</span>' +
        '<span class="msg__pending-time"></span></div>' +
        '<div class="msg__work-body"></div>';
      return {
        node: box,
        word: box.querySelector(".msg__pending-word"),
        time: box.querySelector(".msg__pending-time"),
        log: box.querySelector(".msg__work-body")
      };
    },

    fail: function (message) {
      els.stream.innerHTML = "";
      els.stream.appendChild(el("div", "msg__error", esc(message)));
    }
  };

  // ==========================================================================
  // The stream
  // ==========================================================================

  function compare(target) {
    if (state.busy || !target) return;
    state.busy = true;
    els.go.disabled = true;
    els.verdict.hidden = true;
    if (Tree) Tree.blank();

    els.stream.innerHTML = "";
    els.stream.appendChild(el("div", "cmp__asked",
      esc(root.dataset.role || "your field") + " &nbsp;↔&nbsp; " + esc(target)));
    var box = Render.working();
    els.stream.appendChild(box.node);

    var started = Date.now();
    var timer = window.setInterval(function () {
      box.time.textContent = Math.round((Date.now() - started) / 1000) + "s";
    }, 1000);

    function stop() {
      window.clearInterval(timer);
      state.busy = false;
      els.go.disabled = false;
    }

    fetch(RUN_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target: target })
    }).then(function (res) {
      if (!res.ok) {
        return res.json().catch(function () { return {}; }).then(function (b) {
          throw new Error(b.error || ("The server said " + res.status + "."));
        });
      }
      if (!res.body) throw new Error("Your browser cannot read a streaming response.");

      var reader = res.body.getReader();
      var decoder = new TextDecoder();
      var buffer = "";

      function handle(frame) {
        var name = "", data = "";
        frame.split("\n").forEach(function (line) {
          if (line.indexOf("event:") === 0) name = line.slice(6).trim();
          else if (line.indexOf("data:") === 0) data += line.slice(5).trim();
        });
        if (!name || !data) return;          // heartbeats land here
        var payload;
        try { payload = JSON.parse(data); } catch (e) { return; }

        if (name === "stage") {
          var word = STAGE_WORDS[payload.name] || payload.name;
          box.word.textContent = word;
          box.log.appendChild(el("div", "msg__stage", "<b>" + esc(word) + "</b>" +
            esc(detailOf(payload.name, payload.detail || {}))));
        } else if (name === "result") {
          stop();
          if (payload.error && !(payload.a.skills || []).length) {
            Render.fail(payload.error);
            return;
          }
          Render.all(payload);
        } else if (name === "error") {
          stop();
          Render.fail(payload.error || "Something went wrong.");
        }
      }

      function pump() {
        return reader.read().then(function (chunk) {
          if (chunk.done) return;
          buffer += decoder.decode(chunk.value, { stream: true });
          var frames = buffer.split("\n\n");
          buffer = frames.pop();
          frames.forEach(handle);
          return pump();
        });
      }
      return pump();
    }).catch(function (err) {
      Render.fail(err.message || String(err));
    }).then(stop);
  }

  function detailOf(name, d) {
    if (name === "field_known") return " — " + (d.role || "unknown") + " vs " + (d.target || "");
    if (name === "searched_web") return " — " + (d.usable || 0) + " usable pages";
    if (name === "related") {
      return " — " + d.verdict + ", " + Math.round((d.overlap || 0) * 100) + "% overlap, " +
        (d.shared || 0) + " shared";
    }
    return "";
  }

  // ==========================================================================
  // Chrome
  // ==========================================================================

  els.form.addEventListener("submit", function (e) {
    e.preventDefault();
    compare(els.input.value.trim());
  });
  els.suggest.addEventListener("click", function (e) {
    var chip = e.target.closest ? e.target.closest(".inf__hero-chip") : null;
    if (!chip) return;
    els.input.value = chip.dataset.q;
    compare(chip.dataset.q);
  });

  if (Tree) {
    els.fit.addEventListener("click", function () { Tree.fit(); });
    els.replay.addEventListener("click", function () { Tree.replay(); });
    els.zoomIn.addEventListener("click", function () { Tree.zoomBy(1.25); });
    els.zoomOut.addEventListener("click", function () { Tree.zoomBy(1 / 1.25); });
  }

  function setFull(on) {
    els.tree.classList.toggle("is-full", on);
    document.body.classList.toggle("has-fulltree", on);
    els.full.setAttribute("aria-pressed", on ? "true" : "false");
    els.full.classList.toggle("is-on", on);
    window.requestAnimationFrame(function () { if (Tree) Tree.fit(); });
  }
  els.full.addEventListener("click", function () {
    setFull(!els.tree.classList.contains("is-full"));
  });
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    if (Tree && Tree.pinned) { Tree.pin(null); return; }
    if (els.tree.classList.contains("is-full")) setFull(false);
  });

  // The splitter. Same contract as the Inference tab — one CSS property, a
  // fraction in storage, both panels clamped — see infer.js for the why.
  (function splitter() {
    var KEY = "careerit.compare.treeFraction";
    var MIN = 380, MIN_RIGHT = 420, dragging = false;

    function apply(fraction, silent) {
      var total = window.innerWidth || 1;
      var px = Math.max(MIN, Math.min(Math.round(fraction * total), total - MIN_RIGHT));
      if (total < MIN + MIN_RIGHT) return;
      root.style.setProperty("--tree-w", px + "px");
      els.grip.setAttribute("aria-valuenow", Math.round((px / total) * 100));
      if (!silent) { try { localStorage.setItem(KEY, String(px / total)); } catch (e) {} }
      if (Tree) Tree.fit();
    }

    els.grip.addEventListener("pointerdown", function (e) {
      dragging = true;
      els.grip.setPointerCapture(e.pointerId);
      els.grip.classList.add("is-dragging");
      document.body.classList.add("is-resizing");
      e.preventDefault();
    });
    els.grip.addEventListener("pointermove", function (e) {
      if (!dragging) return;
      apply((e.clientX - root.getBoundingClientRect().left) / (window.innerWidth || 1));
    });
    function stop(e) {
      if (!dragging) return;
      dragging = false;
      try { els.grip.releasePointerCapture(e.pointerId); } catch (err) {}
      els.grip.classList.remove("is-dragging");
      document.body.classList.remove("is-resizing");
    }
    els.grip.addEventListener("pointerup", stop);
    els.grip.addEventListener("pointercancel", stop);
    els.grip.addEventListener("dblclick", function () {
      root.style.removeProperty("--tree-w");
      try { localStorage.removeItem(KEY); } catch (e) {}
      if (Tree) Tree.fit();
    });
    els.grip.addEventListener("keydown", function (e) {
      var step = e.shiftKey ? 0.06 : 0.02;
      var current = els.tree.getBoundingClientRect().width / (window.innerWidth || 1);
      if (e.key === "ArrowLeft") { apply(current - step); e.preventDefault(); }
      else if (e.key === "ArrowRight") { apply(current + step); e.preventDefault(); }
    });

    var stored = parseFloat((function () {
      try { return localStorage.getItem(KEY); } catch (e) { return null; }
    })());
    if (isFinite(stored) && stored > 0 && stored < 1) apply(stored, true);
  })();

  // Deep link: /you/compare?q=registered+nurse runs on arrival.
  if (root.dataset.target) compare(root.dataset.target);
  else els.input.focus();
})();
