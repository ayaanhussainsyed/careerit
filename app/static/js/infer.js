/* Inference — the conversation, and the derivation drawn beside it.
 *
 * Five parts, deliberately not a framework:
 *
 *   Md    A small markdown renderer. Small because the answers are generated
 *         against a prompt that specifies exactly which constructs may appear
 *         — bold, lists, headings, code, citations — so a general parser would
 *         be several kilobytes of handling for syntax that is never emitted.
 *
 *   Tree  The binary derivation. Laid out with the textbook binary-tree rule,
 *         rotated: in-order position becomes the row, depth becomes the column.
 *         Rotating it is what makes wide text boxes work — a tree drawn the
 *         usual way needs a column per leaf and a profile has a lot of leaves.
 *
 *   Modes Which machine answers. The picker is the only place the choice is
 *         made; the server routes independently and reports what it did, and
 *         the two are never assumed to agree — see the `routing` event.
 *
 *   Docs  Documents attached to a turn. Uploaded ahead of the question so the
 *         wait happens while the person is still typing rather than after they
 *         press send.
 *
 *   Chat  Server-sent events over `fetch`, because the stream is a POST and
 *         `EventSource` can only issue a GET.
 *
 * Everything degrades. If this file never runs, the page still renders and the
 * server still answers; it just stops being live.
 */
(function () {
  "use strict";

  var root = document.getElementById("inf");
  if (!root) return;

  var ASK_URL = root.dataset.askUrl;
  var THREADS_URL = root.dataset.threadsUrl;
  var ATTACH_URL = root.dataset.attachUrl;

  function parseData(name, fallback) {
    try { return JSON.parse(root.dataset[name]); } catch (e) { return fallback; }
  }
  var MODES = parseData("modes", []);
  var STARTERS = parseData("starters", {});

  var MODE_BY_VALUE = {};
  MODES.forEach(function (m) { MODE_BY_VALUE[m.value] = m; });

  var els = {
    main: root.querySelector(".inf__main"),
    stream: document.getElementById("inf-stream"),
    hero: document.getElementById("inf-hero"),
    heroTitle: document.getElementById("inf-hero-title"),
    heroSub: document.getElementById("inf-hero-sub"),
    heroChips: document.getElementById("inf-hero-chips"),
    headSub: document.getElementById("inf-headsub"),
    input: document.getElementById("inf-input"),
    send: document.getElementById("inf-send"),
    hint: document.getElementById("inf-hint"),
    intent: document.getElementById("inf-intent"),
    verdict: document.getElementById("inf-verdict"),
    threads: document.getElementById("inf-threads"),
    newThread: document.getElementById("inf-new"),
    threadsWrap: document.getElementById("threads"),
    threadsBtn: document.getElementById("threads-btn"),
    threadsMenu: document.getElementById("threads-menu"),
    threadsCount: document.getElementById("threads-count"),
    pick: document.getElementById("modepick"),
    pickBtn: document.getElementById("modepick-btn"),
    pickLabel: document.getElementById("modepick-label"),
    pickMenu: document.getElementById("modepick-menu"),
    attach: document.getElementById("inf-attach"),
    file: document.getElementById("inf-file"),
    docs: document.getElementById("inf-docs"),
    canvas: document.getElementById("tree-canvas"),
    treeNote: document.getElementById("tree-note"),
    replay: document.getElementById("tree-replay"),
    fit: document.getElementById("tree-fit"),
    zoomIn: document.getElementById("tree-in"),
    zoomOut: document.getElementById("tree-out"),
    wide: document.getElementById("tree-wide"),
    full: document.getElementById("tree-full"),
    tree: document.getElementById("inf-tree"),
    grip: document.getElementById("inf-grip")
  };

  var state = {
    threadId: null,
    busy: false,
    lastTree: null,
    mode: "auto",
    docs: [],        // [{id, filename, kind, kind_label, chars, state}]
    uploading: 0,
    // The sources behind the answer currently on screen. Held so an inline
    // `[[source:3]]` can resolve to a host and a URL — the prose carries only
    // the number.
    sources: []
  };

  // The opening copy, captured before anything is allowed to overwrite it. It
  // is the page's own writing rather than a mode's one-line blurb, and `auto`
  // restores it whenever the hero is redrawn.
  var HERO = {
    title: els.heroTitle.textContent,
    sub: els.heroSub.textContent.replace(/\s+/g, " ").trim()
  };

  // What each pipeline stage is called while you wait for it. These are the
  // real stage names the engine emits — the list is not decorative, and if a
  // stage is added server-side and not added here it shows its raw name rather
  // than silently disappearing.
  var STAGE_WORDS = {
    reading: "reading what you attached",
    // --- market and gap ---
    field: "working out what field you're in",
    field_known: "read your field off the graph",
    searching: "searching the web",
    searched_web: "found sources",
    reading_web: "reading the pages themselves",
    read_web: "read them",
    extracting: "pulling out what the market asks for",
    joining: "matching that against your graph",
    joined: "matched",
    subtracting: "subtracting what you can already prove",
    ranking: "ranking what's missing",
    ranked: "ranked",
    // --- skill inference ---
    rewrite: "reading your question",
    rewritten: "rewriting it for the index",
    searched: "searching meaning, terms and trigrams",
    reranked: "re-reading what came back",
    grounding: "walking your graph",
    grounded: "gathering the evidence",
    writing: "writing the answer",
    checking: "checking it against your graph",
    repairing: "that didn't hold up — fixing it",
    discarded: "discarding it and answering from the graph",
    degraded: "falling back to the graph",
    done: "done"
  };

  // ==========================================================================
  // Markdown
  // ==========================================================================

  var Md = {
    escape: function (s) {
      return String(s == null ? "" : s)
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    },

    citeLabel: function (key) {
      var parts = key.split(":");
      if (parts[0] === "skill" || parts[0] === "cluster") {
        return parts.slice(1).join(":").replace(/-/g, " ");
      }
      if (parts[0] === "evidence") return parts[1] + " #" + parts[parts.length - 1];
      if (parts[0] === "artifact") return parts[1];
      // An attached document. Numbered server-side in the order the chips were
      // added, so `doc:2` and the second chip are the same file — resolved back
      // to the filename here because a number is not a thing anyone recognises.
      if (parts[0] === "doc") {
        var doc = state.docs[parseInt(parts[1], 10) - 1];
        return doc ? doc.filename : key;
      }
      // A web source. Labelled by host rather than by number, because "[3]"
      // tells a reader nothing and "coursera.org" tells them whether to believe
      // the sentence it is attached to.
      if (parts[0] === "source") {
        var src = state.sources[parseInt(parts[1], 10) - 1];
        return src ? src.host : key;
      }
      return key;
    },

    inline: function (text) {
      var out = Md.escape(text);
      out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
      // Citations before emphasis: a key can contain characters emphasis would
      // otherwise claim, and a mangled key stops matching a tree node.
      out = out.replace(/\[\[([a-z_]+:[^\]]+?)\]\]/g, function (_, key) {
        var kind = key.split(":")[0];
        return '<button type="button" class="cite cite--' + kind +
               '" data-key="' + Md.escape(key) + '" title="' + Md.escape(key) +
               '">' + Md.escape(Md.citeLabel(key)) + "</button>";
      });
      out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      out = out.replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>");
      return out;
    },

    render: function (text) {
      var lines = String(text || "").split("\n");
      var html = [];
      var list = null;          // 'ul' | 'ol' | null
      var para = [];

      function flushPara() {
        if (!para.length) return;
        html.push("<p>" + Md.inline(para.join(" ")) + "</p>");
        para = [];
      }
      function flushList() {
        if (!list) return;
        html.push("</" + list + ">");
        list = null;
      }

      for (var i = 0; i < lines.length; i++) {
        var line = lines[i];
        var trimmed = line.trim();

        if (!trimmed) { flushPara(); flushList(); continue; }

        // A line that is entirely bold is a section label, not a sentence.
        var heading = trimmed.match(/^\*\*(.+)\*\*$/);
        if (heading) {
          flushPara(); flushList();
          html.push("<h3>" + Md.inline(heading[1]) + "</h3>");
          continue;
        }

        var bullet = trimmed.match(/^[-*]\s+(.*)$/);
        var numbered = trimmed.match(/^(\d+)[.)]\s+(.*)$/);

        if (bullet || numbered) {
          flushPara();
          var want = bullet ? "ul" : "ol";
          if (list !== want) { flushList(); html.push("<" + want + ">"); list = want; }
          html.push("<li>" + Md.inline(bullet ? bullet[1] : numbered[2]) + "</li>");
          continue;
        }

        // A continuation line indented under a list item belongs to it.
        if (list && /^\s{2,}/.test(line)) {
          var last = html.length - 1;
          if (html[last].indexOf("<li>") === 0) {
            html[last] = html[last].replace(/<\/li>$/, "") +
              '<br><span class="msg__cont">' + Md.inline(trimmed) + "</span></li>";
            continue;
          }
        }

        flushList();
        para.push(trimmed);
      }
      flushPara(); flushList();
      return html.join("");
    }
  };

  // ==========================================================================
  // Tree
  // ==========================================================================
  //
  // The drawing lives in `tree.js` — two pages render one of these now, and the
  // behaviour is identical while the chrome around it is not. What stays here
  // is the chrome: the zoom buttons, the size presets, the splitter.

  var Tree = window.DerivationTree(els.canvas, { note: els.treeNote });
  if (!Tree) return;

  els.fit.addEventListener("click", function () { Tree.fit(); });
  els.replay.addEventListener("click", function () { Tree.replay(); });
  els.zoomIn.addEventListener("click", function () { Tree.zoomBy(1.25); });
  els.zoomOut.addEventListener("click", function () { Tree.zoomBy(1 / 1.25); });

  /* Both size toggles refit on the NEXT frame. `getBoundingClientRect` inside
   * `fit` reads the old box when called in the same frame as the class change,
   * so fitting immediately fits to the panel's previous size — which looks
   * exactly like the toggle not working. */
  function resize(btn, on) {
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    btn.classList.toggle("is-on", on);
    window.requestAnimationFrame(function () {
      if (Tree.nodes.length) Tree.fit();
    });
  }

  els.wide.addEventListener("click", function () {
    // The preset and the drag handle write the same property, so one has to
    // yield: taking a preset discards a hand-set width rather than layering a
    // class on top of an inline style that would silently win.
    Split.clear();
    resize(els.wide, root.classList.toggle("inf--wide"));
  });

  /* ------------------------------------------------------------------------
   * Split — the draggable divider.
   *
   * Pointer events rather than mouse events, so a trackpad, a touchscreen and a
   * stylus are one code path; `setPointerCapture` is what makes a fast drag
   * work, because it keeps delivering moves to the handle after the pointer has
   * outrun a 6px target.
   *
   * The width is stored as a FRACTION of the window, not as pixels. A pixel
   * width chosen on a 2560px display and restored on a 1440px laptop is a tree
   * panel wider than the window; a fraction survives the move, and survives
   * rotating a tablet.
   * ---------------------------------------------------------------------- */
  var Split = {
    KEY: "careerit.infer.treeFraction",
    MIN_PX: 360,        // matches the grid's own minmax floor
    MIN_CHAT_PX: 380,   // the conversation stays readable at any split

    apply: function (fraction, opts) {
      opts = opts || {};
      var total = window.innerWidth || 1;
      var px = Math.round(fraction * total);
      // Clamped against BOTH panels. Without the second bound a confident drag
      // to the right edge leaves a conversation two words wide, which the grid
      // will happily render.
      px = Math.max(Split.MIN_PX, Math.min(px, total - Split.MIN_CHAT_PX));
      if (px >= total - Split.MIN_CHAT_PX && total < Split.MIN_PX + Split.MIN_CHAT_PX) {
        return;   // window too narrow to honour both floors; leave the CSS alone
      }
      root.style.setProperty("--tree-w", px + "px");
      els.grip.setAttribute("aria-valuenow", Math.round((px / total) * 100));
      if (!opts.silent) {
        try { window.localStorage.setItem(Split.KEY, String(px / total)); } catch (e) {}
      }
      if (Tree.nodes.length) Tree.fit();
    },

    /* Back to whatever the stylesheet says — including the ⤢ preset, which is a
     * class on the same property. Removing the inline value is what lets CSS
     * take over again; setting it to the default would pin it instead. */
    clear: function () {
      root.style.removeProperty("--tree-w");
      els.grip.removeAttribute("aria-valuenow");
      try { window.localStorage.removeItem(Split.KEY); } catch (e) {}
      window.requestAnimationFrame(function () {
        if (Tree.nodes.length) Tree.fit();
      });
    },

    restore: function () {
      var stored;
      try { stored = window.localStorage.getItem(Split.KEY); } catch (e) { return; }
      var fraction = parseFloat(stored);
      if (!isFinite(fraction) || fraction <= 0 || fraction >= 1) return;
      Split.apply(fraction, { silent: true });
    }
  };

  (function splitter() {
    var dragging = false;

    els.grip.addEventListener("pointerdown", function (e) {
      dragging = true;
      els.grip.setPointerCapture(e.pointerId);
      els.grip.classList.add("is-dragging");
      document.body.classList.add("is-resizing");
      e.preventDefault();
    });

    els.grip.addEventListener("pointermove", function (e) {
      if (!dragging) return;
      // Measured from the grid's own left edge, not from the viewport, so a
      // page that ever gains a left rail again does not silently offset by it.
      var left = root.getBoundingClientRect().left;
      Split.apply((e.clientX - left) / (window.innerWidth || 1));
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
      root.classList.remove("inf--wide");
      els.wide.classList.remove("is-on");
      els.wide.setAttribute("aria-pressed", "false");
      Split.clear();
    });

    // A separator that only responds to a pointer is a separator half the
    // people using it cannot move.
    els.grip.addEventListener("keydown", function (e) {
      var step = e.shiftKey ? 0.06 : 0.02;
      var current = els.tree.getBoundingClientRect().width / (window.innerWidth || 1);
      if (e.key === "ArrowLeft") { Split.apply(current - step); e.preventDefault(); }
      else if (e.key === "ArrowRight") { Split.apply(current + step); e.preventDefault(); }
      else if (e.key === "Home" || e.key === "Enter") { Split.clear(); e.preventDefault(); }
    });

    // A stored fraction is still a fraction after the window changes size, but
    // the pixel floors are not — re-clamp so neither panel collapses.
    window.addEventListener("resize", function () {
      if (!root.style.getPropertyValue("--tree-w")) return;
      Split.apply(els.tree.getBoundingClientRect().width / (window.innerWidth || 1),
                  { silent: true });
    });

    Split.restore();
  })();

  function setFull(on) {
    els.tree.classList.toggle("is-full", on);
    document.body.classList.toggle("has-fulltree", on);
    // Half the window means nothing while the panel is all of it. Disabled
    // rather than silently ignored — a control that does nothing when clicked
    // teaches that the control is broken.
    els.wide.disabled = on;
    resize(els.full, on);
  }
  els.full.addEventListener("click", function () {
    setFull(!els.tree.classList.contains("is-full"));
  });

  // ==========================================================================
  // Chat
  // ==========================================================================

  function el(tag, cls, html) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (html != null) node.innerHTML = html;
    return node;
  }

  function scrollDown() {
    els.stream.scrollTop = els.stream.scrollHeight;
  }

  function hideHero() {
    if (els.hero && els.hero.parentNode) els.hero.remove();
  }

  // ==========================================================================
  // Board — the structured half of a Market or Gap answer
  // ==========================================================================

  var Board = {
    /* Rendered as a table because the reader's actual question is comparative:
     * "which of these is rising AND I don't have". Four facts per row, thirty
     * rows, scanned down two columns — prose cannot be read that way. */
    render: function (board) {
      if (!board || !board.kind) return null;
      state.sources = board.sources || [];

      var wrap = el("div", "board");
      wrap.appendChild(Board.head(board));

      if (board.kind === "market") Board.market(wrap, board);
      else Board.gap(wrap, board);

      return wrap;
    },

    head: function (b) {
      var f = b.field || {};
      var c = b.counts || {};
      var counts = [];
      if (c.held != null) counts.push(Board.count("held", c.held, "you have"));
      if (c.gaps != null) counts.push(Board.count("gap", c.gaps, "missing"));
      if (c.rising != null) counts.push(Board.count("rising", c.rising, "rising"));
      if (c.unprovable) counts.push(Board.count("", c.unprovable, "unprovable"));

      // `basis` matters and is shown. A field read off sixteen credited skills
      // and one taken from an onboarding dropdown deserve different confidence,
      // and the reader is the one who should decide how much.
      var how = f.basis === "graph" ? "read from your graph"
              : f.basis === "profile" ? "from what you told us at signup"
              : "not established";
      return el("div", "board__head",
        '<span class="board__field"><b>' + Md.escape(f.role || "your field") +
        "</b> · " + Md.escape(how) + "</span>" +
        '<span class="board__counts">' + counts.join("") + "</span>");
    },

    count: function (kind, n, label) {
      return '<span class="board__count' + (kind ? " board__count--" + kind : "") +
        '"><b>' + n + "</b> " + Md.escape(label) + "</span>";
    },

    group: function (wrap, label) {
      wrap.appendChild(el("div", "board__group", Md.escape(label)));
    },

    market: function (wrap, b) {
      var signals = b.signals || [];
      var groups = [
        ["treated as requirements", function (s) { return s.weight === "must_have"; }],
        ["listed as a plus", function (s) { return s.weight === "nice_to_have"; }],
        ["discussed, not asked for", function (s) { return s.weight === "context"; }]
      ];
      groups.forEach(function (g) {
        var rows = signals.filter(g[1]);
        if (!rows.length) return;
        Board.group(wrap, g[0]);
        rows.forEach(function (s) { wrap.appendChild(Board.signalRow(s)); });
      });
      wrap.appendChild(Board.sources(b.sources));
    },

    signalRow: function (s) {
      var row = el("div", "row" + (s.weight === "must_have" ? " row--must" : ""));
      row.appendChild(el("div", "row__name", Md.escape(s.skill)));

      var chips = [
        Board.chip(s.trend, s.trend),
        Board.standing(s),
        Board.meter(s.demand)
      ];
      if (s.pay_signal === "high") chips.splice(2, 0, Board.chip("pay", "pays"));
      chips = chips.concat(Board.sourceChips(s.sources));
      row.appendChild(el("div", "row__chips", chips.join("")));

      if (s.why) row.appendChild(el("div", "row__why", Md.escape(s.why)));
      return row;
    },

    /* The join, made visible. This column is the entire difference between this
     * and the listicle the sources were scraped from. */
    standing: function (s) {
      if (s.standing === "held") {
        return Board.chip("held", "you have this" +
          (s.mastery ? " · " + s.mastery.toFixed(2) : ""));
      }
      if (s.standing === "refused") return Board.chip("near", "nearly");
      return Board.chip("absent", "not yours");
    },

    gap: function (wrap, b) {
      var gaps = b.gaps || [];
      var actionable = gaps.filter(function (g) { return !g.unprovable; });
      var blocked = gaps.filter(function (g) { return g.unprovable; });

      if (actionable.length) {
        Board.group(wrap, "worth closing — ranked");
        actionable.forEach(function (g) { wrap.appendChild(Board.gapRow(g)); });
      }
      if (blocked.length) {
        Board.group(wrap, "wanted, but not provable on your own");
        blocked.forEach(function (g) { wrap.appendChild(Board.gapRow(g)); });
      }
      var held = b.held || [];
      if (held.length) {
        Board.group(wrap, "already covered — never listed as a gap");
        held.forEach(function (s) { wrap.appendChild(Board.signalRow(s)); });
      }
      wrap.appendChild(Board.sources(b.sources));
    },

    gapRow: function (g) {
      var row = el("div", "row" + (g.weight === "must_have" ? " row--must" : ""));
      row.appendChild(el("div", "row__name", Md.escape(g.skill)));

      var chips = [Board.chip(g.effort, EFFORT_WORD[g.effort] || g.effort)];
      if (g.trend === "rising") chips.push(Board.chip("rising", "rising"));
      if (g.nearly_there) chips.push(Board.chip("near", "nearly there"));
      chips.push(Board.meter(g.demand));
      chips = chips.concat(Board.sourceChips(g.sources));
      row.appendChild(el("div", "row__chips", chips.join("")));

      if (g.why_now) row.appendChild(el("div", "row__why", Md.escape(g.why_now)));
      if (g.proof) row.appendChild(el("div", "row__proof", Md.escape(g.proof)));
      return row;
    },

    chip: function (kind, label) {
      return '<span class="chip chip--' + Md.escape(kind) + '">' +
        Md.escape(label) + "</span>";
    },

    meter: function (v) {
      var pct = Math.round(Math.max(0, Math.min(v || 0, 1)) * 100);
      return '<span class="meter" title="named by ' + pct +
        '% of the sources read"><i style="--v:' + pct + '%"></i></span>';
    },

    sourceChips: function (ns) {
      return (ns || []).slice(0, 3).map(function (n) {
        var src = state.sources[n - 1];
        return '<button type="button" class="cite cite--source" data-key="source:' +
          n + '" title="' + Md.escape(src ? src.title || src.url : "source " + n) +
          '">' + Md.escape(src ? src.host : String(n)) + "</button>";
      });
    },

    sources: function (list) {
      var wrap = el("div", "srcs");
      wrap.appendChild(el("div", "srcs__label",
        (list || []).length + " sources read just now"));
      var body = el("div", "srcs__list");
      (list || []).forEach(function (s) {
        var a = el("a", "src");
        a.href = s.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.innerHTML =
          '<span class="src__n">[' + s.n + ']</span>' +
          '<span class="src__title">' + Md.escape(s.title || s.url) + "</span>" +
          '<span class="src__host">' + Md.escape(s.host) + "</span>";
        body.appendChild(a);
      });
      wrap.appendChild(body);
      return wrap;
    }
  };

  var EFFORT_WORD = {
    weekend: "a weekend",
    weeks: "weeks",
    months: "months",
    unprovable: "not provable alone"
  };

  // ==========================================================================
  // Modes
  // ==========================================================================

  var Modes = {
    /* The picker is a preference, not a promise. The server routes on its own —
     * `auto` is decided there, and a mode that is not built yet is redirected
     * there — so this only ever reports what was *asked for*. What actually ran
     * arrives on the `routing` event and is shown separately. Letting the button
     * silently change to whatever ran would erase the distinction between "you
     * chose this" and "we chose this for you", which is the one thing about
     * routing a person needs to be able to see. */
    set: function (value, opts) {
      opts = opts || {};
      var spec = MODE_BY_VALUE[value];
      if (!spec) return;

      if (!spec.available && value !== "auto") {
        // Chosen but unbuilt: say what it will do and leave the mode alone. A
        // control that silently does nothing teaches that the control is broken.
        Modes.close();
        Modes.announce(spec);
        return;
      }

      state.mode = value;
      els.pickLabel.textContent = spec.label;
      els.pick.classList.toggle("is-auto", value === "auto");
      els.input.placeholder = spec.placeholder;
      els.headSub.textContent = "/ " + spec.tagline;
      Modes.paintMenu();
      Modes.paintHero();
      Modes.close();

      // Persist onto an existing thread so a reload comes back in the same
      // mode. A thread that has not been started yet carries it at creation.
      if (state.threadId && !opts.silent) {
        fetch(THREADS_URL + "/" + state.threadId + "/mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: value })
        }).catch(function () { /* the picker still works; only the reload forgets */ });
      }
    },

    paintMenu: function () {
      var items = els.pickMenu.querySelectorAll(".modepick__item");
      for (var i = 0; i < items.length; i++) {
        items[i].classList.toggle("is-active", items[i].dataset.mode === state.mode);
      }
    },

    paintHero: function () {
      if (!els.hero || !els.hero.parentNode) return;
      var spec = MODE_BY_VALUE[state.mode] || MODE_BY_VALUE.auto;

      // Auto keeps the copy the server rendered. A mode's blurb is written to
      // fit a menu row — one sentence saying which corpus it reads — and using
      // it here would trade the page's opening paragraph for a tooltip.
      if (state.mode === "auto") {
        els.heroTitle.textContent = HERO.title;
        els.heroSub.textContent = HERO.sub;
      } else {
        els.heroTitle.textContent = spec.label;
        els.heroSub.textContent = spec.blurb;
      }

      var chips = STARTERS[state.mode] || STARTERS.auto || [];
      els.heroChips.innerHTML = chips.map(function (s) {
        return '<button class="inf__hero-chip" type="button" data-q="' +
          Md.escape(s.q) + '">' + Md.escape(s.label) + "</button>";
      }).join("");
    },

    /* A mode that is coming, explained where it was clicked. Rendered into the
     * conversation rather than as an alert: it is an answer to "what is this",
     * it belongs in the transcript with everything else, and it costs nothing
     * to scroll past. */
    announce: function (spec) {
      hideHero();
      var wrap = el("div", "msg msg--assistant");
      wrap.appendChild(el("div", "msg__answer", Md.render(
        "**" + spec.label + "** — " + spec.tagline + "\n\n" + spec.blurb +
        "\n\nThat mode is not wired up yet. Everything you ask meanwhile is " +
        "answered from your own graph."
      )));
      wrap.appendChild(el("div", "msg__foot",
        '<span class="msg__tag msg__tag--warn">not built yet</span>'));
      els.stream.appendChild(wrap);
      scrollDown();
    },

    open: function () {
      els.pickMenu.hidden = false;
      els.pick.classList.add("is-open");
      els.pickBtn.setAttribute("aria-expanded", "true");
    },

    close: function () {
      els.pickMenu.hidden = true;
      els.pick.classList.remove("is-open");
      els.pickBtn.setAttribute("aria-expanded", "false");
    },

    /* What actually ran, once the server has said. Only surfaced when it differs
     * from what was asked — under `auto` every answer is a routing decision, and
     * narrating all of them turns a useful signal into furniture. */
    report: function (box, routing) {
      if (!routing) return;
      if (routing.requested !== "auto" && !routing.redirected) return;
      var label = routing.redirected
        ? routing.detected_label + " → " + routing.label
        : routing.label;
      var line = el("div", "msg__stage",
        "<b>routed to " + Md.escape(label) + "</b>" +
        Md.escape(routing.basis === "explicit" ? "" : " — " + routing.basis));
      box.body.insertBefore(line, box.body.firstChild);
    }
  };

  els.pickBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    if (els.pickMenu.hidden) Modes.open(); else Modes.close();
  });
  els.pickMenu.addEventListener("click", function (e) {
    var item = e.target.closest ? e.target.closest(".modepick__item") : null;
    if (item) Modes.set(item.dataset.mode);
  });
  document.addEventListener("click", function (e) {
    if (!els.pick.contains(e.target)) Modes.close();
  });
  /* Escape unwinds one thing at a time, outermost first: the menu, then the
   * pinned node, then full screen. Collapsing all three at once would make a
   * single keypress undo work the reader did not ask to undo. */
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    if (!els.pickMenu.hidden) { Modes.close(); return; }
    if (!els.threadsMenu.hidden) { Threads.close(); return; }
    if (Tree.pinned) { Tree.pin(null); return; }
    if (els.tree.classList.contains("is-full")) setFull(false);
  });

  // ==========================================================================
  // Documents
  // ==========================================================================

  var Docs = {
    /* Uploaded the moment they are chosen, before the question is sent. A 4 MB
     * PDF takes a second or two to read; doing it on send would add that to a
     * wait the person is already watching, and doing it here spends it while
     * they are still typing. The row it creates carries no thread until the
     * turn that uses it is written. */
    add: function (fileList) {
      var files = Array.prototype.slice.call(fileList || []);
      if (!files.length) return;

      var room = 4 - state.docs.length;
      if (room <= 0) {
        Docs.problem("Four documents is the limit for one turn. Anything more is a corpus — send it through Sources, where it gets read properly and tiered.");
        return;
      }
      if (files.length > room) {
        Docs.problem("Only the first " + room + " were taken — four is the limit for one turn.");
        files = files.slice(0, room);
      }

      // Placeholders first, so the chips appear on the same frame as the drop.
      var pending = files.map(function (f) {
        var row = { id: null, filename: f.name, kind_label: "reading…", state: "pending" };
        state.docs.push(row);
        return row;
      });
      Docs.paint();

      var form = new FormData();
      files.forEach(function (f) { form.append("files", f); });

      state.uploading++;
      Docs.syncSend();
      fetch(ATTACH_URL, { method: "POST", body: form })
        .then(function (r) {
          return r.json().catch(function () { return {}; }).then(function (body) {
            if (!r.ok) throw new Error(body.error || ("The server said " + r.status + "."));
            return body;
          });
        })
        .then(function (body) {
          // Replace the placeholders with what came back. The server may have
          // read fewer than were sent — a scanned PDF has no text in it — so
          // the leftovers are dropped rather than left spinning forever.
          var got = body.attachments || [];
          pending.forEach(function (row, i) {
            var at = state.docs.indexOf(row);
            if (at < 0) return;
            if (got[i]) state.docs[at] = got[i];
            else state.docs.splice(at, 1);
          });
          Docs.paint();
          (body.problems || []).forEach(Docs.problem);
        })
        .catch(function (err) {
          pending.forEach(function (row) {
            var at = state.docs.indexOf(row);
            if (at >= 0) state.docs.splice(at, 1);
          });
          Docs.paint();
          Docs.problem(err.message || String(err));
        })
        .then(function () {
          state.uploading--;
          Docs.syncSend();
        });
    },

    drop: function (index) {
      state.docs.splice(index, 1);
      Docs.paint();
    },

    clear: function () {
      state.docs = [];
      Docs.paint();
    },

    ids: function () {
      return state.docs.filter(function (d) { return d.id; })
                       .map(function (d) { return d.id; });
    },

    paint: function () {
      els.docs.hidden = !state.docs.length;
      els.docs.innerHTML = state.docs.map(function (d, i) {
        var cls = "doc" + (d.state === "pending" ? " doc--pending" : "");
        var title = d.state === "pending" ? "reading…"
          : d.filename + " · " + (d.chars || 0).toLocaleString() +
            " characters · read for this conversation, never added to your graph";
        return '<span class="' + cls + '" title="' + Md.escape(title) + '">' +
          '<span class="doc__name">' + Md.escape(d.filename) + "</span>" +
          '<span class="doc__kind">' + Md.escape(d.kind_label || "") + "</span>" +
          '<button class="doc__drop" type="button" data-drop="' + i +
          '" title="Remove" aria-label="Remove ' + Md.escape(d.filename) + '">✕</button>' +
          "</span>";
      }).join("");
    },

    /* Nothing may be sent while a document is still being read — the ids would
     * not exist yet and the turn would silently go without the file the person
     * attached it for. */
    syncSend: function () {
      els.send.disabled = state.busy || state.uploading > 0;
      els.attach.disabled = state.docs.length >= 4;
    },

    problem: function (message) {
      hideHero();
      var wrap = el("div", "msg msg--assistant");
      wrap.appendChild(el("div", "msg__error", Md.escape(message)));
      els.stream.appendChild(wrap);
      scrollDown();
    }
  };

  els.attach.addEventListener("click", function () { els.file.click(); });
  els.file.addEventListener("change", function () {
    Docs.add(els.file.files);
    els.file.value = "";          // so the same file can be picked twice
  });
  els.docs.addEventListener("click", function (e) {
    var btn = e.target.closest ? e.target.closest(".doc__drop") : null;
    if (btn) Docs.drop(parseInt(btn.dataset.drop, 10));
  });

  // Drag and drop over the whole conversation column, and paste. Both because a
  // file already in hand does not get aimed at a 26px paperclip.
  (function dropTarget() {
    var depth = 0;              // dragenter/dragleave fire per child element
    ["dragenter", "dragover"].forEach(function (name) {
      els.main.addEventListener(name, function (e) {
        if (!e.dataTransfer || Array.prototype.indexOf.call(e.dataTransfer.types || [], "Files") < 0) return;
        e.preventDefault();
        if (name === "dragenter") depth++;
        els.main.classList.add("is-dropping");
      });
    });
    els.main.addEventListener("dragleave", function () {
      depth = Math.max(0, depth - 1);
      if (!depth) els.main.classList.remove("is-dropping");
    });
    els.main.addEventListener("drop", function (e) {
      if (!e.dataTransfer || !e.dataTransfer.files.length) return;
      e.preventDefault();
      depth = 0;
      els.main.classList.remove("is-dropping");
      Docs.add(e.dataTransfer.files);
    });
    els.input.addEventListener("paste", function (e) {
      var files = e.clipboardData && e.clipboardData.files;
      if (files && files.length) { e.preventDefault(); Docs.add(files); }
    });
  })();

  function addUser(text, docs) {
    hideHero();
    var node = el("div", "msg msg--user");
    var body = el("div", "msg__user-text");
    body.textContent = text;
    node.appendChild(body);
    if (docs && docs.length) {
      node.appendChild(el("div", "inf__docs msg__docs", docs.map(function (d) {
        return '<span class="doc"><span class="doc__name">' +
          Md.escape(d.filename) + '</span><span class="doc__kind">' +
          Md.escape(d.kind_label || "") + "</span></span>";
      }).join("")));
    }
    els.stream.appendChild(node);
    scrollDown();
    return body;
  }

  // How long before the wait stops being ordinary and is worth acknowledging.
  // Kimi is a reasoning model and a cold rerank plus a synthesis pass genuinely
  // does run this long; saying so is more reassuring than a counter that keeps
  // climbing in silence.
  var SLOW_AFTER_MS = 45000;
  var VERY_SLOW_AFTER_MS = 110000;

  function addAssistant() {
    var wrap = el("div", "msg msg--assistant");
    var work = el("div", "msg__work is-open");
    work.innerHTML =
      '<div class="msg__work-head"><span class="tri">▸</span>' +
      '<span class="msg__work-label">working</span></div>' +
      '<div class="msg__work-body"></div>';
    work.querySelector(".msg__work-head").addEventListener("click", function () {
      work.classList.toggle("is-open");
    });

    /* The spinner, where the answer is going to appear.
     *
     * It sits in the message rather than only in the status bar because that is
     * where the eye already is, and because the gap it fills is real: between
     * pressing send and the first token there is nothing on this line for tens
     * of seconds, and an empty space reads as a page that has stopped.
     *
     * It carries the live stage word and an elapsed counter rather than being
     * decorative. The word is a stage that really ran, and the counter is the
     * difference between "slow" and "hung" — which is the actual question
     * somebody is asking when they look at it. */
    var pending = el("div", "msg__pending");
    pending.innerHTML =
      '<span class="inf__star" aria-hidden="true"></span>' +
      '<span class="msg__pending-word">thinking</span>' +
      '<span class="msg__pending-time" aria-hidden="true"></span>';
    pending.setAttribute("role", "status");
    pending.setAttribute("aria-live", "polite");

    var answer = el("div", "msg__answer");
    var foot = el("div", "msg__foot");
    foot.hidden = true;
    wrap.appendChild(work);
    wrap.appendChild(pending);
    wrap.appendChild(answer);
    wrap.appendChild(foot);
    els.stream.appendChild(wrap);
    scrollDown();

    var box = {
      wrap: wrap,
      work: work,
      body: work.querySelector(".msg__work-body"),
      label: work.querySelector(".msg__work-label"),
      pending: pending,
      pendingWord: pending.querySelector(".msg__pending-word"),
      pendingTime: pending.querySelector(".msg__pending-time"),
      answer: answer,
      foot: foot,
      started: Date.now(),
      timer: null,
      stop: function () {
        if (box.timer) { window.clearInterval(box.timer); box.timer = null; }
        if (box.pending.parentNode) box.pending.remove();
      }
    };

    box.timer = window.setInterval(function () {
      var ms = Date.now() - box.started;
      box.pendingTime.textContent = Math.round(ms / 1000) + "s";
      box.pending.classList.toggle("is-slow", ms > SLOW_AFTER_MS);
      if (ms > VERY_SLOW_AFTER_MS) box.pending.dataset.note = "still going — long ones do finish";
      else if (ms > SLOW_AFTER_MS) box.pending.dataset.note = "this one is thinking hard";
      else delete box.pending.dataset.note;
    }, 1000);

    return box;
  }

  function stageLine(box, name, detail) {
    var word = STAGE_WORDS[name] || name;
    var extra = "";
    if (name === "rewritten" && detail.queries) {
      extra = " — " + detail.queries.slice(0, 3).map(function (q) {
        return "“" + q + "”";
      }).join(", ");
    } else if (name === "searched") {
      var ch = detail.channels || {};
      extra = " — " + (detail.unique || 0) + " rows from " +
        ["vector", "fts", "trgm"].filter(function (c) { return ch[c]; }).join(" + ") +
        (detail.embedded === false ? " (no vector channel)" : "");
    } else if (name === "reranked") {
      extra = detail.skipped
        ? " — " + detail.skipped
        : (detail.scored ? " — " + detail.scored + " candidates rescored" : "");
    } else if (name === "checking" && detail.critic === false) {
      extra = " — fast checks only, " + detail.spent_s + "s already spent";
    } else if (name === "grounded") {
      extra = " — " + (detail.credited || 0) + " credited, " +
        (detail.refused || 0) + " refused";
    } else if (name === "field_known") {
      extra = " — " + (detail.role || "unknown") +
        (detail.basis === "graph" ? ", from your credited skills" : "");
    } else if (name === "searching" && detail.queries) {
      extra = " via " + (detail.provider || "the web") + " — " +
        detail.queries.slice(0, 2).map(function (q) { return "“" + q + "”"; }).join(", ");
    } else if (name === "searched_web") {
      extra = " — " + (detail.results || 0) + " in " + (detail.ms || 0) + "ms";
    } else if (name === "read_web") {
      extra = " — " + (detail.usable || 0) + " had readable text";
    } else if (name === "joined") {
      extra = " — you have " + (detail.held || 0) + ", missing " + (detail.gaps || 0) +
        ", " + (detail.rising || 0) + " rising";
    } else if (name === "subtracting") {
      extra = " — " + (detail.wanted || 0) + " wanted, " + (detail.held || 0) +
        " already yours";
    } else if (name === "ranked") {
      extra = " — " + (detail.actionable || 0) + " actionable, " +
        (detail.unprovable || 0) + " not provable alone";
    } else if (name === "repairing" && detail.issues) {
      extra = " — " + detail.issues.join(", ");
    }

    // The previous live line stops being live.
    var prev = box.body.querySelector(".msg__stage--live");
    if (prev) prev.classList.remove("msg__stage--live");

    var line = el("div", "msg__stage msg__stage--live",
      "<b>" + Md.escape(word) + "</b>" + Md.escape(extra));
    box.body.appendChild(line);

    // The spinner says what is happening right now; the collapsed log below it
    // is the history. Same word, two jobs.
    if (box.pendingWord) box.pendingWord.textContent = word;
    scrollDown();
  }

  function finish(box, data) {
    box.stop();
    box.work.classList.remove("is-open");
    box.label.textContent = "how this was worked out";

    // Board built BEFORE the prose is rendered, and inserted after. It is what
    // populates `state.sources`, and without it every `[[source:3]]` in the
    // prose renders as its own key instead of as a hostname.
    var board = Board.render(data.board);
    box.answer.innerHTML = Md.render(data.text);
    if (board) box.answer.insertBefore(board, box.answer.firstChild);

    var tags = [];
    // The mode is only worth a tag when it is not the default. Once every
    // answer carries one it stops being information and becomes chrome.
    if (data.mode_label && data.mode !== "skill") tags.push(data.mode_label);
    if (data.intent_label) tags.push(data.intent_label);
    var q = data.quality || {};
    var trace = (data.trace || {});
    if (data.verdict === "refused") tags.push("a credit was refused");
    if (data.verdict === "insufficient") tags.push("not enough in your profile");
    if (!data.model_used) tags.push("composed from the graph");
    // A reduction in scrutiny is stated, not hidden. The gates that block an
    // answer all still ran — this says the second opinion on top of them did
    // not, because the provider was slow enough to burn the budget.
    if (q.critic_skipped) tags.push("fast checks only — the model was slow");
    if (q.issues && q.issues.length) {
      tags.push(q.issues.length + " issue" + (q.issues.length === 1 ? "" : "s") + " caught before this was shown");
    }
    box.foot.innerHTML = tags.map(function (t) {
      return '<span class="msg__tag">' + Md.escape(t) + "</span>";
    }).join("");
    box.foot.hidden = !tags.length;

    els.intent.hidden = !data.intent_label;
    els.intent.textContent = data.intent_label || "";
    els.verdict.hidden = data.verdict === "answered";
    els.verdict.textContent = data.verdict || "";
    els.verdict.className = "inf__chip inf__chip--" + (data.verdict || "answered");

    Tree.render(data.tree, { animate: true });
    scrollDown();
  }

  function fail(box, message) {
    box.stop();
    box.work.classList.remove("is-open");
    box.answer.innerHTML = "";
    box.answer.appendChild(el("div", "msg__error", Md.escape(message)));
    scrollDown();
  }

  // Clicking a citation. Two namespaces, two behaviours: a graph key centres
  // the node it names in the derivation; a web source opens the page. They look
  // different for exactly this reason.
  els.stream.addEventListener("click", function (e) {
    var chip = e.target.closest ? e.target.closest(".cite") : null;
    if (!chip) return;
    var key = chip.dataset.key || "";

    if (key.indexOf("source:") === 0) {
      var src = state.sources[parseInt(key.slice(7), 10) - 1];
      if (src && src.url) window.open(src.url, "_blank", "noopener,noreferrer");
      return;
    }

    var lit = document.querySelectorAll(".cite.is-lit");
    for (var i = 0; i < lit.length; i++) lit[i].classList.remove("is-lit");
    chip.classList.add("is-lit");
    Tree.focusKey(key);
  });

  // --- the stream ------------------------------------------------------------

  function ask(question) {
    // A bare document is a complete request — "here, look at this". The server
    // writes the question that implies and sends it back on `open`.
    if (state.busy || state.uploading > 0) return;
    if (!question && !state.docs.length) return;

    state.busy = true;
    Docs.syncSend();
    els.input.value = "";
    autosize();

    var sent = state.docs.slice();
    var ids = Docs.ids();
    Docs.clear();

    var userText = addUser(question || "…", sent);
    var box = addAssistant();

    fetch(ASK_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: question,
        thread_id: state.threadId,
        mode: state.mode,
        attachment_ids: ids
      })
    }).then(function (res) {
      if (!res.ok) {
        return res.json().catch(function () { return {}; }).then(function (body) {
          throw new Error(body.error || ("The server said " + res.status + "."));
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
        if (!name || !data) return;         // heartbeat comments land here
        var payload;
        try { payload = JSON.parse(data); } catch (err) { return; }

        if (name === "open") {
          state.threadId = payload.thread_id;
          // A turn sent with no words carries the question the documents imply,
          // written server-side. Reconciled here so the bubble on screen and the
          // one a reload will draw are the same sentence.
          if (payload.question && payload.question !== question) {
            userText.textContent = payload.question;
          }
        } else if (name === "routing") {
          Modes.report(box, payload);
        } else if (name === "stage") {
          stageLine(box, payload.name, payload.detail || {});
        } else if (name === "answer") {
          finish(box, payload);
        } else if (name === "error") {
          fail(box, payload.error || "Something went wrong.");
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
      fail(box, err.message || String(err));
    }).then(function () {
      // A stream can end without an `answer` or an `error` — a dropped
      // connection mid-response does exactly that — and the spinner would then
      // count upward forever over an empty message. Stopping it here is the
      // backstop; saying so is the difference between a bug and a known
      // outcome. `stop` is idempotent, so the ordinary path costs nothing.
      if (box.pending.parentNode) {
        box.stop();
        if (!box.answer.childNodes.length) {
          fail(box, "The connection dropped before the answer arrived. Ask again — "
                  + "nothing was lost.");
        }
      }
      state.busy = false;
      Docs.syncSend();
      refreshThreads();
      els.input.focus();
    });
  }

  // --- threads ---------------------------------------------------------------

  function refreshThreads() {
    fetch(THREADS_URL, { headers: { Accept: "application/json" } })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) {
        if (!data) return;
        els.threadsCount.textContent = data.threads.length;
        if (!data.threads.length) {
          els.threads.innerHTML = '<div class="inf__threads-empty">nothing asked yet</div>';
          return;
        }
        els.threads.innerHTML = data.threads.map(function (t) {
          // The badge is what the last answer RAN as, not the thread's setting.
          // Under `auto` the setting is always 'auto' and says nothing; which
          // machine last spoke is the thing worth knowing at a glance. Skill
          // inference goes unbadged — marking the default marks everything.
          var badge = "";
          if (t.last_mode && t.last_mode !== "skill" && MODE_BY_VALUE[t.last_mode]) {
            badge = '<span class="inf__thread-mode">' +
              Md.escape(MODE_BY_VALUE[t.last_mode].label.split(" ")[0]) + "</span>";
          }
          return '<button class="inf__thread' +
            (t.id === state.threadId ? " is-active" : "") +
            '" type="button" data-thread="' + t.id + '">' +
            '<span class="inf__thread-title">' + Md.escape(t.title) + "</span>" +
            badge +
            '<span class="inf__thread-meta">' + t.messages + "</span></button>";
        }).join("");
      })
      .catch(function () { /* the rail is a convenience; a stale one is fine */ });
  }

  function openThread(id) {
    fetch(THREADS_URL + "/" + id, { headers: { Accept: "application/json" } })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) {
        if (!data) return;
        state.threadId = id;
        els.stream.innerHTML = "";
        Tree.blank();
        Docs.clear();

        // The thread's own mode, restored without writing it straight back.
        Modes.set((data.thread && data.thread.mode) || "auto", { silent: true });

        // Documents, grouped under the turn they were sent with. A thread-level
        // list would put a job description at the top of a conversation it was
        // pasted into halfway down.
        var byMessage = {};
        (data.attachments || []).forEach(function (a) {
          if (!a.message_id) return;
          (byMessage[a.message_id] = byMessage[a.message_id] || []).push(a);
        });

        var lastTree = null;
        data.messages.forEach(function (m) {
          if (m.role === "user") {
            var u = el("div", "msg msg--user");
            var body = el("div", "msg__user-text");
            body.textContent = m.body;
            u.appendChild(body);
            var docs = byMessage[m.id];
            if (docs) {
              u.appendChild(el("div", "inf__docs msg__docs", docs.map(function (d) {
                return '<span class="doc"><span class="doc__name">' +
                  Md.escape(d.filename) + '</span><span class="doc__kind">' +
                  Md.escape(d.kind_label || "") + "</span></span>";
              }).join("")));
            }
            els.stream.appendChild(u);
          } else {
            var wrap = el("div", "msg msg--assistant");
            // Rebuilt from the trace, which is why the board is persisted onto
            // the message as well as sent live. A reopened market thread shows
            // the same table and the same sources it showed in April.
            var past = Board.render((m.trace || {}).board);
            var answer = el("div", "msg__answer", Md.render(m.body));
            if (past) answer.insertBefore(past, answer.firstChild);
            wrap.appendChild(answer);
            var tags = [];
            if (m.mode && m.mode !== "skill" && MODE_BY_VALUE[m.mode]) {
              tags.push('<span class="msg__tag">' +
                Md.escape(MODE_BY_VALUE[m.mode].label) + "</span>");
            }
            if (m.verdict && m.verdict !== "answered") {
              tags.push('<span class="msg__tag msg__tag--warn">' +
                Md.escape(m.verdict) + "</span>");
            }
            if (tags.length) wrap.appendChild(el("div", "msg__foot", tags.join("")));
            els.stream.appendChild(wrap);
            if (m.tree) lastTree = m.tree;
          }
        });
        // Replayed without animation: the work happened when it was asked, and
        // re-animating history implies it is happening now.
        if (lastTree) Tree.render(lastTree, { animate: false });
        refreshThreads();
        scrollDown();
      });
  }

  // --- the threads menu ------------------------------------------------------

  var Threads = {
    open: function () {
      els.threadsMenu.hidden = false;
      els.threadsWrap.classList.add("is-open");
      els.threadsBtn.setAttribute("aria-expanded", "true");
      refreshThreads();
    },
    close: function () {
      els.threadsMenu.hidden = true;
      els.threadsWrap.classList.remove("is-open");
      els.threadsBtn.setAttribute("aria-expanded", "false");
    },
    get isOpen() { return !els.threadsMenu.hidden; }
  };

  els.threadsBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    if (Threads.isOpen) Threads.close(); else Threads.open();
  });
  document.addEventListener("click", function (e) {
    if (!els.threadsWrap.contains(e.target)) Threads.close();
  });

  els.threads.addEventListener("click", function (e) {
    var btn = e.target.closest ? e.target.closest(".inf__thread") : null;
    if (!btn) return;
    openThread(btn.dataset.thread);
    Threads.close();
  });

  els.newThread.addEventListener("click", function () {
    state.threadId = null;
    els.stream.innerHTML = "";
    els.stream.appendChild(els.hero);
    Tree.blank();
    Docs.clear();
    els.intent.hidden = true;
    els.verdict.hidden = true;
    // The mode is deliberately kept. Somebody working in one mode who starts a
    // new thread is still working in it; resetting to auto would silently
    // undo a choice they made and did not revisit.
    Modes.paintHero();
    Threads.close();
    refreshThreads();
    els.input.focus();
  });

  // --- composer --------------------------------------------------------------

  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, window.innerHeight * 0.4) + "px";
  }

  els.input.addEventListener("input", autosize);
  els.input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      ask(els.input.value.trim());
    }
  });
  els.send.addEventListener("click", function () { ask(els.input.value.trim()); });

  root.addEventListener("click", function (e) {
    var chip = e.target.closest ? e.target.closest(".inf__hero-chip") : null;
    if (!chip) return;
    els.input.value = chip.dataset.q;
    autosize();
    ask(chip.dataset.q);
  });

  // --- start -----------------------------------------------------------------

  Modes.set("auto", { silent: true });
  Docs.syncSend();
  els.input.focus();
})();
