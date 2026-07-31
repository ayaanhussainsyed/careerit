/* The derivation tree — the drawing, and everything you can do to it.
 *
 * A factory over one canvas element rather than a singleton, because two pages
 * now draw one of these: the Inference tab renders how an answer was derived,
 * and the comparison page renders how two professions relate. They want
 * identical behaviour and different chrome, so the behaviour lives here and the
 * chrome — a fullscreen toggle, a splitter, a mode picker — stays with whichever
 * page has one.
 *
 * The layout is the textbook binary-tree rule, rotated: in-order position
 * becomes the row, depth becomes the column. Rotating it is what makes wide
 * text boxes work — a tree drawn the usual way needs a column per leaf and a
 * profile has a lot of leaves.
 *
 *   var tree = DerivationTree(canvasEl, { note: noteEl });
 *   tree.render(payload);            // { tree: {...}, nodes: n, truncated: n }
 *   tree.fit(); tree.zoomBy(1.25); tree.blank(); tree.focusKey("skill:python");
 *
 * The payload is what `packages.inference.tree.binarise` produces. Nothing here
 * knows what a skill is.
 */
(function (global) {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";

  /* Geometry, scaled up ~15% from the original. The old numbers were sized for
   * a narrow column and read as a thumbnail of a diagram rather than as one —
   * fine at a glance, useless the moment somebody wants to follow a chain.
   * Everything moves together: the label budget is derived from NODE_W at the
   * font size, so changing one and not the others silently clips words. */
  var NODE_W = 176;
  var NODE_H = 24;
  var COL_W = 206;
  var ROW_H = 32;
  var PAD = 26;
  var LABEL_CHARS = 23;      // what fits in NODE_W at 10.5px monospace
  var STEP_MS = 42;          // stagger between nodes as the tree grows

  /* The floor on zoom-to-fit. Below this a 10.5px label is a grey smudge, and a
   * 40-node derivation genuinely does not fit a narrow panel at a readable
   * size — so it is shown readably and panned, rather than fitted as an
   * illegible thumbnail. And the ceiling, because "fit" refusing to magnify
   * left small trees postage-stamp-sized in an empty panel. */
  var MIN_SCALE = 0.62;
  var MAX_SCALE = 1.75;

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function DerivationTree(canvas, opts) {
    if (!canvas) return null;
    opts = opts || {};

    var els = {
      canvas: canvas,
      viewport: canvas.querySelector('[data-tree="viewport"]'),
      edges: canvas.querySelector('[data-tree="edges"]'),
      nodes: canvas.querySelector('[data-tree="nodes"]'),
      empty: canvas.querySelector('[data-tree="empty"]'),
      note: opts.note || null
    };
    if (!els.viewport || !els.edges || !els.nodes) return null;

    var T = {
      nodes: [],
      view: { x: 0, y: 0, k: 1 },
      last: null,
      tip: null,
      detail: null,
      /* The node whose chain stays lit after the pointer leaves. Without it the
       * derivation is a thing you can look at and not a thing you can read: the
       * ancestor chain IS the derivation for that node, and it was only visible
       * while the mouse sat on the label. */
      pinned: null
    };

    // ------------------------------------------------------------------ layout

    /* In-order for the row, depth for the column. Guaranteed non-overlapping for
     * a binary tree, and stable: the same answer redraws identically. */
    function layout(rootNode) {
      var nodes = [], links = [], row = 0;

      (function walk(n, depth, parent) {
        if (!n) return;
        walk(n.left, depth + 1, n);
        n._row = row++;
        n._depth = depth;
        n._parent = parent || null;
        n.x = PAD + depth * COL_W;
        n.y = PAD + n._row * ROW_H;
        nodes.push(n);
        if (parent) links.push({ from: parent, to: n, kind: n.edge });
        walk(n.right, depth + 1, n);
      })(rootNode, 0, null);

      // Reveal order is breadth-first: the tree grows out of its root rather
      // than materialising from the top of the panel downward.
      var order = 0, queue = [rootNode];
      while (queue.length) {
        var n = queue.shift();
        n._order = order++;
        if (n.left) queue.push(n.left);
        if (n.right) queue.push(n.right);
      }
      return { nodes: nodes, links: links };
    }

    function clip(text) {
      text = String(text || "");
      return text.length <= LABEL_CHARS ? text : text.slice(0, LABEL_CHARS - 1) + "…";
    }

    function edgePath(p, c) {
      var x1 = p.x + NODE_W, y1 = p.y + NODE_H / 2;
      var x2 = c.x, y2 = c.y + NODE_H / 2;
      var mid = x1 + (x2 - x1) * 0.55;
      return "M" + x1 + "," + y1 + " C" + mid + "," + y1 + " " + mid + "," + y2 +
             " " + x2 + "," + y2;
    }

    function badge(n) {
      if (n.kind === "evidence" && n.tier) return n.tier.toUpperCase();
      if (n.kind === "skill" && n.hops) return "+" + n.hops;
      if (n.kind === "cluster" && n.score) return Math.round(n.score * 100) + "%";
      return "";
    }

    // ------------------------------------------------------------------ render

    T.render = function (payload, options) {
      options = options || {};
      if (!payload || !payload.tree) { T.blank(); return; }

      T.last = payload;
      if (els.empty) els.empty.hidden = true;
      els.edges.textContent = "";
      els.nodes.textContent = "";
      // The pinned node belonged to the tree being replaced; keeping the
      // reference would leave a card describing a node no longer drawn.
      T.pin(null);

      var laid = layout(payload.tree);
      T.nodes = laid.nodes;
      var animate = options.animate !== false;

      laid.links.forEach(function (link) {
        var path = document.createElementNS(SVG_NS, "path");
        path.setAttribute("d", edgePath(link.from, link.to));
        path.setAttribute("class",
          "tedge tedge--" + (link.kind === "sibling" ? "sibling" : "child") +
          (link.to.refused ? " tedge--refused" : ""));
        els.edges.appendChild(path);
        // getTotalLength only works once the node is in the document, which is
        // why the custom property is set after the append rather than before.
        var len = link.kind === "sibling" ? 0 : path.getTotalLength();
        path.style.setProperty("--len", len);
        path.style.setProperty("--delay", animate ? (link.to._order * STEP_MS) + "ms" : "0ms");
        link.to._edge = path;
      });

      laid.nodes.forEach(function (n) {
        /* Two nested groups, and the nesting is load-bearing.
         *
         * The outer carries the position as a `transform` ATTRIBUTE; the inner
         * carries the class, and therefore the `tnode-in` keyframes, which
         * animate the CSS `transform` PROPERTY. Under SVG 2 the CSS property
         * overrides the presentation attribute, so an animation ending on
         * `translateY(0) scale(1)` — with fill-mode forwards, so it persists —
         * replaced `translate(x, y)` outright and stacked every node at the
         * origin while the edges stayed put and drew to nothing. */
        var pos = document.createElementNS(SVG_NS, "g");
        pos.setAttribute("transform", "translate(" + n.x + "," + n.y + ")");

        var g = document.createElementNS(SVG_NS, "g");
        var cls = ["tnode", "tnode--" + n.kind];
        if (n.inferred && !n.refused) cls.push("tnode--inferred");
        if (n.refused) cls.push("tnode--refused");
        g.setAttribute("class", cls.join(" "));
        g.style.setProperty("--delay", animate ? (n._order * STEP_MS) + "ms" : "0ms");
        g.dataset.id = n.id;
        if (n.key) g.dataset.key = n.key;
        pos.appendChild(g);

        var rect = document.createElementNS(SVG_NS, "rect");
        rect.setAttribute("class", "tnode__box");
        rect.setAttribute("width", NODE_W);
        rect.setAttribute("height", NODE_H);
        g.appendChild(rect);

        var label = document.createElementNS(SVG_NS, "text");
        label.setAttribute("class", "tnode__label");
        label.setAttribute("x", 6);
        label.setAttribute("y", NODE_H / 2);
        label.textContent = clip(n.label);
        g.appendChild(label);

        var mark = badge(n);
        if (mark) {
          var meta = document.createElementNS(SVG_NS, "text");
          meta.setAttribute("class", "tnode__meta");
          meta.setAttribute("x", NODE_W - 5);
          meta.setAttribute("y", NODE_H / 2);
          meta.setAttribute("text-anchor", "end");
          meta.textContent = mark;
          g.appendChild(meta);
        }

        // Native tooltip as well as the styled one: it survives a script error
        // and it is what a screen reader reads.
        var title = document.createElementNS(SVG_NS, "title");
        title.textContent = n.label + (n.detail ? " — " + n.detail : "");
        g.appendChild(title);

        // `_el` is the animated inner group: it carries `.tnode`, so it is what
        // highlighting toggles classes on and what `closest` finds.
        g._node = n;
        n._el = g;
        els.nodes.appendChild(pos);
      });

      if (els.note) {
        els.note.textContent = payload.truncated
          ? payload.nodes + " nodes drawn · " + payload.truncated +
            " left out to keep it readable"
          : payload.nodes + " node" + (payload.nodes === 1 ? "" : "s");
      }

      T.fit();
      if (animate) pulse(laid.nodes);
    };

    /* The in-order walk, run once the drawing has settled — the tree showing its
     * own geometry rather than a decorative sweep. */
    function pulse(nodes) {
      if (global.matchMedia && global.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      var start = nodes.length * STEP_MS + 260;
      nodes.forEach(function (n, i) {
        global.setTimeout(function () {
          if (!n._el || !n._el.isConnected) return;
          var dot = document.createElementNS(SVG_NS, "circle");
          dot.setAttribute("class", "tpulse is-on");
          dot.setAttribute("cx", n.x + NODE_W / 2);
          dot.setAttribute("cy", n.y + NODE_H / 2);
          dot.setAttribute("r", 2.6);
          els.nodes.appendChild(dot);
          global.setTimeout(function () { dot.remove(); }, 520);
        }, start + i * 26);
      });
    }

    T.blank = function () {
      T.pin(null);
      els.edges.textContent = "";
      els.nodes.textContent = "";
      if (els.empty) els.empty.hidden = false;
      if (els.note) els.note.textContent = "";
      T.nodes = [];
    };

    T.replay = function () { if (T.last) T.render(T.last, { animate: true }); };

    // -------------------------------------------------------------- view

    function bbox() {
      if (!T.nodes.length) return null;
      var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      T.nodes.forEach(function (n) {
        minX = Math.min(minX, n.x); minY = Math.min(minY, n.y);
        maxX = Math.max(maxX, n.x + NODE_W); maxY = Math.max(maxY, n.y + NODE_H);
      });
      return { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
    }

    T.fit = function () {
      var box = bbox();
      if (!box) return;
      var rect = els.canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;   // panel not laid out yet
      var k = Math.min(
        (rect.width - PAD * 2) / box.w,
        (rect.height - PAD * 2) / box.h,
        MAX_SCALE
      );
      k = Math.max(k, MIN_SCALE);
      T.view.k = k;
      T.view.x = (rect.width - box.w * k) / 2 - box.x * k;
      T.view.y = Math.max(PAD, (rect.height - box.h * k) / 2 - box.y * k);
      apply();
    };

    function apply() {
      els.viewport.setAttribute(
        "transform",
        "translate(" + T.view.x + "," + T.view.y + ") scale(" + T.view.k + ")"
      );
    }
    T.apply = apply;

    /* Zoom about a point rather than the origin, so the thing you are looking at
     * stays the thing you are looking at. */
    function zoomAt(factor, cx, cy) {
      var next = Math.max(0.2, Math.min(T.view.k * factor, 3));
      T.view.x = cx - (cx - T.view.x) * (next / T.view.k);
      T.view.y = cy - (cy - T.view.y) * (next / T.view.k);
      T.view.k = next;
      apply();
    }

    T.zoomBy = function (factor) {
      var rect = els.canvas.getBoundingClientRect();
      zoomAt(factor, rect.width / 2, rect.height / 2);
    };

    // -------------------------------------------------------- highlighting

    /* Light a node and everything between it and the root. The ancestor chain IS
     * the derivation for that node, so highlighting it answers "why is this
     * here" without a click. */
    T.highlight = function (node) {
      clearClasses();
      if (!node) return;
      var chain = {}, cur = node;
      while (cur) { chain[cur.id] = true; cur = cur._parent; }
      T.nodes.forEach(function (n) {
        if (!n._el) return;
        n._el.classList.toggle("is-lit", !!chain[n.id]);
        n._el.classList.toggle("is-dim", !chain[n.id]);
        if (n._edge) n._edge.classList.toggle("is-lit", !!chain[n.id]);
      });
    };

    function clearClasses() {
      T.nodes.forEach(function (n) {
        if (!n._el) return;
        n._el.classList.remove("is-lit", "is-dim");
        if (n._edge) n._edge.classList.remove("is-lit");
      });
    }

    T.clearHighlight = function () {
      // A pin outranks the pointer leaving. This is the one line that turns
      // hover-preview into something you can keep on screen while you read.
      if (T.pinned) { T.highlight(T.pinned); return; }
      clearClasses();
    };

    T.pin = function (node) {
      T.pinned = node;
      els.canvas.classList.toggle("is-pinned", !!node);
      if (node) { T.highlight(node); card(node); }
      else { hideCard(); clearClasses(); }
    };

    /* The pinned detail, as a panel rather than a tooltip chasing the pointer.
     * It carries the full text — a label is clipped to 23 characters and a claim
     * is a sentence — and it is where the "open the source" link lives. That
     * link moved off the node deliberately: click used to navigate straight out
     * of the page, which made every click a gamble on leaving. */
    function card(node) {
      if (!T.detail) {
        T.detail = document.createElement("div");
        T.detail.className = "tcard";
        els.canvas.appendChild(T.detail);
        T.detail.addEventListener("click", function (e) {
          if (e.target.closest(".tcard__close")) T.pin(null);
        });
      }
      var kind = node.kind + (node.tier ? " · tier " + node.tier.toUpperCase() : "");
      if (node.hops) kind += " · " + node.hops + " hop" + (node.hops === 1 ? "" : "s");
      if (node.inferred) kind += " · inferred";
      if (node.refused) kind += " · refused";

      T.detail.innerHTML =
        '<button class="tcard__close" type="button" aria-label="Close">✕</button>' +
        '<span class="tcard__kind">' + esc(kind) + "</span>" +
        '<span class="tcard__label">' + esc(node.label) + "</span>" +
        (node.detail ? '<span class="tcard__detail">' + esc(node.detail) + "</span>" : "") +
        (node.key ? '<span class="tcard__key">' + esc(node.key) + "</span>" : "") +
        (node.href ? '<a class="tcard__go" href="' + esc(node.href) + '">open the source →</a>' : "");
      T.detail.classList.add("is-on");
    }

    function hideCard() { if (T.detail) T.detail.classList.remove("is-on"); }

    /* Called when a citation in prose is clicked. Centres the node it points at
     * — the two panels are side by side precisely so a citation can be followed
     * without leaving the answer. */
    T.focusKey = function (key) {
      var match = null;
      for (var i = 0; i < T.nodes.length; i++) {
        if (T.nodes[i].key === key) { match = T.nodes[i]; break; }
      }
      if (!match) return false;
      T.highlight(match);
      var rect = els.canvas.getBoundingClientRect();
      T.view.x = rect.width / 2 - (match.x + NODE_W / 2) * T.view.k;
      T.view.y = rect.height / 2 - (match.y + NODE_H / 2) * T.view.k;
      apply();
      return true;
    };

    // ----------------------------------------------------------- tooltip

    function showTip(node, event) {
      // The card is the detail view while something is pinned. A tooltip chasing
      // the pointer over the top of it is two things saying the same thing in
      // the same corner.
      if (T.pinned) return;
      if (!T.tip) {
        T.tip = document.createElement("div");
        T.tip.className = "ttip";
        els.canvas.appendChild(T.tip);
      }
      var kind = node.kind + (node.tier ? " · tier " + node.tier.toUpperCase() : "");
      T.tip.innerHTML =
        '<span class="ttip__kind">' + esc(kind) + "</span>" + esc(node.label) +
        (node.detail ? '<span class="ttip__detail"> — ' + esc(node.detail) + "</span>" : "") +
        '<span class="ttip__go">click to pin it</span>';
      T.tip.classList.add("is-on");

      var rect = els.canvas.getBoundingClientRect();
      T.tip.style.left = Math.min(event.clientX - rect.left + 12, rect.width - 260) + "px";
      T.tip.style.top = Math.min(event.clientY - rect.top + 12, rect.height - 90) + "px";
    }

    function hideTip() { if (T.tip) T.tip.classList.remove("is-on"); }

    // ------------------------------------------------------- interaction

    els.nodes.addEventListener("mouseover", function (e) {
      var g = e.target.closest ? e.target.closest(".tnode") : null;
      if (!g || !g._node) return;
      T.highlight(g._node);
      showTip(g._node, e);
    });
    els.nodes.addEventListener("mousemove", function (e) {
      var g = e.target.closest ? e.target.closest(".tnode") : null;
      if (g && g._node) showTip(g._node, e);
    });
    els.canvas.addEventListener("mouseleave", function () {
      T.clearHighlight();
      hideTip();
    });
    els.nodes.addEventListener("click", function (e) {
      var g = e.target.closest ? e.target.closest(".tnode") : null;
      if (!g || !g._node) return;
      e.stopPropagation();
      // Clicking the pinned node again unpins it — the same control both ways,
      // rather than a pin you can only escape by finding the close button.
      T.pin(T.pinned === g._node ? null : g._node);
      hideTip();
    });

    (function panZoom() {
      var dragging = false, sx = 0, sy = 0, ox = 0, oy = 0, moved = false;

      els.canvas.addEventListener("mousedown", function (e) {
        if (e.target.closest && (e.target.closest(".tnode") || e.target.closest(".tcard"))) return;
        dragging = true; moved = false;
        sx = e.clientX; sy = e.clientY;
        ox = T.view.x; oy = T.view.y;
        els.canvas.classList.add("is-panning");
      });
      global.addEventListener("mousemove", function (e) {
        if (!dragging) return;
        T.view.x = ox + (e.clientX - sx);
        T.view.y = oy + (e.clientY - sy);
        if (Math.abs(e.clientX - sx) + Math.abs(e.clientY - sy) > 3) moved = true;
        apply();
      });
      global.addEventListener("mouseup", function () {
        dragging = false;
        els.canvas.classList.remove("is-panning");
      });
      // A click on empty canvas clears the pin — but only a click, not the end
      // of a drag. Panning across the background and having the selection vanish
      // underneath you reads as a glitch.
      els.canvas.addEventListener("click", function (e) {
        if (moved) return;
        if (e.target.closest && (e.target.closest(".tnode") || e.target.closest(".tcard"))) return;
        if (T.pinned) T.pin(null);
      });
      els.canvas.addEventListener("wheel", function (e) {
        e.preventDefault();
        var rect = els.canvas.getBoundingClientRect();
        zoomAt(e.deltaY < 0 ? 1.12 : 1 / 1.12, e.clientX - rect.left, e.clientY - rect.top);
      }, { passive: false });
    })();

    global.addEventListener("resize", function () { if (T.nodes.length) T.fit(); });

    return T;
  }

  global.DerivationTree = DerivationTree;
})(window);
