/* The map.
 *
 * Canvas, not SVG, and the same library agentit's code graph uses — vendored
 * locally so there is no CDN call at runtime. Hand-rolling this got the look
 * roughly right and never got the feel right: zoom, pan and pinch are what
 * make a dense graph explorable, and d3's quadtree simulation settles into
 * tighter, more honest clusters than an O(n²) loop ever did.
 *
 * The settings are lifted from agentit and then tuned for this data:
 *
 *   charge -110      strong repulsion, so clusters separate cleanly
 *   link distance    varies by relationship — a claim sits close to the thing
 *                    it came from, an implied skill hangs further out
 *   r = f(degree)    hubs emerge from connectivity, so the biggest dot on
 *                    screen is the thing most of the rest depends on
 *
 * Labels only above 1.6× zoom or on hover. At normal zoom this is a picture;
 * lean in and it becomes a diagram.
 */
(function () {
  "use strict";

  var host = document.getElementById("graph");
  if (!host || typeof ForceGraph !== "function") {
    if (host) host.innerHTML = '<p class="graph__empty">Couldn\'t load the map.</p>';
    return;
  }

  var FILL = {
    person: "rgba(255,255,255,1)",
    artifact: "rgba(255,255,255,0.82)",
    evidence: "rgba(255,255,255,0.62)",
    skill: "rgba(255,255,255,0.92)",
    skill_cluster: "rgba(255,255,255,0.30)",
  };
  // A claim nobody can check is drawn hollow, everywhere in the app.
  var HOLLOW = "rgba(255,255,255,0.45)";

  var LINK = {
    extracted_from: "rgba(255,255,255,0.20)",
    evidences: "rgba(255,255,255,0.16)",
    implies: "rgba(255,255,255,0.11)",
    prereq_of: "rgba(255,255,255,0.10)",
    member_of: "rgba(255,255,255,0.07)",
    made: "rgba(255,255,255,0.13)",
  };

  var hover = null, adj = new Map(), fg = null;

  var tip = null;

  fetch(host.dataset.src, { headers: { Accept: "application/json" } })
    .then(function (r) { return r.json(); })
    .then(function (data) {
      if (!data.nodes || !data.nodes.length) {
        host.innerHTML = '<p class="graph__empty">Nothing to draw yet.</p>';
        return;
      }
      draw(data);
    })
    .catch(function () {
      host.innerHTML = '<p class="graph__empty">Couldn\'t load the map.</p>';
    });

  function draw(data) {
    var deg = new Map();
    adj = new Map();
    data.links.forEach(function (l) {
      deg.set(l.source, (deg.get(l.source) || 0) + 1);
      deg.set(l.target, (deg.get(l.target) || 0) + 1);
      if (!adj.has(l.source)) adj.set(l.source, new Set());
      if (!adj.has(l.target)) adj.set(l.target, new Set());
      adj.get(l.source).add(l.target);
      adj.get(l.target).add(l.source);
    });
    data.nodes.forEach(function (n) {
      n.__deg = deg.get(n.id) || 0;
      n.__r = 2.0 + 1.35 * Math.sqrt(n.__deg) + (n.kind === "person" ? 2 : 0);
    });

    fg = ForceGraph()(host);

    // Attached after the library has mounted into `host`. Appending it first
    // meant force-graph's own setup removed it, so hovering did nothing.
    tip = document.createElement("div");
    tip.className = "graph__tip";
    tip.hidden = true;
    host.appendChild(tip);

    fg
      .backgroundColor("#050505")
      .graphData(data)
      .nodeRelSize(1)
      .nodeVal(function (n) { return n.__r; })
      .nodeLabel(function () { return ""; })   // our own tooltip, not the built-in
      .nodeCanvasObject(function (node, ctx, scale) {
        var r = node.__r;
        var dim = hover && node.id !== hover.id && !(adj.get(hover.id) || new Set()).has(node.id);
        ctx.globalAlpha = dim ? 0.12 : 1;

        var hollow = node.kind === "evidence" && node.tier === "d";
        ctx.beginPath();
        ctx.arc(node.x, node.y, r, 0, 2 * Math.PI);
        if (hollow) {
          ctx.fillStyle = "#050505";
          ctx.fill();
          ctx.strokeStyle = HOLLOW;
          ctx.lineWidth = 1 / scale;
          ctx.stroke();
        } else {
          ctx.fillStyle = FILL[node.kind] || "rgba(255,255,255,0.7)";
          ctx.fill();
        }

        // Worked-out skills get a ring, which is the flat equivalent of the
        // hatch used everywhere else for "we deduced this".
        if (node.kind === "skill" && node.inferred) {
          ctx.beginPath();
          ctx.arc(node.x, node.y, r + 2.2 / scale, 0, 2 * Math.PI);
          ctx.strokeStyle = "rgba(255,255,255,0.5)";
          ctx.lineWidth = 0.8 / scale;
          ctx.setLineDash([1.5 / scale, 1.5 / scale]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        if (!dim && (scale > 1.6 || (hover && node.id === hover.id))) {
          ctx.font = Math.max(9 / scale, 1.6) + 'px "JetBrains Mono", monospace';
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillStyle = "rgba(236,236,236,0.85)";
          ctx.fillText(node.label, node.x, node.y + r + 2 / scale);
        }
        ctx.globalAlpha = 1;
      })
      .nodePointerAreaPaint(function (node, colour, ctx) {
        ctx.fillStyle = colour;
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.__r + 3, 0, 2 * Math.PI);
        ctx.fill();
      })
      .linkColor(function (l) {
        return touches(l) ? "rgba(255,255,255,0.66)" : (LINK[l.rel] || LINK.evidences);
      })
      .linkWidth(function (l) { return touches(l) ? 1.2 : 0.55; })
      .onNodeHover(function (node) {
        hover = node || null;
        host.style.cursor = node ? "pointer" : "";
        if (!node || !tip) { if (tip) tip.hidden = true; return; }
        tip.innerHTML = "<strong>" + esc(node.label) + "</strong>"
          + "<span>" + describe(node) + "</span>"
          + (aside(node) ? "<span>" + aside(node) + "</span>" : "");
        tip.hidden = false;
      })
      .onNodeClick(function (node) {
        if (node.kind === "skill" && node.key) {
          window.location.href = "/skill/" + encodeURIComponent(node.key);
        } else if (node.url) {
          window.open(node.url, "_blank", "noopener");
        }
      })
      .onBackgroundClick(function () { hover = null; if (tip) tip.hidden = true; });

    fg.d3Force("charge").strength(-110);
    fg.d3Force("link").distance(function (l) {
      return l.rel === "extracted_from" ? 26
           : l.rel === "made" ? 34
           : l.rel === "evidences" ? 48
           : l.rel === "member_of" ? 40
           : 78;                                   // implies / prereq_of
    });

    fit();
    setTimeout(fit, 600);

    host.addEventListener("pointermove", function (e) {
      if (!tip || tip.hidden) return;
      var box = host.getBoundingClientRect();
      tip.style.left = Math.min(box.width - 240, e.clientX - box.left + 14) + "px";
      tip.style.top = Math.min(box.height - 90, e.clientY - box.top + 14) + "px";
    });

    new ResizeObserver(function () {
      fg.width(host.clientWidth).height(host.clientHeight);
    }).observe(host);
  }

  function fit() {
    if (!fg) return;
    fg.width(host.clientWidth).height(host.clientHeight);
    fg.zoomToFit(500, 40);
  }

  function touches(l) {
    if (!hover) return false;
    var s = l.source.id || l.source, t = l.target.id || l.target;
    return s === hover.id || t === hover.id;
  }

  function describe(n) {
    return { person: "you", artifact: "something you gave us",
             evidence: "something we found", skill: "a skill",
             skill_cluster: "a group of skills" }[n.kind] || n.kind;
  }

  function aside(n) {
    if (n.kind === "skill") {
      return n.inferred
        ? "We worked this out — it isn't written anywhere you gave us."
        : "Said outright in what you gave us.";
    }
    if (n.kind === "evidence") {
      return n.tier === "d" ? "Nobody can check this one."
                            : "Someone could check this.";
    }
    return "";
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }
})();
