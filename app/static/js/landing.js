/* CareerIT landing — a breathing grid of squares with a drifting light, plus
   ambient columns of this system's own code drifting up the sides. The hero
   text zone stays clear of both. No dependencies. */
(function () {
  const SHORT_SNIPPETS = [
`-- mastery, including skills you only IMPLIED
with recursive closure as (
    select dst as skill, weight as m, 0 as hop
    from edge where rel = 'evidences'
  union all
    select e.dst, c.m * e.weight * 0.7, c.hop + 1
    from closure c join edge e on e.src = c.skill
    where e.rel = 'implies' and c.hop < 3
      and c.m * e.weight * 0.7 > 0.15
)
select skill, max(m) as mastery
from closure group by skill;`,

`def gap_score(skill, mastery, market):
    deficit = max(0.0, market.demand(skill) - mastery)
    if deficit < EPS:
        return 0.0
    return (deficit
            * market.velocity(skill)
            * market.comp_lift(skill)
            * provability(skill)
            / effort_estimate(skill, mastery))`,

`def attribution_gate(bullet, ev):
    """No receipt, no claim."""
    allowed = ev.allowed_lexicon()
    for tok in numerals(bullet) | proper_nouns(bullet):
        if tok not in allowed:
            raise Fabrication(bullet, tok)`,

`Evidence(
    claim="Implemented Raft leader election",
    skills=[("distributed-consensus", "built", 0.9)],
    locus=[("raft/election.go", (40, 452), "a3f2b1c")],
    metrics={"loc": 412, "branch_coverage": 0.94},
    verifiable_by="go test ./raft -run TestElection",
)`,

`def parse_back(pdf_bytes, ir):
    extracted = pdfminer_text(pdf_bytes)
    fidelity = token_recall(ir.text, extracted)
    assert fidelity >= 0.98, fidelity
    assert headings_in_order(ir, extracted)
    return fidelity`,

`def rrf(rankings, k=60):
    """Fuse ranks, not scores -- cosine and BM25 don't compare."""
    fused = collections.defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return sorted(fused, key=fused.get, reverse=True)`,

`def demand(skill, archetype, now):
    total = 0.0
    for wk in buckets(skill, archetype):
        age = (now - wk.week).days / 7
        total += wk.count * wk.must_have_ratio * 0.5 ** (age / 12)
    return total`,

`def commit_delta(delta, tenant):
    """The only write path into the graph."""
    validate(delta, GRAPH_DELTA_SCHEMA)
    with tx() as cur:
        for node in delta.nodes:
            if seen(cur, node.content_hash):
                continue
            resolve_locus_or_reject(node)
            upsert_node(cur, tenant, node)
        refresh_mastery(cur, tenant)`,

`def snapshot_hash(graph, target, template):
    h = hashlib.sha256()
    for part in (graph.merkle_root, target.id,
                 template.version, SELECT_PROMPT_HASH,
                 REALIZE_PROMPT_HASH, MODEL_ID):
        h.update(part.encode())
    return h.hexdigest()   # same hash -> same bytes`,

`def validate_spec(spec):
    for ac in spec.acceptance_criteria:
        if ac.check_kind == "test" and not runnable(ac.cmd):
            raise SpecInvalid("unrunnable: " + ac.cmd)
        if ac.threshold is None:
            raise SpecInvalid("no threshold: " + ac.id)
    if not any(c.kind == "must_not" for c in spec.constraints):
        raise SpecInvalid("no forbidden shortcut proves nothing")`,

`for ev in stream:
    if ev.type == "session.status_terminated":
        break
    if ev.type == "session.status_idle":
        if ev.stop_reason.type == "requires_action":
            continue        # waiting on us, not finished
        break               # end_turn | retries_exhausted`,

`refresh materialized view concurrently skill_mastery_mv;

select skill_id, mastery, nearest_hop
from skill_mastery_mv
where tenant_id = $1 and mastery > 0.4
order by mastery desc;`,

`def repo_facts(path):
    return RepoFacts(
        loc=cloc(path),
        complexity=radon(path),
        patterns=semgrep(path, RULES),
        coverage=pytest_cov(path),
        authored=git_blame_share(path),
    )   # every number we trust originates here`,

`select props from node
where tenant_id = $1
  and valid_from <= $2
  and (valid_to is null or valid_to > $2);
-- the graph as it was: regenerate March's resume in July`,

`tools = [
    {"name": "read_file", "input_schema": READ},
    {"name": "propose_evidence", "input_schema": EVIDENCE,
     "defer_loading": True},   # the write tool does not exist yet
]
messages.append({"role": "system", "content": [
    {"type": "tool_addition",
     "tool": {"type": "tool_reference",
              "name": "propose_evidence"}},
]})`,

`def test_prefix_stays_cached():
    call(FIXTURE)
    second = call(FIXTURE)
    assert second.usage.cache_read_input_tokens > 0, (
        "a silent invalidator crept into the prefix"
    )`,
  ];

  const canvas = document.getElementById("grid");
  const codeRain = document.querySelector(".code-rain");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const reduceMotion =
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const CELL = 64;
  const INFLUENCE = 380;
  const WAVE_LENGTH = 360;
  const WAVE_SPEED = 0.0028;
  const BREATH_SCALE = 0.05;
  const BASE_ALPHA = 0.05;
  const BREATH_ALPHA = 0.08;
  const WAVE_K = (Math.PI * 2) / WAVE_LENGTH;

  const GLOW_PEAK_ALPHA = 0.65;
  const GLOW_PEAK_BLUR = 18;
  const GLOW_PEAK_WIDTH = 1.0;
  const HALO_ALPHA = 0.05;
  const SIGMA = INFLUENCE / 2.4;
  const SIGMA2 = 2 * SIGMA * SIGMA;

  const DRIFT_X_SPEED = 0.00008;
  const DRIFT_Y_SPEED = 0.00011;
  const DRIFT_X_AMP_RATIO = 0.42;
  const DRIFT_Y_AMP_RATIO = 0.42;
  const INTENSITY_SPEED = 0.00022;
  const INTENSITY_MIN = 0.55;
  const INTENSITY_RANGE = 0.45;

  const TEXT_MARGIN = 80;
  const TEXT_FADE = 70;

  const TILE_WIDTH = 240;
  const SIDE_COLUMNS_PER_SIDE = 1;
  const SIDE_MARGIN = 36;
  const SIDE_COL_GAP = 36;
  const TILE_V_GAP = 240;
  const TILE_SPEED_MIN = 8;
  const TILE_SPEED_MAX = 22;
  const LIGHT_BLANK_RADIUS = 280;
  const CODE_MAX_OPACITY = 0.26;

  let width = 0,
    height = 0,
    dpr = 1;
  let cells = [];
  let textZone = { x: 0, y: 0, w: 0, h: 0, valid: false };
  let tiles = [];
  let columns = [];
  let lastFrameT = 0;

  function resize() {
    dpr = window.devicePixelRatio || 1;
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    buildGrid();
    computeTextZone();
    if (!reduceMotion) buildCodeRain();
    if (reduceMotion) drawStaticFrame();
  }

  function buildGrid() {
    cells = [];
    const cols = Math.ceil(width / CELL) + 2;
    const rows = Math.ceil(height / CELL) + 2;
    const offsetX = (width - cols * CELL) / 2;
    const offsetY = (height - rows * CELL) / 2;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        cells.push({
          x: offsetX + c * CELL,
          y: offsetY + r * CELL,
        });
      }
    }
  }

  function computeTextZone() {
    const el = document.querySelector(".hero__content");
    if (el) {
      const r = el.getBoundingClientRect();
      if (r.height > 0) {
        textZone = {
          x: r.left - TEXT_MARGIN,
          y: r.top - TEXT_MARGIN,
          w: r.width + TEXT_MARGIN * 2,
          h: r.height + TEXT_MARGIN * 2,
          valid: true,
        };
        return;
      }
    }
    textZone.valid = false;
  }

  function pickSnippet(exclude) {
    for (let tries = 0; tries < 4; tries++) {
      const s =
        SHORT_SNIPPETS[Math.floor(Math.random() * SHORT_SNIPPETS.length)];
      if (s !== exclude) return s;
    }
    return SHORT_SNIPPETS[Math.floor(Math.random() * SHORT_SNIPPETS.length)];
  }

  function buildCodeRain() {
    if (!codeRain) return;
    codeRain.innerHTML = "";
    tiles = [];
    columns = [];

    const sideCols = width < 900 ? 1 : SIDE_COLUMNS_PER_SIDE;
    const sideWidth = sideCols * TILE_WIDTH + (sideCols - 1) * SIDE_COL_GAP;
    const centerGap = width - 2 * (SIDE_MARGIN + sideWidth);
    if (centerGap < 240) return;

    for (let i = 0; i < sideCols; i++) {
      columns.push({
        x: SIDE_MARGIN + i * (TILE_WIDTH + SIDE_COL_GAP),
        speed:
          TILE_SPEED_MIN + Math.random() * (TILE_SPEED_MAX - TILE_SPEED_MIN),
        tiles: [],
      });
    }
    for (let i = 0; i < sideCols; i++) {
      columns.push({
        x: width - SIDE_MARGIN - TILE_WIDTH - i * (TILE_WIDTH + SIDE_COL_GAP),
        speed:
          TILE_SPEED_MIN + Math.random() * (TILE_SPEED_MAX - TILE_SPEED_MIN),
        tiles: [],
      });
    }

    const APPROX_SPACING = 110 + TILE_V_GAP;
    const tilesPerCol = Math.ceil((height + 400) / APPROX_SPACING) + 1;

    for (const col of columns) {
      for (let i = 0; i < tilesPerCol; i++) {
        const el = document.createElement("div");
        el.className = "code-rain__tile";
        const pre = document.createElement("pre");
        pre.textContent = pickSnippet();
        el.appendChild(pre);
        codeRain.appendChild(el);

        const tile = {
          el,
          pre,
          column: col,
          x: col.x,
          y: 0,
          fadeRate: 0.07 + Math.random() * 0.12,
          height: 0,
          opacity: 0,
        };
        col.tiles.push(tile);
        tiles.push(tile);
      }
    }

    for (const t of tiles) {
      t.height = t.el.offsetHeight || 80;
    }

    for (const col of columns) {
      let y = -60 - Math.random() * 220;
      for (const t of col.tiles) {
        t.y = y;
        y += t.height + TILE_V_GAP;
      }
    }

    for (const t of tiles) {
      t.el.style.transform = `translate3d(${t.x.toFixed(1)}px, ${t.y.toFixed(
        1
      )}px, 0)`;
    }
  }

  function recycleTile(tile) {
    let lowestBottom = -Infinity;
    for (const t of tile.column.tiles) {
      if (t === tile) continue;
      const b = t.y + (t.height || 80);
      if (b > lowestBottom) lowestBottom = b;
    }
    const fallback = height + 20;
    const oldSnippet = tile.pre.textContent;
    tile.y = Math.max(fallback, lowestBottom + TILE_V_GAP);
    tile.x = tile.column.x;
    tile.pre.textContent = pickSnippet(oldSnippet);
    tile.height = 0;
    tile.opacity = 0;
  }

  function smoothstep01(x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    return x * x * (3 - 2 * x);
  }

  function pushOutOfTextZone(x, y) {
    if (!textZone.valid) return { x, y };
    const x0 = textZone.x,
      y0 = textZone.y;
    const x1 = x0 + textZone.w,
      y1 = y0 + textZone.h;
    if (x <= x0 || x >= x1 || y <= y0 || y >= y1) return { x, y };
    const cx = (x0 + x1) * 0.5;
    const cy = (y0 + y1) * 0.5;
    const dx = x - cx;
    const dy = y - cy;
    if (dx === 0 && dy === 0) return { x: x0, y: cy };
    const k = Math.max(
      Math.abs(dx) / (textZone.w * 0.5),
      Math.abs(dy) / (textZone.h * 0.5)
    );
    return { x: cx + dx / k, y: cy + dy / k };
  }

  function textEdgeFactor(cx, cy) {
    if (!textZone.valid) return 1;
    const halfW = textZone.w * 0.5;
    const halfH = textZone.h * 0.5;
    const rcx = textZone.x + halfW;
    const rcy = textZone.y + halfH;
    const dx = Math.abs(cx - rcx) - halfW;
    const dy = Math.abs(cy - rcy) - halfH;
    if (dx <= 0 && dy <= 0) return 0;
    const ex = Math.max(0, dx);
    const ey = Math.max(0, dy);
    const dist = Math.sqrt(ex * ex + ey * ey);
    return smoothstep01(dist / TEXT_FADE);
  }

  function updateCodeRain(dt, lightX, lightY, lightIntensity) {
    if (!tiles.length) return;
    const lightR2 = LIGHT_BLANK_RADIUS * LIGHT_BLANK_RADIUS;

    for (const tile of tiles) {
      if (tile.height === 0) {
        tile.height = tile.el.offsetHeight || 80;
      }

      tile.y -= tile.column.speed * dt;
      if (tile.y + tile.height < -20) {
        recycleTile(tile);
      }

      tile.el.style.transform = `translate3d(${tile.x.toFixed(1)}px, ${tile.y.toFixed(1)}px, 0)`;

      const midX = tile.x + TILE_WIDTH * 0.5;
      const midY = tile.y + tile.height * 0.5;

      let blank = 0;
      const ldx = midX - lightX;
      const ldy = midY - lightY;
      const ld2 = ldx * ldx + ldy * ldy;
      if (ld2 < lightR2) {
        const l = 1 - Math.sqrt(ld2) / LIGHT_BLANK_RADIUS;
        blank = l * lightIntensity;
      }

      const textGate = textEdgeFactor(midX, midY);

      const target = (1 - blank) * textGate * CODE_MAX_OPACITY;
      tile.opacity += (target - tile.opacity) * tile.fadeRate;
      tile.el.style.opacity = tile.opacity.toFixed(3);
    }
  }

  /* Reduced motion: one still frame of the grid, no light, no rain, no loop. */
  function drawStaticFrame() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, width, height);
    ctx.lineWidth = 1;
    ctx.strokeStyle = `rgba(255,255,255,${BASE_ALPHA + BREATH_ALPHA * 0.5})`;
    for (const cell of cells) {
      const cx = cell.x + CELL * 0.5;
      const cy = cell.y + CELL * 0.5;
      if (textEdgeFactor(cx, cy) === 0) continue;
      ctx.strokeRect(cell.x + 0.5, cell.y + 0.5, CELL - 1, CELL - 1);
    }
  }

  function frame(t) {
    const dt = lastFrameT ? Math.min(0.05, (t - lastFrameT) / 1000) : 0.016;
    lastFrameT = t;

    let lightX =
      width * 0.5 + Math.sin(t * DRIFT_X_SPEED) * width * DRIFT_X_AMP_RATIO;
    let lightY =
      height * 0.5 + Math.cos(t * DRIFT_Y_SPEED) * height * DRIFT_Y_AMP_RATIO;
    const pushed = pushOutOfTextZone(lightX, lightY);
    lightX = pushed.x;
    lightY = pushed.y;
    const intensity =
      INTENSITY_MIN +
      INTENSITY_RANGE * (0.5 + 0.5 * Math.sin(t * INTENSITY_SPEED));

    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, width, height);

    const inf2 = INFLUENCE * INFLUENCE;
    let shadowOn = false;

    for (let i = 0; i < cells.length; i++) {
      const cell = cells[i];

      const cx = cell.x + CELL * 0.5;
      const cy = cell.y + CELL * 0.5;

      const breath = Math.sin(WAVE_K * cx - t * WAVE_SPEED);
      const breathScale = 1 + breath * BREATH_SCALE;
      const breathAlpha = BASE_ALPHA + (breath * 0.5 + 0.5) * BREATH_ALPHA;

      let glow = 0;
      const cellGate = textEdgeFactor(cx, cy);
      if (cellGate > 0) {
        const dx = cx - lightX;
        const dy = cy - lightY;
        const d2 = dx * dx + dy * dy;
        if (d2 < inf2) {
          glow = Math.exp(-d2 / SIGMA2) * intensity * cellGate;
        }
      }

      const size = CELL * breathScale;
      const rx = cx - size * 0.5;
      const ry = cy - size * 0.5;

      const alpha = Math.min(1, breathAlpha + glow * GLOW_PEAK_ALPHA);

      if (glow > 0.015) {
        if (!shadowOn) {
          ctx.shadowColor = "rgba(255,255,255,1)";
          shadowOn = true;
        }
        ctx.shadowBlur = 3 + glow * GLOW_PEAK_BLUR;
      } else if (shadowOn) {
        ctx.shadowBlur = 0;
        shadowOn = false;
      }

      ctx.lineWidth = 1 + glow * GLOW_PEAK_WIDTH;
      ctx.strokeStyle = `rgba(255,255,255,${alpha})`;
      ctx.strokeRect(rx + 0.5, ry + 0.5, size - 1, size - 1);
    }

    if (shadowOn) ctx.shadowBlur = 0;

    const r = INFLUENCE * 1.25;
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, width, height);
    if (textZone.valid) {
      ctx.rect(textZone.x, textZone.y, textZone.w, textZone.h);
    }
    ctx.clip("evenodd");
    const grad = ctx.createRadialGradient(lightX, lightY, 0, lightX, lightY, r);
    grad.addColorStop(0, `rgba(255,255,255,${HALO_ALPHA * intensity})`);
    grad.addColorStop(
      0.55,
      `rgba(255,255,255,${HALO_ALPHA * 0.25 * intensity})`
    );
    grad.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = grad;
    ctx.fillRect(lightX - r, lightY - r, r * 2, r * 2);
    ctx.restore();

    updateCodeRain(dt, lightX, lightY, intensity);

    requestAnimationFrame(frame);
  }

  window.addEventListener("resize", resize);
  window.addEventListener("load", computeTextZone);
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      computeTextZone();
      if (reduceMotion) drawStaticFrame();
    });
  }

  resize();
  if (!reduceMotion) requestAnimationFrame(frame);
})();
