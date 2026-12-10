// Live demo of BGPgen: loads a graph into the WebAssembly engine (wasm/bgpgen.js, built by
// cpp/wasm/build.sh), runs a workload, and replays the search trace the engine recorded.
"use strict";

const $ = id => document.getElementById(id);
const fmt = n => n.toLocaleString("en-US");
const escHtml = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------- graphs and names ----------
const GRAPHS = {
  dbpedia: { file: "data/dbpedia-sample.nt.gz", native: "dbpedia-sample.nt.gz", gz: true,
    note: "A connected sample of DBpedia100k with 6,000 entities and 220 predicates. The entities are named by their Wikidata ids. License: CC BY-SA 3.0." },
  university: { file: "data/university.nt", native: "university.nt",
    note: "A synthetic graph of departments, professors, students and courses. It has only 8 predicates and therefore few distinct queries per template. License: CC0 1.0." },
  library: { file: "data/library.nt", native: "library.nt",
    note: "A synthetic graph of members, loans, books and publishers with 14 predicates. License: CC0 1.0." },
};
const PREFIXES = [
  ["http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdf:"],
  ["http://example.org/dbpedia100k/", "dbp:"],
  ["http://example.org/university/", "uni:"],
  ["http://example.org/library#", "lib:"],
];
function short(tok) {
  if (!tok || tok[0] !== "<") return tok && tok.length > 40 ? tok.slice(0, 37) + "…" : tok;
  const iri = tok.slice(1, -1);
  for (const [ns, p] of PREFIXES) if (iri.startsWith(ns)) return p + iri.slice(ns.length);
  return tok;
}
const clip = (s, n = 18) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

const PRESETS = [
  ["path 2", "?x B ?y, ?y B ?z"],
  ["path 4", "?a B ?b, ?b B ?c, ?c B ?d, ?d B ?e"],
  ["star 3", "?s B ?a, ?s B ?b, ?s B ?c"],
  ["star 5", "?s B ?a, ?s B ?b, ?s B ?c, ?s B ?d, ?s B ?e"],
  ["tree", "?a B ?b, ?b B ?c, ?b B ?d, ?d B ?e"],
  ["triangle", "?x B ?y, ?y B ?z, ?z B ?x"],
  ["square", "?w B ?x, ?x B ?y, ?y B ?z, ?z B ?w"],
];

// ---------- state ----------
let M = null;            // the engine
let loaded = null;       // name of the graph in the engine
let graphInfo = null;    // its loadGraph() answer
const graphText = {};    // downloaded N-Triples per graph
let last = null;         // last run: {opts, res, info, graph}

// ---------- template drawing ----------
function layout(n, edges) {
  // Small force layout from several seeded starts; keeps the one with the fewest edge
  // crossings, so the same template always gets the same picture.
  if (n === 1) return [[0.5, 0.5]];
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const cross = pos => {
    let c = 0;
    const E = edges.filter(([a, b]) => a !== b);
    for (let i = 0; i < E.length; i++) for (let j = i + 1; j < E.length; j++) {
      const [a, b] = E[i], [p, q] = E[j];
      if (a === p || a === q || b === p || b === q) continue;
      const o = (u, v, w) => Math.sign((pos[v][0] - pos[u][0]) * (pos[w][1] - pos[u][1]) - (pos[v][1] - pos[u][1]) * (pos[w][0] - pos[u][0]));
      if (o(a, b, p) !== o(a, b, q) && o(p, q, a) !== o(p, q, b)) c++;
    }
    return c;
  };
  let best = null, bestScore = Infinity;
  for (let trial = 0; trial < 16; trial++) {
    const pos = Array.from({ length: n }, (_, i) => trial === 0
      ? [Math.cos(2 * Math.PI * i / n + 0.3), Math.sin(2 * Math.PI * i / n + 0.3)] : [rnd() * 2 - 1, rnd() * 2 - 1]);
    for (let it = 0; it < 400; it++) {
      const f = pos.map(() => [0, 0]);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) {
        const dx = pos[i][0] - pos[j][0], dy = pos[i][1] - pos[j][1], d2 = dx * dx + dy * dy + 1e-4;
        f[i][0] += 0.03 * dx / d2; f[i][1] += 0.03 * dy / d2;
      }
      for (const [a, b] of edges) if (a !== b) {
        const dx = pos[b][0] - pos[a][0], dy = pos[b][1] - pos[a][1], d = Math.hypot(dx, dy) + 1e-6, k = 0.05 * (d - 0.7);
        f[a][0] += k * dx / d; f[a][1] += k * dy / d; f[b][0] -= k * dx / d; f[b][1] -= k * dy / d;
      }
      pos.forEach((p, i) => { p[0] += Math.max(-0.2, Math.min(0.2, f[i][0])); p[1] += Math.max(-0.2, Math.min(0.2, f[i][1])); });
    }
    const score = cross(pos);
    if (score < bestScore) { bestScore = score; best = pos; }
    if (score === 0) break;
  }
  const xs = best.map(p => p[0]), ys = best.map(p => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  return best.map(([x, y]) => [(x - x0) / ((x1 - x0) || 1), (y - y0) / ((y1 - y0) || 1)]);
}

// state (optional): {slot: {term, cls}, edge: {pred, cls}, focusSlot}
function templateSVG(info, state = {}) {
  const n = info.slots.length, W = 320, H = n <= 3 ? 190 : 230, pad = 48;
  const pos = layout(n, info.triples.map(t => [t.s, t.o])).map(([x, y]) => [pad + x * (W - 2 * pad), pad + y * (H - 2 * pad)]);
  const rx = info.slots.map(nm => Math.max(16, clip(nm, 8).length * 3.6 + 6));
  const rim = (slot, ux, uy) => 1 / Math.hypot(ux / rx[slot], uy / 16); // distance to the node's border
  const order = {}; info.steps.forEach((s, k) => { order[s.edge] = { k: k + 1, check: s.dir === "check" }; });
  const pairCount = {}, pairIdx = [];
  info.triples.forEach((t, i) => { const key = [Math.min(t.s, t.o), Math.max(t.s, t.o)].join("-"); pairIdx[i] = pairCount[key] = (pairCount[key] || 0) + 1; });
  let out = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Template graph"><defs>
    ${["n", "ok", "bad", "on"].map(c => `<marker id="tm-${c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="${c === "ok" || c === "on" ? "var(--accent)" : c === "bad" ? "var(--bad)" : "var(--muted)"}"/></marker>`).join("")}</defs>`;
  info.triples.forEach((t, i) => {
    const st = (state.edge || {})[i], col = st ? (st.cls === "bad" ? "var(--bad)" : "var(--accent)") : "var(--muted)";
    const [x1, y1] = pos[t.s], [x2, y2] = pos[t.o];
    const key = [Math.min(t.s, t.o), Math.max(t.s, t.o)].join("-"), cnt = pairCount[key];
    let path, lx, ly;
    if (t.s === t.o) {
      path = `M${x1 - 8},${y1 - 14} C${x1 - 30},${y1 - 60} ${x1 + 30},${y1 - 60} ${x1 + 8},${y1 - 14}`; lx = x1; ly = y1 - 50;
    } else {
      const off = (pairIdx[i] - (cnt + 1) / 2) * 34 * (t.s < t.o ? 1 : -1);
      const L = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / L, uy = (y2 - y1) / L;
      const mx = (x1 + x2) / 2 - uy * off, my = (y1 + y2) / 2 + ux * off;
      const r1 = rim(t.s, ux, uy) + 1, r2 = rim(t.o, ux, uy) + 3;
      const sx = x1 + ux * r1, sy = y1 + uy * r1, ex = x2 - ux * r2, ey = y2 - uy * r2;
      path = `M${sx},${sy} Q${mx},${my} ${ex},${ey}`; lx = (sx + 2 * mx + ex) / 4 - uy * 11; ly = (sy + 2 * my + ey) / 4 + ux * 11;
    }
    const plabel = st && st.pred ? clip(short(st.pred), 16) : t.pb === "bound" ? "B" : t.pb === "var" ? "?" : "?/B";
    const o = order[i] || { k: "", check: false };
    out += `<path d="${path}" fill="none" stroke="${col}" stroke-width="${st ? 2.6 : 1.5}" marker-end="url(#tm-${st ? (st.cls === "bad" ? "bad" : "ok") : "n"})"/>
      <text x="${lx}" y="${ly + 4}" text-anchor="middle" font-size="11" font-style="italic" fill="${col}" paint-order="stroke" stroke="var(--surface)" stroke-width="4">${escHtml(plabel)}</text>
      <g><circle cx="${lx}" cy="${ly - 13}" r="7" fill="var(--surface)" stroke="${col}"/><text x="${lx}" y="${ly - 9.5}" text-anchor="middle" font-size="9" fill="${col}">${o.check ? "✓" : o.k}</text></g>`;
  });
  info.slots.forEach((name, i) => {
    const [x, y] = pos[i], st = (state.slot || {})[i], root = i === info.root;
    const fill = st ? (st.cls === "bad" ? "var(--bad-soft)" : "var(--accent-soft)") : "var(--node-soft)";
    const stroke = st ? (st.cls === "bad" ? "var(--bad)" : "var(--accent)") : "var(--node)";
    const nm = clip(name, 8), rw = rx[i];
    out += `<ellipse cx="${x}" cy="${y}" rx="${rw}" ry="16" fill="${fill}" stroke="${stroke}" stroke-width="2"/>`;
    if (root) out += `<ellipse cx="${x}" cy="${y}" rx="${rw + 4}" ry="20" fill="none" stroke="${stroke}" stroke-width="1.5"/>`;
    out += `<text x="${x}" y="${y + 4}" text-anchor="middle" font-size="12" font-style="italic" fill="var(--fg)">${escHtml(nm)}</text>`;
    if (st && st.term) out += `<text x="${x}" y="${y + 33}" text-anchor="middle" font-size="10.5" font-weight="600" fill="${stroke}" paint-order="stroke" stroke="var(--surface)" stroke-width="4">${escHtml(clip(short(st.term), 20))}</text>`;
  });
  return out + "</svg>";
}

function drawTemplateBox() {
  if (!M) return null;
  const info = JSON.parse(M.templateInfo($("template").value));
  if (info.error) { $("template-err").textContent = info.error; $("template-svg").innerHTML = ""; return null; }
  $("template-err").textContent = "";
  $("template-svg").innerHTML = templateSVG(info);
  return info;
}

// ---------- graph loading ----------
async function ensureGraph(name) {
  if (loaded === name) return graphInfo;
  const g = GRAPHS[name];
  if (!graphText[name]) {
    $("graph-note").textContent = "Downloading…";
    const res = await fetch(g.file);
    if (!res.ok) throw new Error(`cannot load ${g.file} (${res.status})`);
    graphText[name] = g.gz ? await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).text() : await res.text();
  }
  const info = JSON.parse(M.loadGraph(graphText[name]));
  if (info.error) throw new Error(info.error);
  loaded = name; graphInfo = info;
  $("graph-note").textContent = `${g.note} Parsed and indexed in ${fmt(Math.round(info.ms))} ms.`;
  return info;
}

// ---------- run ----------
function readOpts() {
  return {
    template: $("template").value.trim(), num: +$("num").value, seed: +$("seed").value || 0,
    seedGroups: $("seed-groups").checked, skipKnown: $("skip-known").checked,
    novelty: $("novelty").checked ? 1 : 0, cardBuckets: Math.max(0, Math.min(12, +$("buckets").value || 0)),
    cardMax: +$("card-max").value, attemptBudget: 100, traceLimit: 4000,
  };
}

function cliCommand(o, graph) {
  const parts = [`bgpgen --data ${GRAPHS[graph].native} --shape complex`, `--template "${o.template}"`, `--num ${o.num} --seed ${o.seed}`];
  const flags = [];
  if (o.seedGroups) flags.push("--seed-groups");
  if (o.novelty) flags.push("--novelty 1");
  if (o.skipKnown) flags.push("--skip-known --max-known 1 --per-seed auto --retire-seeds");
  if (o.cardBuckets) flags.push(`--card-buckets ${o.cardBuckets} --card-max ${o.cardMax}`);
  flags.push("--attempt-budget 100");
  return [...parts, ...flags].join(" \\\n  ");
}

async function run() {
  const btn = $("run");
  btn.disabled = true; btn.textContent = "Running…";
  try {
    const graph = $("graph").value, o = readOpts();
    const info = drawTemplateBox();
    if (!info) return;
    await ensureGraph(graph);
    const t0 = performance.now();
    const res = JSON.parse(M.runWorkload(o));
    const wall = performance.now() - t0;
    if (res.error) { $("template-err").textContent = res.error; return; }
    last = { opts: o, res, info, graph, wall };
    showResults(); setupAnimation();
  } catch (e) {
    $("stop").textContent = "Error: " + e.message; $("stop").className = "note warn";
  } finally {
    btn.disabled = false; btn.textContent = "Generate queries";
  }
}

function showResults() {
  const { opts: o, res, graph } = last, r = res.report, q = res.queries;
  $("stats").innerHTML = [
    [fmt(q.length), `queries of ${fmt(o.num)} requested`],
    [`${(res.sampleMs + res.countMs).toFixed(res.sampleMs + res.countMs < 10 ? 1 : 0)} ms`, `${res.sampleMs.toFixed(1)} ms search, ${res.countMs.toFixed(1)} ms counting`],
    [fmt(r.duplicates), "duplicates removed"],
    [fmt(r.attempts), `start nodes in ${fmt(r.passes)} pass${r.passes > 1 ? "es" : ""}`],
  ].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");
  const notes = [];
  if (q.length < o.num) notes.push(`The run stopped with ${fmt(q.length)} queries because ${/exhausted/.test(r.stop) ? "a full pass over the start nodes gave no new query" : r.stop || "there were no more start nodes"}. The graph may contain no further distinct queries of this template, or the search did not find them within its limits.`);
  if (o.cardBuckets) notes.push(`Queries per cardinality range: ${r.bucketFill.join(" · ")}. ${fmt(r.droppedFull)} queries were dropped because their range was full, and ${fmt(r.droppedOutside)} because their cardinality lies outside of 1 to ${fmt(o.cardMax)}. The largest cardinality in the workload is ${fmt(Math.max(0, ...q.map(x => x.y)))}. A range stays empty if the search finds no query for it.`);
  const over = q.filter(x => x.y < 0).length;
  if (over) notes.push(`For ${over} queries the count exceeded the counting budget (shown as –).`);
  $("stop").textContent = notes.join(" "); $("stop").className = "note" + (q.length < o.num ? " warn" : "");

  $("hist").innerHTML = histSVG(q.map(x => x.y), o);
  $("cover").innerHTML = coverageSVG(q);
  $("queries").innerHTML = q.length ? `<table class="data"><thead><tr><th class="num">#</th><th>Query (prefixes: rdf, dbp, uni, lib)</th><th class="num">Cardinality</th></tr></thead><tbody>${
    q.map((x, i) => `<tr><td class="num">${i + 1}</td><td class="q">${escHtml(x.tp.map(t => t.map(short).join(" ")).join(" . "))}</td><td class="num">${x.y < 0 ? "–" : fmt(x.y)}</td></tr>`).join("")}</tbody></table>`
    : `<p class="muted" style="padding:10px">No query was found for this template on this graph.</p>`;
  $("cli").textContent = cliCommand(o, graph);
  $("download").disabled = !q.length;
}

// Compact numbers for axis labels: 1, 3.2, 10, 320, 1k, 32k, 1M.
function compact(v) {
  const r = Number(v.toPrecision(2));
  if (r >= 1e6) return `${Number((r / 1e6).toPrecision(2))}M`;
  if (r >= 1e3) return `${Number((r / 1e3).toPrecision(2))}k`;
  return String(r);
}

// Without --card-buckets: one bar per power of ten. With it: one bar per range the run
// aimed at (equally wide on a log scale from 1 to --card-max, as the engine counts them)
// and a line at the number of queries asked for per range.
function histSVG(ys, o) {
  const ok = ys.filter(y => y >= 1), W = 360, H = 190, x0 = 30, base = H - 26;
  let edges, title;
  if (o.cardBuckets) {
    const L = Math.log10(o.cardMax), B = o.cardBuckets;
    edges = Array.from({ length: B + 1 }, (_, k) => 10 ** (k * L / B));
    title = `Number of queries per cardinality range (${B} ranges between 1 and ${compact(o.cardMax)})`;
  } else {
    const top = Math.max(3, Math.ceil(Math.log10(Math.max(...ok, 10) + 1)));
    edges = Array.from({ length: top + 1 }, (_, k) => 10 ** k);
    title = "Number of queries per order of magnitude of the cardinality";
  }
  const n = edges.length - 1, bins = new Array(n).fill(0);
  const L = Math.log10(edges[n]);
  ok.forEach(y => { const k = Math.floor(Math.log10(y) / L * n); if (k < n || !o.cardBuckets) bins[Math.min(n - 1, k)]++; });
  const target = o.cardBuckets ? o.num / n : 0;
  const m = Math.max(...bins, target, 1), bw = (W - x0 - 16) / n, hh = base - 40;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Histogram of the cardinalities"><text x="0" y="12" font-size="11" fill="var(--fg)">${escHtml(title)}</text>
    <line x1="${x0}" y1="${base}" x2="${W}" y2="${base}" stroke="var(--line)"/>`;
  bins.forEach((b, i) => {
    const bh = hh * b / m, x = x0 + i * bw;
    s += `<rect x="${x + 1.5}" y="${base - bh}" width="${bw - 3}" height="${bh}" rx="2" fill="var(--accent)"><title>${b} queries with ${compact(edges[i])} ≤ cardinality < ${compact(edges[i + 1])}</title></rect>
      <text x="${x + bw / 2}" y="${base - bh - 4}" text-anchor="middle" font-size="10" fill="${b ? "var(--fg)" : "var(--bad)"}">${b}</text>`;
  });
  const every = n > 8 ? 2 : 1;
  edges.forEach((e, i) => { if (i % every === 0) s += `<text x="${x0 + i * bw}" y="${H - 10}" text-anchor="middle" font-size="9.5" fill="var(--fg)">${compact(e)}</text>`; });
  if (target) {
    const y = base - hh * target / m;
    s += `<line x1="${x0}" y1="${y}" x2="${x0 + n * bw}" y2="${y}" stroke="var(--node)" stroke-dasharray="4 3"/>
      <line x1="${W - 118}" y1="24" x2="${W - 100}" y2="24" stroke="var(--node)" stroke-dasharray="4 3"/>
      <text x="${W - 96}" y="27" font-size="9.5" fill="var(--node)">asked per range</text>`;
  }
  return s + "</svg>";
}

function coverageSVG(qs) {
  const c = {};
  qs.forEach(q => q.tp.forEach(t => { if (t[1][0] === "<") c[t[1]] = (c[t[1]] || 0) + 1; }));
  const used = Object.keys(c).length, total = graphInfo.predicates.length;
  const top = Object.entries(c).sort((a, b) => b[1] - a[1]).slice(0, 8), W = 360, rh = 17, H = 30 + Math.max(1, top.length) * rh;
  const m = Math.max(...top.map(t => t[1]), 1);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicate coverage"><text x="0" y="12" font-size="11" fill="var(--fg)">${used} of ${total} predicates of the graph are used. Most frequent:</text>`;
  top.forEach(([p, n], i) => {
    const y = 22 + i * rh, w = (W - 190) * n / m;
    s += `<text x="136" y="${y + 11}" text-anchor="end" font-size="10.5" fill="var(--fg)">${escHtml(clip(short(p), 22))}</text>
      <rect x="142" y="${y + 2}" width="${w}" height="${rh - 5}" rx="2" fill="var(--node)"/><text x="${146 + w}" y="${y + 11}" font-size="10" fill="var(--fg)">${n}</text>`;
  });
  return s + "</svg>";
}

// ---------- search animation ----------
const K = { Start: 0, Reject: 1, Assign: 2, Undo: 3, DeadEnd: 4, CheckOk: 5, CheckFail: 6, GiveUp: 7, Known: 8, Dropped: 9, Kept: 10 };
const REASON = ["", "it cannot complete the template", "it is already used in this match", "it has too few neighbours"];
let anim = { segs: [], seg: 0, ev: 0, timer: null };

function setupAnimation() {
  stopPlay();
  const tr = last.res.trace;
  const segs = [];
  for (const e of tr.events) { if (e[0] === K.Start) segs.push([]); if (segs.length) segs[segs.length - 1].push(e); }
  // Open at the first start node that gives a query; the first button goes back to node 1.
  const firstKept = Math.max(0, segs.findIndex(sg => sg.some(e => e[0] === K.Kept)));
  anim = { segs, seg: firstKept, ev: 0, timer: null, treeSeg: -1, tree: null };
  $("anim-legend").innerHTML = `The engine recorded ${fmt(tr.events.length)} events on ${fmt(segs.length)} start nodes${tr.full ? " (the recording stops after 4,000 events)" : ""}.
    The tree contains all pairs that the search visits from the current start node. Pairs that are not visited yet are drawn faint.
    Green: current match. Red: rejected pair (hover for the reason). Grey and dashed: backtracked. Blue ring: current step.`;
  drawAnim();
}

// Replays the events of one start node up to (and including) index `upto`.
function replay(seg, upto) {
  const { info } = last, terms = last.res.trace.terms, T = i => (i >= 0 ? terms[i] : "");
  const slot = {}, edge = {}, rows = [], stack = [];
  let verdict = null;
  const add = (row) => { row.depth = stack.length; rows.push(row); return row; };
  for (let i = 0; i <= upto && i < seg.length; i++) {
    const [k, step, sl, reason, node, pred, other] = seg[i], st = info.steps[step] || {};
    const cur = i === upto;
    if (k === K.Start) { stack.length = 0; const r = add({ label: T(node), cls: "on", note: `start node for ${info.slots[sl]}`, cur }); stack.push(r); slot[sl] = { term: T(node), cls: "on" }; }
    else if (k === K.Assign) { const r = add({ label: T(node), pred: T(pred), rev: st.dir === "rev", cls: "on", note: `${info.slots[sl]}`, cur }); stack.push(r); slot[sl] = { term: T(node), cls: "on" }; edge[st.edge] = { pred: T(pred), cls: "on" }; }
    else if (k === K.Undo) { const r = stack.pop(); if (r) { r.cls = "off"; r.note += " · backtracked"; if (cur) r.cur = true; } delete slot[sl]; delete edge[st.edge]; }
    else if (k === K.Reject) add({ label: T(node), pred: T(pred), rev: st.dir === "rev", cls: "bad", note: REASON[reason], cur });
    else if (k === K.DeadEnd) add({ label: "× no edges here", cls: "bad", note: `${short(T(node))} has no ${st.dir === "rev" ? "in" : "out"}-edges for this step`, cur });
    else if (k === K.CheckFail) { add({ label: `× no edge ${short(T(node))} → ${short(T(other))}`, cls: "bad", note: "closing step fails", cur }); }
    else if (k === K.CheckOk) { add({ label: `✓ ${short(T(node))} → ${short(T(other))}`, pred: T(pred), cls: "on", note: "closing step", cur }); edge[st.edge] = { pred: T(pred), cls: "on" }; }
    else if (k === K.GiveUp) add({ label: "× attempt budget used up", cls: "bad", note: "next start node", cur });
    else if (k === K.Known) { verdict = "known"; add({ label: "match → query already in the workload", cls: "bad", note: "not kept", cur }); }
    else if (k === K.Dropped) { verdict = "dropped"; add({ label: `match → counted, ${reason ? "outside the ranges" : "its range is full"}`, cls: "bad", note: "not kept", cur }); }
    else if (k === K.Kept) {
      verdict = "kept"; const q = last.res.queries[pred];
      add({ label: `match → new query #${pred + 1}, cardinality ${q && q.y >= 0 ? fmt(q.y) : "–"}`, cls: "ok", note: "kept", cur });
      stack.forEach(r => { if (r.cls === "on") r.cls = "ok"; });
    }
  }
  return { slot, edge, rows, verdict };
}

function eventText(e) {
  const { info } = last, terms = last.res.trace.terms, T = i => short(i >= 0 ? terms[i] : ""), st = info.steps[e[1]] || {};
  const t = info.triples[st.edge], sn = s => info.slots[s];
  const stepTxt = t ? `Step ${e[1] + 1} (${sn(t.s)} → ${sn(t.o)})` : "";
  switch (e[0]) {
    case K.Start: return ["Search", `Start node ${T(e[4])} for ${sn(e[2])}.`];
    case K.Assign: return ["Search", `${stepTxt}: pair (${T(e[5])}, ${T(e[4])}), so ${sn(e[2])} = ${T(e[4])}.`];
    case K.Undo: return ["Search", `Backtrack: ${sn(e[2])} = ${T(e[4])} gives no new query.`];
    case K.Reject: return ["Search", `${stepTxt}: ${T(e[4])} via ${T(e[5])} is skipped because ${REASON[e[3]]}.`];
    case K.DeadEnd: return ["Search", `${stepTxt}: ${T(e[4])} has no edges for this step.`];
    case K.CheckOk: return ["Search", `Closing step: the edge ${T(e[4])} → ${T(e[6])} exists (${T(e[5])}), so the template is matched.`];
    case K.CheckFail: return ["Search", `Closing step: there is no edge ${T(e[4])} → ${T(e[6])}.`];
    case K.GiveUp: return ["Search", "The attempt budget of this start node (100 pairs) is used up."];
    case K.Known: return ["Check", "The key of the query, its smallest form under the automorphisms of the template, is already known. The query is not kept."];
    case K.Dropped: return ["Cardinality", `The query is counted, but ${e[3] ? "its cardinality lies outside the ranges" : "its cardinality range is already full"}. The query is not kept.`];
    case K.Kept: { const q = last.res.queries[e[5]]; return ["Cardinality", `The key is new, so query #${e[5] + 1} is kept. Its exact cardinality is ${q && q.y >= 0 ? fmt(q.y) : "above the counting budget"}.`]; }
  }
  return ["", ""];
}

// The DFS tree of one start node, from all of its events. Every node knows the event at
// which it appears (born) and, for assigned nodes, the event that takes it back (undone).
function buildTree(seg) {
  const { info } = last, terms = last.res.trace.terms, T = i => (i >= 0 ? terms[i] : "");
  const nodes = [], stack = [];
  let lastCheck = null;
  const add = (n, i) => { n.id = nodes.length; n.born = i; n.parent = n.parent ?? (stack.length ? stack[stack.length - 1].id : -1); n.kids = []; if (n.parent >= 0) nodes[n.parent].kids.push(n.id); nodes.push(n); return n; };
  seg.forEach((e, i) => {
    const [k, step, sl, reason, node, pred, other] = e, st = info.steps[step] || {}, rev = st.dir === "rev";
    const verdictParent = lastCheck && lastCheck.born === i - 1 ? lastCheck.id : undefined;
    if (k !== K.Known && k !== K.Kept && k !== K.Dropped) lastCheck = null;
    if (k === K.Start) stack.push(add({ kind: "start", label: T(node), slot: sl, parent: -1 }, i));
    else if (k === K.Assign) stack.push(add({ kind: "assign", label: T(node), pred: T(pred), rev, slot: sl }, i));
    else if (k === K.Undo) { const n = stack.pop(); if (n) n.undone = i; }
    else if (k === K.Reject) add({ kind: "reject", label: T(node), pred: T(pred), rev, why: REASON[reason] }, i);
    else if (k === K.DeadEnd) add({ kind: "fail", label: "no edges", why: `${short(T(node))} has no edges for this step` }, i);
    else if (k === K.CheckFail) add({ kind: "fail", label: "no edge", why: `no edge ${short(T(node))} → ${short(T(other))}` }, i);
    else if (k === K.CheckOk) lastCheck = add({ kind: "check", label: "✓", pred: T(pred), why: `edge ${short(T(node))} → ${short(T(other))}` }, i);
    else if (k === K.GiveUp) add({ kind: "fail", label: "budget", why: "attempt budget used up" }, i);
    else if (k === K.Known) add({ kind: "known", label: "known", parent: verdictParent, why: "query already in the workload" }, i);
    else if (k === K.Dropped) add({ kind: "known", label: "dropped", parent: verdictParent, why: "its cardinality range is full" }, i);
    else if (k === K.Kept) { const q = last.res.queries[pred]; add({ kind: "kept", label: `#${pred + 1}: ${q && q.y >= 0 ? fmt(q.y) : "–"}`, parent: verdictParent, why: `new query #${pred + 1}, cardinality ${q && q.y >= 0 ? fmt(q.y) : "over the budget"}` }, i); }
  });
  // Layout: leaves side by side in DFS order (rejected pairs narrow), a parent above the
  // middle of its children. x in pixels.
  let cursor = 0;
  const width = n => (n.kind === "reject" || n.kind === "fail" ? 24 : n.kind === "kept" || n.kind === "known" ? 78 : 84);
  const shift = (id, dx) => { nodes[id].x += dx; nodes[id].kids.forEach(c => shift(c, dx)); };
  const place = (id, depth) => {
    const n = nodes[id]; n.depth = depth;
    if (!n.kids.length) { n.x = cursor + width(n) / 2; cursor += width(n); return; }
    const start = cursor;
    n.kids.forEach(c => place(c, depth + 1));
    if (cursor - start < width(n)) { // a node's name needs its own width, even above narrow leaves
      const dx = (width(n) - (cursor - start)) / 2;
      n.kids.forEach(c => shift(c, dx));
      cursor = start + width(n);
    }
    n.x = (nodes[n.kids[0]].x + nodes[n.kids[n.kids.length - 1]].x) / 2;
  };
  if (nodes.length) place(0, 0);
  return { nodes, width: Math.max(cursor, 84) };
}

function treeSVG(tree, ev) {
  const { info } = last, DY = 82, PX = 44, PY = 26;
  const maxDepth = Math.max(0, ...tree.nodes.map(n => n.depth));
  const W = tree.width + 2 * PX, H = maxDepth * DY + 2 * PY + 30;
  const pos = n => [PX + n.x, PY + n.depth * DY];
  const bottom = n => (n.kind === "start" || n.kind === "assign" ? 33 : 11); // below the name
  const state = n => {
    if (n.born > ev) return "ghost";
    if (n.kind === "assign" || n.kind === "start") return n.undone !== undefined && n.undone <= ev ? "back" : "on";
    if (n.kind === "check" || n.kind === "kept") return "ok";
    return "bad";
  };
  const col = { ghost: "var(--muted)", back: "var(--muted)", on: "var(--accent)", ok: "var(--accent)", bad: "var(--bad)" };
  let edges = "", nodes = "", cur = null;
  for (const n of tree.nodes) {
    const st = state(n), c = col[st], [x, y] = pos(n), ghost = st === "ghost";
    const op = ghost ? 0.28 : st === "back" ? 0.6 : 1;
    const isCur = n.born === ev || n.undone === ev;
    if (isCur) cur = [x, y];
    if (n.parent >= 0) {
      const [px, py] = pos(tree.nodes[n.parent]);
      const p = tree.nodes[n.parent], top = n.kind === "reject" || n.kind === "fail" ? 9 : 15;
      edges += `<g opacity="${op}"><line x1="${px}" y1="${py + bottom(p)}" x2="${x}" y2="${y - top}" stroke="${c}" stroke-width="${st === "on" || st === "ok" ? 2.4 : 1.3}" ${st === "back" ? 'stroke-dasharray="4 3"' : ""}/>`;
      if (n.pred && (n.kind !== "reject" || isCur)) {
        const lx = (px + x) / 2, ly = (py + bottom(p) + y - top) / 2;
        edges += `<text x="${lx + (x >= px ? 4 : -4)}" y="${ly + 3}" text-anchor="${x >= px ? "start" : "end"}" font-size="9.5" font-style="italic" fill="${c}" paint-order="stroke" stroke="var(--bg)" stroke-width="3">${escHtml((n.rev ? "← " : "") + clip(short(n.pred), 14))}</text>`;
      }
      edges += "</g>";
    }
    const tip = `<title>${escHtml(short(n.label) + (n.pred ? ` via ${short(n.pred)}` : "") + (n.why ? ` — ${n.why}` : ""))}</title>`;
    nodes += `<g opacity="${op}">${tip}`;
    if (isCur) nodes += `<circle cx="${x}" cy="${y}" r="${n.kind === "reject" || n.kind === "fail" ? 13 : 21}" fill="none" stroke="var(--node)" stroke-width="3"/>`;
    if (n.kind === "start" || n.kind === "assign") {
      nodes += `<circle cx="${x}" cy="${y}" r="15" fill="${ghost || st === "back" ? "var(--surface)" : "var(--accent-soft)"}" stroke="${c}" stroke-width="${n.kind === "start" ? 3 : 2}"/>
        <text x="${x}" y="${y + 4}" text-anchor="middle" font-size="10" font-style="italic" fill="var(--fg)">${escHtml(clip(info.slots[n.slot] || "", 5))}</text>
        <text x="${x}" y="${y + 28}" text-anchor="middle" font-size="9.5" font-weight="600" fill="${c}" paint-order="stroke" stroke="var(--bg)" stroke-width="3">${escHtml(clip(short(n.label), 13))}</text>`;
    } else if (n.kind === "reject" || n.kind === "fail") {
      nodes += `<circle cx="${x}" cy="${y}" r="8" fill="var(--surface)" stroke="${c}" stroke-width="1.5"/>
        <text x="${x}" y="${y + 3.5}" text-anchor="middle" font-size="10" fill="${c}">×</text>
        ${n.kind === "fail" || isCur ? `<text x="${x}" y="${y + 22}" text-anchor="middle" font-size="9" fill="${c}" paint-order="stroke" stroke="var(--bg)" stroke-width="3">${escHtml(clip(n.kind === "reject" ? short(n.label) : n.label, 14))}</text>` : ""}`;
    } else if (n.kind === "check") {
      nodes += `<circle cx="${x}" cy="${y}" r="10" fill="var(--accent-soft)" stroke="${c}" stroke-width="1.5"/>
        <text x="${x}" y="${y + 4}" text-anchor="middle" font-size="11" fill="${c}">✓</text>`;
    } else {
      const w = Math.max(44, n.label.length * 6.2 + 12);
      nodes += `<rect x="${x - w / 2}" y="${y - 11}" width="${w}" height="22" rx="11" fill="${n.kind === "kept" ? "var(--accent)" : "var(--bad-soft)"}" stroke="${c}"/>
        <text x="${x}" y="${y + 4}" text-anchor="middle" font-size="10.5" font-weight="600" fill="${n.kind === "kept" ? "var(--accent-fg)" : c}">${escHtml(n.label)}</text>`;
    }
    nodes += "</g>";
  }
  return { svg: `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Search tree">${edges}${nodes}</svg>`, cur };
}

function drawAnim() {
  if (!last) return;
  const seg = anim.segs[anim.seg];
  if (!seg) {
    $("anim-template").innerHTML = templateSVG(last.info);
    $("a-log").textContent = "No search was recorded because the run tried no start node.";
    $("a-tree").innerHTML = ""; $("a-svgtree").innerHTML = ""; $("a-pos").textContent = ""; return;
  }
  const rp = replay(seg, anim.ev);
  if (anim.treeSeg !== anim.seg) { anim.tree = buildTree(seg); anim.treeSeg = anim.seg; }
  const tv = treeSVG(anim.tree, anim.ev), box = $("a-svgtree");
  box.innerHTML = tv.svg;
  if (tv.cur) { box.scrollLeft = Math.max(0, tv.cur[0] - box.clientWidth / 2); box.scrollTop = Math.max(0, tv.cur[1] - box.clientHeight / 2); }
  $("anim-template").innerHTML = templateSVG(last.info, rp);
  const [ph, txt] = eventText(seg[anim.ev]);
  $("a-log").innerHTML = `<span class="phase${/not kept|budget|no edge|skipped|Backtrack/.test(txt) ? " bad" : ""}">${ph}</span> ${escHtml(txt)}`;
  $("a-pos").textContent = `start node ${anim.seg + 1} of ${anim.segs.length} · event ${anim.ev + 1} of ${seg.length}`;
  const col = { on: "var(--accent)", ok: "var(--accent)", bad: "var(--bad)", off: "var(--muted)" };
  $("a-tree").innerHTML = `<div style="padding:8px 10px;font-size:13px;line-height:1.5;min-width:max-content">${rp.rows.map(r =>
    `<div style="padding-left:${r.depth * 18}px;color:${col[r.cls]};${r.cls === "off" ? "opacity:.7;" : ""}${r.cur ? "background:var(--accent-soft);border-radius:4px;" : ""}"${r.cur ? ' data-cur="1"' : ""}>
      ${r.depth ? "└ " : ""}${r.pred ? `${r.rev ? "← " : ""}<i>${escHtml(short(r.pred))}</i> ${r.rev ? "— " : "→ "}` : ""}<b style="font-weight:${r.cls === "ok" || r.cls === "on" ? 600 : 400}">${escHtml(short(r.label))}</b>
      <span style="font-size:12px"> ${escHtml(r.note || "")}</span></div>`).join("")}</div>`;
  const cur = $("a-tree").querySelector("[data-cur]");
  if (cur) { const box = $("a-tree"); const top = cur.offsetTop - box.clientHeight / 2; box.scrollTop = Math.max(0, top); }
}

function stepAnim(d) {
  const seg = anim.segs[anim.seg]; if (!seg) return false;
  if (d > 0) {
    if (anim.ev < seg.length - 1) anim.ev++;
    else if (anim.seg < anim.segs.length - 1) { anim.seg++; anim.ev = 0; }
    else return false;
  } else {
    if (anim.ev > 0) anim.ev--;
    else if (anim.seg > 0) { anim.seg--; anim.ev = anim.segs[anim.seg].length - 1; }
  }
  drawAnim(); return true;
}
function stopPlay() { clearInterval(anim.timer); anim.timer = null; $("a-play").textContent = "Play"; }
function startPlay() {
  stopPlay(); $("a-play").textContent = "Pause";
  anim.timer = setInterval(() => { if (!stepAnim(1)) stopPlay(); }, +$("a-speed").value);
}

// ---------- wiring ----------
function init() {
  $("presets").innerHTML = PRESETS.map(([n, t]) => `<button class="btn small" data-t="${escHtml(t)}">${n}</button>`).join("");
  $("presets").addEventListener("click", e => { const b = e.target.closest("[data-t]"); if (b) { $("template").value = b.dataset.t; drawTemplateBox(); } });
  $("template").addEventListener("input", () => drawTemplateBox());
  $("num").addEventListener("input", () => { $("num-v").textContent = $("num").value; });
  $("graph").addEventListener("change", () => { $("graph-note").textContent = GRAPHS[$("graph").value].note; });
  $("graph-note").textContent = GRAPHS.dbpedia.note;
  $("run").addEventListener("click", run);
  $("a-play").addEventListener("click", () => (anim.timer ? stopPlay() : startPlay()));
  $("a-next").addEventListener("click", () => { stopPlay(); stepAnim(1); });
  $("a-prev").addEventListener("click", () => { stopPlay(); stepAnim(-1); });
  $("a-skip").addEventListener("click", () => { stopPlay(); if (anim.seg < anim.segs.length - 1) { anim.seg++; anim.ev = 0; drawAnim(); } });
  $("a-first").addEventListener("click", () => { stopPlay(); anim.seg = 0; anim.ev = 0; drawAnim(); });
  $("a-speed").addEventListener("change", () => { if (anim.timer) startPlay(); });
  $("download").addEventListener("click", () => {
    const { opts, res, graph } = last;
    const data = { graph: GRAPHS[graph].native, options: opts, command: cliCommand(opts, graph),
      queries: res.queries.map(q => ({ query: "SELECT * WHERE { " + q.tp.map(t => t.join(" ")).join(" . ") + " }", triples: q.tp, y: q.y })) };
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
    a.download = "bgpgen-demo-workload.json"; a.click(); URL.revokeObjectURL(a.href);
  });
  $("copy-bib").addEventListener("click", () => navigator.clipboard && navigator.clipboard.writeText($("bibtex").textContent));
  $("theme").addEventListener("click", () => {
    const r = document.documentElement, dark = r.dataset.theme ? r.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    r.dataset.theme = dark ? "light" : "dark";
  });

  createBgpgen().then(m => { M = m; drawTemplateBox(); return run(); })
    .catch(e => { $("run").textContent = "Engine failed to load"; $("stop").textContent = String(e); });
}
init();
