// Checks that the WebAssembly build gives the same workloads as the native tool: for every
// graph of the demo, template and option setting, the same queries in the same order with
// the same cardinalities. Exit code 1 on any difference.
//
//   node cpp/wasm/compare_native.cjs [path/to/native/bgpgen]     (default: build/bgpgen)
const fs = require("fs"), os = require("os"), path = require("path"), zlib = require("zlib");
const { execFileSync } = require("child_process");

const repo = path.resolve(__dirname, "../..");
const native = path.resolve(process.argv[2] || path.join(repo, "build/bgpgen"));
const createBgpgen = require(path.join(repo, "docs/wasm/bgpgen.js"));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "bgpgen-cmp-"));

const graphs = ["dbpedia-sample.nt.gz", "university.nt", "library.nt"];
const templates = {
  path: "?x B ?y, ?y B ?z", star: "?s B ?a, ?s B ?b, ?s B ?c",
  triangle: "?x B ?y, ?y B ?z, ?z B ?x", tree: "?a B ?b, ?b B ?c, ?b B ?d, ?d B ?e",
};
const paper = ["--seed-groups", "--skip-known", "--max-known", "1", "--per-seed", "auto", "--retire-seeds"];
const settings = [
  { name: "paper", o: { seedGroups: true, skipKnown: true, cardBuckets: 0 }, cli: paper },
  { name: "plain", o: { seedGroups: false, skipKnown: false, cardBuckets: 0 }, cli: [] },
  { name: "buckets", o: { seedGroups: true, skipKnown: true, cardBuckets: 4 }, cli: [...paper, "--card-buckets", "4", "--card-max", "1e4"] },
];

(async () => {
  const M = await createBgpgen();
  let bad = 0;
  for (const g of graphs) {
    let text = fs.readFileSync(path.join(repo, "docs/data", g));
    if (g.endsWith(".gz")) text = zlib.gunzipSync(text);
    const nt = path.join(tmp, g.replace(/\.gz$/, ""));
    fs.writeFileSync(nt, text);
    const info = JSON.parse(M.loadGraph(text.toString("utf8")));
    console.log(`${g}: ${info.triples} triples, ${info.predicates.length} predicates`);
    for (const [tn, t] of Object.entries(templates)) for (const st of settings) {
      const res = JSON.parse(M.runWorkload({ template: t, num: 200, seed: 42, novelty: 1, attemptBudget: 100,
        cardMax: 1e4, traceLimit: 0, ...st.o }));
      const out = fs.mkdtempSync(path.join(tmp, "out-"));
      execFileSync(native, ["--data", nt, "--shape", "complex", "--template", t, "--num", "200", "--seed", "42",
        "--novelty", "1", "--attempt-budget", "100", "-j", "1", "--dataset", "x", "--output-dir", out, ...st.cli], { stdio: "pipe" });
      const nat = JSON.parse(fs.readFileSync(path.join(out, fs.readdirSync(out)[0]), "utf8"));
      const wq = (res.queries || []).map(q => "SELECT * WHERE { " + q.tp.map(x => x.join(" ")).join(" . ") + " } " + q.y);
      const nq = nat.map(q => q.query + " " + q.y);
      const same = !res.error && wq.length === nq.length && wq.every((q, i) => q === nq[i]);
      if (!same) bad++;
      console.log(`  ${tn.padEnd(8)} ${st.name.padEnd(7)} wasm ${String(wq.length).padStart(3)}  native ${String(nq.length).padStart(3)}  ${same ? "same" : "DIFFERENT"}`);
    }
  }
  fs.rmSync(tmp, { recursive: true, force: true });
  if (bad) { console.error(`${bad} differences`); process.exit(1); }
})();
