// WebAssembly entry points for the browser demo in docs/. Built by cpp/wasm/build.sh
// with Emscripten; not part of the CMake build. One thread, the graph is passed in as a
// string, every result comes back as a JSON string.

#include "bgpgen/cardinality.hpp"
#include "bgpgen/graph.hpp"
#include "bgpgen/nt_parser.hpp"
#include "bgpgen/query.hpp"
#include "bgpgen/subject_index.hpp"
#include "bgpgen/template.hpp"
#include "bgpgen/term_table.hpp"
#include "bgpgen/trace.hpp"
#include "bgpgen/workload.hpp"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <chrono>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace bgpgen;
using emscripten::val;

namespace {

struct Graph {
  TermTable terms;
  TripleStore store;
  SubjectIndex fwd, rev;
};
std::unique_ptr<Graph> g;

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string esc(std::string_view s) {
  std::string out = "\"";
  for (char c : s) {
    switch (c) {
    case '"': out += "\\\""; break;
    case '\\': out += "\\\\"; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    default:
      if (static_cast<unsigned char>(c) < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof buf, "\\u%04x", c);
        out += buf;
      } else {
        out += c;
      }
    }
  }
  return out + "\"";
}

std::string error_json(const std::string& what) { return "{\"error\":" + esc(what) + "}"; }

const char* bind_name(Bind b) { return b == Bind::Var ? "var" : b == Bind::Bound ? "bound" : "prob"; }

} // namespace

/// Parses N-Triples text and builds the indexes. Replaces the graph loaded before.
std::string load_graph(const std::string& nt) {
  try {
    auto t0 = std::chrono::steady_clock::now();
    auto ng = std::make_unique<Graph>();
    std::vector<Triple> triples = parse_nt_buffer(nt.data(), nt.size(), ng->terms, 0, 1);
    std::vector<Triple>* sets[] = {&triples};
    ng->terms.freeze(sets);
    ng->store.build(std::move(triples), 1);
    ng->fwd.build(ng->store, ng->terms.bnode_base());
    ng->rev.build(ng->store, ng->terms.bnode_base(), /*reverse=*/true);
    g = std::move(ng);
    std::string out = "{\"triples\":" + std::to_string(g->store.triple_count()) +
                      ",\"terms\":" + std::to_string(g->terms.size()) +
                      ",\"iris\":" + std::to_string(g->terms.iri_count()) + ",\"predicates\":[";
    for (PredIndex p = 0; p < g->store.predicate_count(); ++p) {
      if (p) out += ',';
      out += "[" + esc(g->terms.lexical(g->store.pred_term(p))) + "," +
             std::to_string(g->store.triples_with(p)) + "]";
    }
    return out + "],\"ms\":" + std::to_string(ms_since(t0)) + "}";
  } catch (const std::exception& e) {
    return error_json(e.what());
  }
}

/// The compiled template as the sampler uses it: slots, triples, search steps.
std::string template_info(const std::string& shape) {
  try {
    CompiledTemplate t = parse_template(shape);
    reorder_checks_early(t); // as sample_template_workload does by default
    std::string out = "{\"root\":" + std::to_string(t.root_slot) + ",\"slots\":[";
    for (size_t i = 0; i < t.slot_names.size(); ++i) out += (i ? "," : "") + esc(t.slot_names[i]);
    out += "],\"triples\":[";
    for (size_t i = 0; i < t.triples.size(); ++i) {
      const TemplateTriple& tt = t.triples[i];
      out += std::string(i ? "," : "") + "{\"s\":" + std::to_string(tt.s_slot) +
             ",\"o\":" + std::to_string(tt.o_slot) + ",\"sb\":\"" + bind_name(tt.s_bind) +
             "\",\"ob\":\"" + bind_name(tt.o_bind) + "\",\"pb\":\"" + bind_name(tt.p_bind) + "\"}";
    }
    out += "],\"steps\":[";
    for (size_t i = 0; i < t.steps.size(); ++i) {
      const Step& st = t.steps[i];
      const char* dir = st.dir == Step::Dir::Fwd ? "fwd" : st.dir == Step::Dir::Rev ? "rev" : "check";
      out += std::string(i ? "," : "") + "{\"edge\":" + std::to_string(st.edge) + ",\"dir\":\"" +
             dir + "\",\"slot\":" + std::to_string(st.new_slot) + "}";
    }
    return out + "]}";
  } catch (const std::exception& e) {
    return error_json(e.what());
  }
}

/// Samples a workload for a template. `o` holds: template, num, seed, seedGroups,
/// skipKnown, cardBuckets, cardMax, novelty, attemptBudget, traceLimit (0 = no trace).
std::string run_workload(val o) {
  if (!g) return error_json("no graph loaded");
  try {
    WorkloadOptions w;
    const std::string shape = o["template"].as<std::string>();
    w.num = o["num"].as<unsigned>();
    w.seed = static_cast<uint64_t>(o["seed"].as<double>());
    w.seed_groups = o["seedGroups"].as<bool>();
    w.novelty = o["novelty"].as<double>();
    w.pred_first = w.novelty != 0.0;
    w.attempt_budget = static_cast<uint64_t>(o["attemptBudget"].as<double>());
    if (o["skipKnown"].as<bool>()) { // the setting of the paper
      w.skip_known = true;
      w.max_known = 1;
      w.per_seed = 0;
      w.retire_seeds = true;
    }
    w.card_buckets = o["cardBuckets"].as<unsigned>();
    w.card_max = o["cardMax"].as<double>();
    if (w.card_buckets) w.pred_first = true; // as the CLI: implies --pred-first

    std::vector<TraceEvent> events;
    const size_t limit = o["traceLimit"].as<unsigned>();
    if (limit) {
      events.reserve(limit);
      trace_sink = &events;
      trace_limit = limit;
    }
    SampleReport rep;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<Query> qs;
    try {
      qs = sample_template_workload(g->store, g->fwd, g->rev, g->terms, shape, w, &rep);
    } catch (...) {
      trace_sink = nullptr;
      throw;
    }
    trace_sink = nullptr;
    const double sample_ms = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    if (!w.card_buckets) count_cardinalities(g->store, g->fwd, g->rev, qs, {50'000'000, 1});
    const double count_ms = ms_since(t0);

    std::string out = "{\"sampleMs\":" + std::to_string(sample_ms) +
                      ",\"countMs\":" + std::to_string(count_ms) + ",\"queries\":[";
    for (size_t i = 0; i < qs.size(); ++i) {
      const Query& q = qs[i];
      out += std::string(i ? "," : "") + "{\"y\":" + std::to_string(q.y) + ",\"root\":" +
             esc(i < rep.roots.size() ? term_token(g->terms, rep.roots[i]) : "") + ",\"tp\":[";
      for (size_t k = 0; k < q.patterns.size(); ++k) {
        const TriplePattern& tp = q.patterns[k];
        out += std::string(k ? "," : "") + "[" + esc(q_token(q, g->terms, tp.s)) + "," +
               esc(q_token(q, g->terms, tp.p)) + "," + esc(q_token(q, g->terms, tp.o)) + "]";
      }
      out += "]}";
    }
    out += "],\"report\":{\"attempts\":" + std::to_string(rep.attempts) +
           ",\"failed\":" + std::to_string(rep.failed_matches) +
           ",\"gaveUp\":" + std::to_string(rep.gave_up) +
           ",\"knownOnly\":" + std::to_string(rep.known_only) +
           ",\"duplicates\":" + std::to_string(rep.duplicates_skipped) +
           ",\"passes\":" + std::to_string(rep.reshuffles + 1) +
           ",\"expansions\":" + std::to_string(rep.expansions) +
           ",\"startCandidates\":" + std::to_string(rep.start_candidates) +
           ",\"autoPruned\":" + (rep.auto_pruned ? "true" : "false") +
           ",\"droppedFull\":" + std::to_string(rep.dropped_full) +
           ",\"droppedOutside\":" + std::to_string(rep.dropped_outside) +
           ",\"stop\":" + esc(rep.stop_reason) + ",\"bucketFill\":[";
    for (size_t i = 0; i < rep.bucket_fill.size(); ++i)
      out += (i ? "," : "") + std::to_string(rep.bucket_fill[i]);
    out += "]}";

    if (limit) {
      // Terms of the trace once, events refer to them by position.
      std::unordered_map<TermId, size_t> pos;
      std::string terms = "[";
      auto ref = [&](TermId t) -> std::string {
        if (t == kInvalidTerm) return "-1";
        auto [it, fresh] = pos.try_emplace(t, pos.size());
        if (fresh) terms += (it->second ? "," : "") + esc(term_token(g->terms, t));
        return std::to_string(it->second);
      };
      std::string ev = "[";
      for (size_t i = 0; i < events.size(); ++i) {
        const TraceEvent& e = events[i];
        const bool raw = e.kind == TraceEvent::Kept || e.kind == TraceEvent::Dropped;
        ev += std::string(i ? "," : "") + "[" + std::to_string(e.kind) + "," +
              std::to_string(e.step) + "," + std::to_string(e.slot) + "," +
              std::to_string(e.reason) + "," +
              (raw ? std::to_string(static_cast<int64_t>(e.node == kInvalidTerm ? -1 : e.node)) : ref(e.node)) + "," +
              (raw ? std::to_string(static_cast<int64_t>(e.pred == kInvalidTerm ? -1 : e.pred)) : ref(e.pred)) + "," +
              ref(e.other) + "]";
      }
      out += ",\"trace\":{\"terms\":" + terms + "],\"events\":" + ev + "],\"full\":" +
             (events.size() >= limit ? "true" : "false") + "}";
    }
    return out + "}";
  } catch (const std::exception& e) {
    trace_sink = nullptr;
    return error_json(e.what());
  }
}

EMSCRIPTEN_BINDINGS(bgpgen) {
  emscripten::function("loadGraph", &load_graph);
  emscripten::function("templateInfo", &template_info);
  emscripten::function("runWorkload", &run_workload);
}
