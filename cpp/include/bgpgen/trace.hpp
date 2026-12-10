#pragma once

// Search trace for the browser demo (docs/, built with Emscripten). Compiled in
// only with -DBGPGEN_TRACE; in every other build BGPGEN_TRACE_EV expands to
// nothing, so the native tool and the Python module are unchanged.

#ifdef BGPGEN_TRACE

#include "bgpgen/types.hpp"

#include <vector>

namespace bgpgen {

struct TraceEvent {
  enum Kind : uint8_t {
    Start,     // node = start node, slot = root slot
    Reject,    // node = candidate, pred = its predicate, reason says why
    Assign,    // slot gets node via pred
    Undo,      // slot is cleared again (backtrack)
    DeadEnd,   // node (already assigned) has no edges for the step
    CheckOk,   // closing edge node -> other exists, pred chosen
    CheckFail, // no closing edge node -> other
    GiveUp,    // attempt budget used up on this start node
    Known,     // the match gives a query already in the workload
    Dropped,   // counted, but its cardinality range is full or outside (reason 1 = outside)
    Kept       // new query; pred = its index in the output
  };
  enum Reason : uint8_t { None, Weight, Used, Degree };
  Kind kind;
  uint8_t step;
  uint8_t slot;
  uint8_t reason;
  TermId node;
  TermId pred;
  TermId other;
};

/// Events are appended while trace_sink is set and holds fewer than trace_limit.
inline std::vector<TraceEvent>* trace_sink = nullptr;
inline size_t trace_limit = 0;

} // namespace bgpgen

#define BGPGEN_TRACE_EV(...)                                                                  \
  do {                                                                                        \
    if (::bgpgen::trace_sink && ::bgpgen::trace_sink->size() < ::bgpgen::trace_limit)         \
      ::bgpgen::trace_sink->push_back(::bgpgen::TraceEvent{__VA_ARGS__});                     \
  } while (0)

#else

#define BGPGEN_TRACE_EV(...) \
  do {                       \
  } while (0)

#endif
