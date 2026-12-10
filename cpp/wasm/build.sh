#!/usr/bin/env bash
# Builds the engine as WebAssembly for the demo page: docs/wasm/bgpgen.{js,wasm}.
# Needs Emscripten (em++ on the PATH). The native CMake build is not touched.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cpp="$here/.."
out="$cpp/../docs/wasm"
mkdir -p "$out"

em++ -std=c++20 -O3 -DBGPGEN_TRACE -fwasm-exceptions \
  -I"$cpp/include" \
  "$cpp"/src/*.cpp "$here/bgpgen_wasm.cpp" \
  -lembind \
  -sMODULARIZE=1 -sEXPORT_NAME=createBgpgen \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=32MB \
  -sENVIRONMENT=web,worker,node \
  -o "$out/bgpgen.js"

ls -l "$out"
