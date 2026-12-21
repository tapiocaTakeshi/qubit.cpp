#!/usr/bin/env bash
# Build Qubit Fox for the browser. Requires emscripten (emcmake/emcc on PATH).
# Output: build-wasm/bin/qubit-wasm.mjs and qubit-wasm.wasm
set -euo pipefail
cd "$(dirname "$0")/../.."
emcmake cmake -B build-wasm -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_WASM_MEM64=OFF -DLLAMA_BUILD_HTML=OFF -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build build-wasm -j --target qubit-wasm
ls -la build-wasm/bin/qubit-wasm.*
