#!/usr/bin/env node
// Warm Node.js/V8 WASM throughput harness for zero-import blood-draco cdylib (--export-memory).
// Usage: node run_wasm_bench.mjs <module.wasm> <bundle.drcb> <warmup> <iters>
import fs from "node:fs";

const [, , wasmPath, bundlePath, warmupArg = "1", itersArg = "5"] = process.argv;
if (!wasmPath || !bundlePath) {
  console.error("usage: run_wasm_bench.mjs <module.wasm> <bundle.drcb> <warmup> <iters>");
  process.exit(2);
}
const isNonNegIntStr = (s) => /^\d+$/.test(s);
if (!isNonNegIntStr(warmupArg)) {
  console.error(`invalid warmup count: ${warmupArg} (expected non-negative integer)`);
  process.exit(2);
}
if (!isNonNegIntStr(itersArg) || Number(itersArg) < 1) {
  console.error(`invalid iters count: ${itersArg} (expected integer >= 1)`);
  process.exit(2);
}
const warmup = Number(warmupArg);
const iters = Number(itersArg);

const wasmBytes = fs.readFileSync(wasmPath);
const module = await WebAssembly.compile(wasmBytes);
const imports = WebAssembly.Module.imports(module);
if (imports.length !== 0) {
  console.error(`expected 0 WASM imports, got ${imports.length}`);
  process.exit(1);
}
// Instantiate with strictly empty import object.
const instance = await WebAssembly.instantiate(module, {});
const ex = instance.exports;
if (typeof ex.__wasm_call_ctors === "function") {
  ex.__wasm_call_ctors();
}
const decode = ex.draco_wasm_bench_decode;
const balloc = ex.blood_alloc;
const bfree = ex.blood_free;
const memory = ex.memory;
if (typeof decode !== "function" || typeof balloc !== "function" || typeof bfree !== "function" || !memory) {
  console.error("missing required WASM exports (draco_wasm_bench_decode, blood_alloc, blood_free, memory)");
  process.exit(1);
}

const raw = fs.readFileSync(bundlePath);
if (raw.length < 8 || raw.subarray(0, 4).toString("ascii") !== "DRCB") {
  console.error("invalid DRCB bundle");
  process.exit(1);
}
const count = raw.readUInt32LE(4);
const blobs = [];
let off = 8;
for (let i = 0; i < count; i++) {
  const blen = raw.readUInt32LE(off);
  off += 4;
  blobs.push(raw.subarray(off, off + blen));
  off += blen;
}
if (off !== raw.length) {
  console.error("DRCB bundle trailing bytes");
  process.exit(1);
}

// Pre-stage compressed input blobs in WASM linear memory (once, untimed).
const staged = [];
for (const blob of blobs) {
  const ptr = balloc(blob.length, 16) >>> 0;
  if (ptr === 0) {
    console.error("blood_alloc failed");
    process.exit(1);
  }
  new Uint8Array(memory.buffer, ptr, blob.length).set(blob);
  staged.push([ptr, blob.length]);
}

function runPass() {
  let total = 0n;
  for (let i = 0; i < staged.length; i++) {
    const [ptr, len] = staged[i];
    const sz = decode(ptr, len);
    if (sz < 0n) {
      console.error(`WASM decode failed on blob ${i}`);
      process.exit(1);
    }
    total += sz;
  }
  return total;
}

let expected = null;
for (let w = 0; w < warmup; w++) {
  expected = runPass();
}

const elapsedNs = [];
for (let t = 0; t < iters; t++) {
  const t0 = process.hrtime.bigint();
  const got = runPass();
  const t1 = process.hrtime.bigint();
  if (expected === null) {
    expected = got;
  } else if (got !== expected) {
    console.error(`decoded bytes mismatch: ${got} !== ${expected}`);
    process.exit(1);
  }
  elapsedNs.push(Number(t1 - t0));
}

for (const [ptr, len] of staged) {
  bfree(ptr, len);
}

console.log(JSON.stringify({
  node_version: process.version,
  blobs: staged.length,
  decoded_bytes: Number(expected),
  imports: imports.length,
  elapsed_ns: elapsedNs,
}));
