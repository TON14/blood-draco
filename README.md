# draco

[![CI](https://github.com/TON14/blood-draco/actions/workflows/ci.yml/badge.svg)](https://github.com/TON14/blood-draco/actions/workflows/ci.yml)
[![Conformance](https://github.com/TON14/blood-draco/actions/workflows/conformance.yml/badge.svg)](https://github.com/TON14/blood-draco/actions/workflows/conformance.yml)
[![Benchmarks](https://github.com/TON14/blood-draco/actions/workflows/benchmarks.yml/badge.svg)](https://github.com/TON14/blood-draco/actions/workflows/benchmarks.yml)

Pure-Blood, zero-FFI, zero-`unsafe` **Draco v2.2** triangular mesh decoder (`namespace draco`, `caps: []`, `0` WASM imports, zero runtime dependencies outside `std`).

## Blood Language Features Demonstrated

- **Strict memory-safety & DoS budgets (`WorkingBudget`)** — [`types.blood`](types.blood), [`connectivity.blood`](connectivity.blood), and [`rans.blood`](rans.blood) enforce exact working-memory caps across corner tables, seam tables, `AttrCornerTable`, rANS LUTs, and attribute arrays.
- **Explicit overflow control (`@overflow(wrap)`) & LUT entropy decoding** — [`rans.blood`](rans.blood) and [`bitstream.blood`](bitstream.blood) implement packed rANS lookup tables and bounded iterative LEB128 varints with zero undefined behavior.
- **Zero-allocation inner-loop verification (`@budget`)** — [`draco_tests.blood`](draco_tests.blood) and [`rans_tests.blood`](rans_tests.blood) verify allocation bounds and exact byte/integer edge cases.
- **Property-based testing (`pkg/verify`)** — [`draco_props_tests.blood`](draco_props_tests.blood) tests mutation/crash-freedom and invariants with `test_deps: [Dep { name: "verify", source: .Blood }]` while keeping the library `caps: []`.
- **Built-in benchmarking (`blood bench`)** — [`draco_bench.blood`](draco_bench.blood) measures Edgebreaker (`STANDARD`, `VALENCE`), `SEQUENTIAL`, and rANS (`RAW`, `TAGGED`) decoders with deterministic last-iteration checksums.
- **Strict static discipline** — [`blood-lint.json`](blood-lint.json) (`{"lexicon": true}`) passes with `0` findings and `0` library dead definitions (`blood lint --dead`).

## Features

- **Header & entropy coding** ([`bitstream.blood`](bitstream.blood), [`rans.blood`](rans.blood)): Draco v2.2 11-byte header parser (rejects metadata flag `0x8000` and non-triangular point clouds), bounded iterative LEB128 varints, zig-zag decoding, LSB-first raw bit reader, `RAnsBitDecoder`, and `TAGGED` / `RAW` rANS symbol decoders (`mbl` `1..=18`).
- **Connectivity & traversals** ([`connectivity.blood`](connectivity.blood)): `SEQUENTIAL` (sign-magnitude delta `method = 0` matching upstream `google/draco` `mesh_sequential_decoder.cc`, and uncompressed `method = 1`), `EDGEBREAKER` (`STANDARD` and 6-context `VALENCE` with topology splits, `O(V)` isolated-vertex swap compaction, attribute seam corner tables), plus `DEPTH_FIRST` and 3-bucket `PREDICTION_DEGREE` traversals.
- **Attributes, prediction & transforms** ([`attributes.blood`](attributes.blood)): `GENERIC`, `INTEGER` (`i8..u32`), `QUANTIZATION` (`f32`, `qbits 1..=30`), and `NORMALS` (octahedral `f32`, `qbits 2..=30`), with `DIFFERENCE`, `PARALLELOGRAM`, `CONSTRAINED_MULTI_PARALLELOGRAM`, `TEX_COORDS_PORTABLE`, `GEOMETRIC_NORMAL`, `DELTA`, `WRAP`, and `OCTAHEDRON_CANONICALIZED`.

## Verified Correctness

Differentially verified byte-for-byte against unmodified C++ `google/draco@1.5.7` (`-O3 -ffp-contract=off`):

| Suite | Result |
|---|---|
| `KhronosGroup/glTF-Sample-Assets` (all **18** Draco models, `296` unique `.drc` blobs, `27,974,308` decoded bytes) | **370 / 370 exact byte-for-byte** (`0` fail, `0` false accepts) |
| Mutation fuzzing (`conformance/run.py`, `1,500` mutated `.drc` blobs) | **1,500 / 1,500, `real_crashes = 0`, `timeouts = 0`** |
| `blood check`, `blood lint`, `blood lint --dead`, `blood test` & `--release` | **0 errors, 0 findings, 0 lib dead defs, 25 / 25 PASS** |
| WASM smoke `cdylib` (`wasm32-unknown-unknown --release --opt z`) | **0 imports, 159,295 B raw / 56,253 B gzip (`-9`)** |
| WASM bench `cdylib` (`wasm32-unknown-unknown --release --opt 3`) | **0 imports, 195,684 B raw / 69,101 B gzip (`-9`)** |

## Verified Performance

Warm in-process benchmark (`bench/run.py`, schema `blood-bench-v1`, 18 Khronos models / 296 unique `.drc` blobs / `27,974,308` decoded bytes, exact SHA-256 `e1750712b985e486...`) on 16-core Linux `x86_64` (`AMD Ryzen 7 8840HS`, Blood `0.0.25`):

| Target | Total (ms) | Throughput (MB/s) | Peak RSS (MiB) | Ratio vs C++ |
|---|---:|---:|---:|---:|
| C++ `google/draco@1.5.7` (`-O3 -ffp-contract=off`) | 166.9 | 167.61 | 67.2 | 1.000× |
| **Blood `draco` `--release`** | **188.4** | **148.48** | **52.9 (-21%)** | **1.129×** |
| **Blood `draco` WASM (Node/V8, `0` imports)** | **261.3** | **107.04** | — | 1.566× |

`blood bench` kernel speedups (packed rANS LUTs, pre-sized buffers, branch/bound reductions):

- `edgebreaker_standard`: **1.80×** (`571 MB/s`)
- `valence`: **1.39×**
- `sequential_quantized`: **1.79×**
- `rans_raw`: **1.55×**
- `rans_tagged`: **2.28×** (`1559 MB/s`, `-63%` instructions)

## Reproduce Locally

```sh
blood check && blood lint && blood test && blood test --release
blood bench --samples 10
python3 conformance/run.py --fetch
python3 bench/run.py --fetch
```

Workflows: [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/conformance.yml`](.github/workflows/conformance.yml), [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml).

## Scope & Limitations

- Supports Draco v2.2 `TRIANGULAR_MESH` streams without metadata (`flags == 0`).
- Out of scope: point clouds, metadata streams (`0x8000`), `TRAV_PREDICTIVE`, `PRED_MULTI_PARALLELOGRAM` (`2`), `PRED_TEX_COORDS_DEPRECATED` (`3`), `XFORM_OCTAHEDRON_LEGACY` (`2`), and encoding.
- `draco_oracle` compiles with `-ffp-contract=off` for deterministic IEEE-754 rounding matching `blood-draco`.

## License

MIT
