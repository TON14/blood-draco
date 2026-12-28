# draco

[![CI](https://github.com/TON14/blood-draco/actions/workflows/ci.yml/badge.svg)](https://github.com/TON14/blood-draco/actions/workflows/ci.yml)
[![Conformance](https://github.com/TON14/blood-draco/actions/workflows/conformance.yml/badge.svg)](https://github.com/TON14/blood-draco/actions/workflows/conformance.yml)

Pure-Blood, zero-FFI, zero-`unsafe` **Draco v2.2** triangular mesh decoder (`namespace draco`, `caps: []`, zero dependencies outside `std`).

## Features (`v0.1.0`)

- **Header & entropy coding** (`bitstream.blood`, `rans.blood`): Draco v2.2 11-byte header parser (rejects metadata flag `0x8000` and non-triangular point clouds), bounded iterative LEB128 varints, zig-zag decoding, LSB-first raw bit reader, `RAnsBitDecoder`, and `TAGGED` / `RAW` rANS symbol decoders (`mbl` `1..=18`).
- **Connectivity & traversals** (`connectivity.blood`): `SEQUENTIAL` (`method = 0` compressed delta and `method = 1` uncompressed `u8`/`u16`/varint/`u32` indices), `EDGEBREAKER` (`STANDARD` and 6-context `VALENCE` with topology split events, start-face decoding, `O(V)` isolated-vertex swap compaction, attribute seam corner tables, and `point -> attribute` mapping), plus `DEPTH_FIRST` and 3-bucket `PREDICTION_DEGREE` traversals.
- **Attributes, prediction & transforms** (`attributes.blood`): `GENERIC` (raw bytes), `INTEGER` (`i8..u32`), `QUANTIZATION` (`f32` dequantization, `qbits 1..=30`), and `NORMALS` (octahedral `f32`, `qbits 2..=30`), with `DIFFERENCE`, `PARALLELOGRAM`, `CONSTRAINED_MULTI_PARALLELOGRAM` (`kMax=4`), `TEX_COORDS_PORTABLE` (matching upstream `google/draco` fallback quirk), `GEOMETRIC_NORMAL`, `DELTA`, `WRAP`, and `OCTAHEDRON_CANONICALIZED` (positive corrections, skipping zig-zag).
- **DoS hardening** (`WorkingBudget`): strict working-memory budgets across `CornerTable`, `VALENCE`, seam tables, `AttrCornerTable` (`num_new_vertices <= max_points`), rANS tables (`TAGGED` alphabet cap), uncompressed attributes, portable arrays, and auxiliary flag/orientation buffers.

## Verification

- **CI (`ci.yml`, every push/PR to `main`)**: pins `blood v0.0.25` (SHA256-verified) and runs `blood check` (0 errors), `blood lint` (0 findings, default rules), `blood test` (**16 / 16 PASS** — hermetic positive, negative, DoS, and byte-by-byte truncation tests), and a `wasm32-unknown-unknown --emit cdylib --release --opt z` smoke build (`140,124` bytes raw, `49,564` bytes gzip `-9`, **0 imports** verified by `conformance/check_wasm_imports.py`).
- **Differential Conformance (`conformance.yml`, `workflow_dispatch`, `v*` tags, weekly Mon 04:00 UTC)**: compares the live `draco` decoder compiled as `draco_oracle_cli` against unmodified C++ `google/draco@1.5.7` across all **18** Khronos `glTF-Sample-Assets` `KHR_draco_mesh_compression` models pinned in [conformance/pinned-commits.json](conformance/pinned-commits.json):
  - **`370 / 370` exact byte-for-byte PASS, `0` FAIL, `0` false accepts** (`296` unique SHA-256 blobs; `28,095,064` decoded DRC0 bytes, `681,014` faces, `521,460` points, `1,304` attributes).
  - Historical `v0.1.0` telemetry and fuzzing (not re-run in default CI): `STANDARD: 290`, `VALENCE: 78`, `SEQUENTIAL: 2`, `207` with topology splits; mutation fuzz (`1,500` mutated `.drc` blobs): `ok = 654`, `clean_err = 846`, `real_crashes = 0`, `timeouts = 0`.

Why both workflows exist: fast PR CI guarantees zero regressions in types, lints, unit/DoS tests, and zero-import WASM portability without mutating the repository root; the heavier conformance workflow fetches pinned upstream repos via sparse checkout and verifies exact byte-for-byte parity with the reference C++ implementation (attaching `conformance-report.json` to tagged releases). `draco_oracle` compiles with `-ffp-contract=off` for deterministic non-contracted IEEE-754 rounding across `amd64v3`/ARM64 runners, matching `blood-draco`.

## Reproducing Locally

```sh
# Fast local checks (Blood v0.0.25)
blood check && blood lint && blood test
python3 conformance/run.py --wasm-smoke-out /tmp/draco_smoke.wasm

# Full differential conformance against pinned google/draco@1.5.7 + 18 Khronos models
python3 conformance/run.py --fetch
```

Requires `blood` (`v0.0.25`), `python3`, `git`, `cmake`, and `g++` (optional `ninja`). For offline runs, pass `--oracle-bin <path>` (or `--draco-dir <path>`) and `--models-dir <path>`.

## Scope & Limitations

- Supports Draco v2.2 `TRIANGULAR_MESH` streams without metadata (`flags == 0`).
- Out of scope: point clouds, metadata streams (`0x8000`), `TRAV_PREDICTIVE`, `PRED_MULTI_PARALLELOGRAM` (`2`), `PRED_TEX_COORDS_DEPRECATED` (`3`), `XFORM_OCTAHEDRON_LEGACY` (`2`), and encoding.
- `draco_telemetry` breakdown reporting is optional (`--telemetry-bin`) and not built by `conformance/run.py`.
- `conformance/run.py` compiles against pinned commits; upstream advances require updating `conformance/pinned-commits.json`.

## License

MIT
