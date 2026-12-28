# draco

Pure-Blood, zero-FFI, zero-`unsafe` **Draco v2.2** triangular mesh decoder (`namespace draco`, `caps: []`, zero dependencies outside `std`).

## Features (`v0.1.0`)

- **Header & entropy coding** (`bitstream.blood`, `rans.blood`): Draco v2.2 11-byte header parser (rejects metadata flag `0x8000` and non-triangular point clouds), bounded iterative LEB128 varints, zig-zag decoding, LSB-first raw bit reader, `RAnsBitDecoder`, and `TAGGED` / `RAW` rANS symbol decoders (`mbl` `1..=18`).
- **Connectivity & traversals** (`connectivity.blood`): `SEQUENTIAL` (`method = 0` compressed delta and `method = 1` uncompressed `u8`/`u16`/varint/`u32` indices), `EDGEBREAKER` (`STANDARD` and 6-context `VALENCE` with topology split events, start-face decoding, `O(V)` isolated-vertex swap compaction, attribute seam corner tables, and `point -> attribute` mapping), plus `DEPTH_FIRST` and 3-bucket `PREDICTION_DEGREE` traversals.
- **Attributes, prediction & transforms** (`attributes.blood`): `GENERIC` (raw bytes), `INTEGER` (`i8..u32`), `QUANTIZATION` (`f32` dequantization, `qbits 1..=30`), and `NORMALS` (octahedral `f32`, `qbits 2..=30`), with `DIFFERENCE`, `PARALLELOGRAM`, `CONSTRAINED_MULTI_PARALLELOGRAM` (`kMax=4`), `TEX_COORDS_PORTABLE` (matching upstream `google/draco` fallback quirk), `GEOMETRIC_NORMAL`, `DELTA`, `WRAP`, and `OCTAHEDRON_CANONICALIZED` (positive corrections, skipping zig-zag).
- **DoS hardening** (`WorkingBudget`): strict working-memory budgets across `CornerTable`, `VALENCE`, seam tables, `AttrCornerTable` (`num_new_vertices <= max_points`), rANS tables (`TAGGED` alphabet cap), uncompressed attributes, portable arrays, and auxiliary flag/orientation buffers.

## Verification (`v0.1.0`)

- `blood check`: 0 errors | `blood lint` (`{"lexicon": true}`): 0 findings | `blood test`: **16 / 16 PASS** (hermetic positive, negative, DoS, and byte-by-byte truncation tests).
- Differential oracle vs unmodified C++ `google/draco@1.5.7`: **`370 / 370` exact byte-for-byte PASS, `0` FAIL** across all **18** Khronos `glTF-Sample-Assets` `KHR_draco_mesh_compression` models (including `ABeautifulGame.glb`, `28,095,064` decoded bytes, `681,014` faces, `521,460` points, `1,304` attributes; `STANDARD: 290`, `VALENCE: 78`, `SEQUENTIAL: 2`, `207` with topology splits).
- Mutation fuzz (`1,500` mutated real `.drc` blobs, fresh seed): `ok = 654`, `clean_err = 846`, **`real_crashes = 0`, `timeouts = 0`**.

## Scope

- Supports Draco v2.2 `TRIANGULAR_MESH` streams without metadata (`flags == 0`).
- Out of scope: point clouds, metadata streams (`0x8000`), `TRAV_PREDICTIVE`, `PRED_MULTI_PARALLELOGRAM` (`2`), `PRED_TEX_COORDS_DEPRECATED` (`3`), `XFORM_OCTAHEDRON_LEGACY` (`2`), and encoding.

## License

MIT
