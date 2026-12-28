#!/usr/bin/env python3
"""Extract all KHR_draco_mesh_compression bufferViews, run draco_oracle (and
optionally draco_telemetry), emit corpus_manifest.json, and optionally compare a
Blood CLI against golden DRC0 dumps.

All paths are parameterized via CLI flags or environment variables so the script
runs cleanly both offline and in CI without hardcoded host directories.
"""
from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ENCODER_METHOD = {0: "SEQUENTIAL", 1: "EDGEBREAKER"}
TRAVERSAL_DECODER_TYPE = {0: "STANDARD", 1: "PREDICTIVE", 2: "VALENCE"}
ATTR_DECODER_TYPE = {0: "MESH_VERTEX_ATTRIBUTE", 1: "MESH_CORNER_ATTRIBUTE", -1: "LINEAR"}
MESH_TRAVERSAL_METHOD = {0: "DEPTH_FIRST", 1: "PREDICTION_DEGREE", -1: "LINEAR"}
SEQ_DECODER_TYPE = {0: "GENERIC", 1: "INTEGER", 2: "QUANTIZATION", 3: "NORMALS"}
PRED_SCHEME = {
    -99: "N/A_RAW_GENERIC",
    -2: "PREDICTION_NONE",
    -1: "PREDICTION_UNDEFINED",
    0: "PREDICTION_DIFFERENCE",
    1: "MESH_PREDICTION_PARALLELOGRAM",
    2: "MESH_PREDICTION_MULTI_PARALLELOGRAM",
    3: "MESH_PREDICTION_TEX_COORDS_DEPRECATED",
    4: "MESH_PREDICTION_CONSTRAINED_MULTI_PARALLELOGRAM",
    5: "MESH_PREDICTION_TEX_COORDS_PORTABLE",
    6: "MESH_PREDICTION_GEOMETRIC_NORMAL",
}
PRED_TRANSFORM = {
    -99: "N/A_RAW_GENERIC",
    -1: "NONE",
    0: "DELTA",
    1: "WRAP",
    2: "NORMAL_OCTAHEDRON",
    3: "NORMAL_OCTAHEDRON_CANONICALIZED",
}
ATT_TYPE = {0: "POSITION", 1: "NORMAL", 2: "COLOR", 3: "TEX_COORD", 4: "GENERIC"}
DATA_TYPE = {
    1: "DT_INT8", 2: "DT_UINT8", 3: "DT_INT16", 4: "DT_UINT16",
    5: "DT_INT32", 6: "DT_UINT32", 7: "DT_INT64", 8: "DT_UINT64",
    9: "DT_FLOAT32", 10: "DT_FLOAT64", 11: "DT_BOOL",
}
DATA_TYPE_LEN = {1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 6: 4, 7: 8, 8: 8, 9: 4, 10: 8, 11: 1}
SYM_SCHEME = {0: "TAGGED", 1: "RAW"}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def parse_drc0(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"DRC0":
        raise ValueError(f"Bad DRC0 header in {path}")
    version, num_faces, num_points, num_attrs = struct.unpack_from("<IIII", data, 4)
    if version != 1:
        raise ValueError(f"Unsupported DRC0 version {version} in {path}")
    off = 20
    idx_bytes = num_faces * 3 * 4
    if off + idx_bytes > len(data):
        raise ValueError(f"Truncated indices in {path}")
    indices = struct.unpack_from(f"<{num_faces * 3}I", data, off) if num_faces else ()
    for idx in indices:
        if idx >= num_points:
            raise ValueError(f"Index {idx} >= num_points {num_points} in {path}")
    off += idx_bytes
    attrs = []
    for ai in range(num_attrs):
        if off + 28 > len(data):
            raise ValueError(f"Truncated attr header {ai} in {path}")
        uid, at, dt, nc, norm, stride, blen = struct.unpack_from("<IIIIIII", data, off)
        off += 28
        if dt not in DATA_TYPE_LEN:
            raise ValueError(f"Unknown data_type {dt} in attr {ai} of {path}")
        if nc == 0:
            raise ValueError(f"Zero num_components in attr {ai} of {path}")
        expected_stride = nc * DATA_TYPE_LEN[dt]
        if stride != expected_stride or blen != num_points * stride or off + blen > len(data):
            raise ValueError(
                f"Bad attr {ai} layout in {path}: dt={dt} nc={nc} stride={stride} blen={blen}"
            )
        raw = data[off:off + blen]
        off += blen
        attrs.append({
            "unique_id": uid,
            "att_type": at,
            "data_type": dt,
            "num_components": nc,
            "normalized": norm,
            "byte_stride": stride,
            "byte_length": blen,
            "data": raw,
        })
    if off != len(data):
        raise ValueError(f"Trailing bytes in {path}: off={off} len={len(data)}")
    return {
        "num_faces": num_faces,
        "num_points": num_points,
        "indices": indices,
        "attrs": attrs,
        "byte_size": len(data),
    }


def load_gltf_and_buffers(p: Path, models_root: Path):
    if p.suffix.lower() == ".glb":
        data = p.read_bytes()
        if len(data) < 20 or data[:4] != b"glTF":
            raise ValueError(f"Invalid GLB header in {p}")
        version, glb_len = struct.unpack_from("<II", data, 4)
        if version != 2:
            raise ValueError(f"Unsupported GLB version {version} in {p}")
        if glb_len < 20 or glb_len != len(data):
            raise ValueError(f"GLB length mismatch in {p}: header={glb_len} actual={len(data)}")
        jlen, jtype = struct.unpack_from("<II", data, 12)
        if jtype != 0x4E4F534A:
            raise ValueError(f"Expected JSON chunk in {p}, got 0x{jtype:08x}")
        if 20 + jlen > glb_len:
            raise ValueError(f"Truncated JSON chunk in {p}: 20+{jlen} > {glb_len}")
        j = json.loads(data[20:20 + jlen].decode("utf-8"))
        bin_off = 20 + jlen
        bin_data = b""
        if bin_off < glb_len:
            if bin_off + 8 > glb_len:
                raise ValueError(f"Truncated BIN chunk header in {p}")
            blen, btype = struct.unpack_from("<II", data, bin_off)
            if bin_off + 8 + blen > glb_len:
                raise ValueError(f"Truncated BIN chunk payload in {p}: {bin_off + 8 + blen} > {glb_len}")
            if btype == 0x004E4942:
                bin_data = data[bin_off + 8:bin_off + 8 + blen]
        return j, [bin_data]
    text = p.read_text(encoding="utf-8")
    if "KHR_draco_mesh_compression" not in text:
        return None, None
    j = json.loads(text)
    root_resolved = models_root.resolve()
    bufs = []
    for b in j.get("buffers", []):
        uri = b.get("uri", "")
        if uri.startswith("data:"):
            bufs.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            if Path(uri).is_absolute():
                raise ValueError(f"Absolute buffer URI refused in {p}: {uri}")
            resolved = (p.parent / uri).resolve()
            if not resolved.is_relative_to(root_resolved):
                raise ValueError(f"Buffer URI escapes models_dir in {p}: {uri}")
            bufs.append(resolved.read_bytes())
    return j, bufs


def extract_blobs(models_dir: Path, blobs_dir: Path) -> tuple[list[dict], list[str], int]:
    if not models_dir.is_dir():
        raise FileNotFoundError(f"models directory not found: {models_dir}")
    blobs_dir.mkdir(parents=True, exist_ok=True)
    for old in blobs_dir.glob("*.drc"):
        old.unlink()

    entries: list[dict] = []
    models: set[str] = set()
    sha_first: dict[str, int] = {}
    idx = 0
    for p in sorted(models_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".gltf", ".glb"):
            continue
        j, bufs = load_gltf_and_buffers(p, models_dir)
        if j is None:
            continue
        bv_to_prims = collections.defaultdict(list)
        for mi, m in enumerate(j.get("meshes", [])):
            for pi, prim in enumerate(m.get("primitives", [])):
                ext = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
                if ext and "bufferView" in ext:
                    bv_to_prims[ext["bufferView"]].append({
                        "mesh": mi,
                        "primitive": pi,
                        "attributes": ext.get("attributes", {}),
                        "mode": prim.get("mode", 4),
                    })
        if not bv_to_prims:
            continue
        rel = str(p.relative_to(models_dir))
        model_name = rel.split(os.sep)[0]
        models.add(model_name)
        for bv_idx in sorted(bv_to_prims):
            bv = j["bufferViews"][bv_idx]
            off = bv.get("byteOffset", 0)
            ln = bv["byteLength"]
            blob = bufs[bv["buffer"]][off:off + ln]
            if blob[:5] != b"DRACO":
                raise RuntimeError(f"Non-DRACO magic in {rel} bv={bv_idx}: {blob[:8]!r}")
            sha = hashlib.sha256(blob).hexdigest()
            is_dup = sha in sha_first
            if not is_dup:
                sha_first[sha] = idx
            name = f"{idx:03d}_{slug(model_name)}_bv{bv_idx}.drc"
            (blobs_dir / name).write_bytes(blob)
            entries.append({
                "index": idx,
                "name": name,
                "model": model_name,
                "asset_path": rel,
                "buffer_view": bv_idx,
                "byte_length": ln,
                "sha256": sha,
                "duplicate_of_index": sha_first[sha] if is_dup else None,
                "prim_refs": bv_to_prims[bv_idx],
            })
            idx += 1
    return entries, sorted(models), len(sha_first)


def run_oracle_and_telemetry(
    entries: list[dict],
    blobs_dir: Path,
    golden_dir: Path,
    stats_dir: Path,
    oracle_bin: Path,
    telemetry_bin: Path | None,
) -> dict:
    if not oracle_bin.is_file():
        raise FileNotFoundError(f"draco_oracle binary not found: {oracle_bin}")
    if telemetry_bin is not None and not telemetry_bin.is_file():
        raise FileNotFoundError(f"draco_telemetry binary not found: {telemetry_bin}")

    golden_dir.mkdir(parents=True, exist_ok=True)
    for old in golden_dir.glob("*.bin"):
        old.unlink()
    if telemetry_bin is not None:
        stats_dir.mkdir(parents=True, exist_ok=True)
        for old in stats_dir.glob("*.json"):
            old.unlink()

    decoded_ok = 0
    failed = []
    total_faces = 0
    total_points = 0
    total_attrs = 0
    total_golden_bytes = 0

    # Optional telemetry aggregators
    versions = collections.Counter()
    conn_modes = collections.Counter()
    seq_conn_methods = collections.Counter()
    has_metadata_count = 0
    non_identity_mapping_blobs = 0
    topo_splits_total = 0
    topo_splits_nonzero_blobs = 0
    topo_splits_max = 0
    enc_splits_max = 0
    enc_splits_nonzero_blobs = 0
    hole_events_total = 0
    attr_data_counts = collections.Counter()
    seam_edge_max = 0
    seam_edge_nonzero_attrs = 0
    valence_ctx_counts_used = collections.Counter()
    attr_dec_types = collections.Counter()
    traversal_types = collections.Counter()
    traversal_by_dec_type = collections.Counter()
    seq_dec_types = collections.Counter()
    pred_schemes = collections.Counter()
    pred_schemes_by_att_type = collections.defaultdict(collections.Counter)
    pred_transforms = collections.Counter()
    pred_scheme_transform_pairs = collections.Counter()
    compressed_flags = collections.Counter()
    uncomp_bytes = collections.Counter()
    qbits_all = collections.Counter()
    qbits_quant = collections.Counter()
    qbits_normal = collections.Counter()
    att_types = collections.Counter()
    data_types = collections.Counter()
    num_comps = collections.Counter()
    normalized_flags = collections.Counter()
    sym_schemes = collections.Counter()
    raw_mbls = collections.Counter()
    pbs = collections.Counter()
    alpha_syms_min = None
    alpha_syms_max = None
    prob_zeros = collections.Counter()

    for e in entries:
        drc_path = blobs_dir / e["name"]
        gold_path = golden_dir / (e["name"] + ".bin")
        r1 = subprocess.run(
            [str(oracle_bin), str(drc_path), str(gold_path)],
            capture_output=True,
            text=True,
            errors="replace",
        )
        if r1.returncode != 0:
            failed.append({"name": e["name"], "stage": "oracle", "stderr": r1.stderr.strip()})
            continue
        parsed = parse_drc0(gold_path)

        if telemetry_bin is not None:
            stat_path = stats_dir / (e["name"] + ".json")
            r2 = subprocess.run(
                [str(telemetry_bin), str(drc_path), str(stat_path)],
                capture_output=True,
                text=True,
                errors="replace",
            )
            if r2.returncode != 0:
                failed.append({
                    "name": e["name"],
                    "stage": "telemetry",
                    "stderr": r2.stderr.strip(),
                })
                continue
            st = json.loads(stat_path.read_text(encoding="utf-8"))
            if (
                st["num_faces"] != parsed["num_faces"]
                or st["num_points"] != parsed["num_points"]
                or st["num_attributes"] != len(parsed["attrs"])
            ):
                raise RuntimeError(f"Mismatch oracle vs telemetry on {e['name']}")
            versions[f"{st['version_major']}.{st['version_minor']}"] += 1
            if st["has_metadata"]:
                has_metadata_count += 1
            if st["non_identity_mappings"] > 0:
                non_identity_mapping_blobs += 1

            em = ENCODER_METHOD.get(st["encoder_method"], f"UNKNOWN_{st['encoder_method']}")
            if em == "SEQUENTIAL":
                conn_modes["SEQUENTIAL"] += 1
                seq_conn_methods[str(st["seq_connectivity_method"])] += 1
                e["connectivity"] = f"SEQUENTIAL_{st['seq_connectivity_method']}"
            else:
                tv = TRAVERSAL_DECODER_TYPE.get(
                    st["traversal_decoder_type"], f"UNKNOWN_{st['traversal_decoder_type']}"
                )
                conn_modes[tv] += 1
                e["connectivity"] = tv
            topo_splits_total += st["num_topology_splits"]
            if st["num_topology_splits"] > 0:
                topo_splits_nonzero_blobs += 1
                topo_splits_max = max(topo_splits_max, st["num_topology_splits"])
            if st["num_encoded_split_symbols"] > 0:
                enc_splits_nonzero_blobs += 1
                enc_splits_max = max(enc_splits_max, st["num_encoded_split_symbols"])
            hole_events_total += st["num_hole_events"]
            attr_data_counts[str(st["num_attribute_data"])] += 1
            for sc in st["seam_edge_counts"]:
                if sc > 0:
                    seam_edge_nonzero_attrs += 1
                    seam_edge_max = max(seam_edge_max, sc)
            for ci, ccnt in enumerate(st["valence_context_symbol_counts"]):
                if ccnt > 0:
                    valence_ctx_counts_used[f"ctx_{ci}"] += ccnt

            e["num_topology_splits"] = st["num_topology_splits"]
            e["attr_schemes"] = []

            for d in st["attr_decoders"]:
                dt_name = ATTR_DECODER_TYPE.get(d["decoder_type"], f"UNKNOWN_{d['decoder_type']}")
                tr_name = MESH_TRAVERSAL_METHOD.get(
                    d["traversal_method"], f"UNKNOWN_{d['traversal_method']}"
                )
                attr_dec_types[dt_name] += 1
                traversal_types[tr_name] += 1
                traversal_by_dec_type[f"{dt_name}:{tr_name}"] += 1

            for a in st["attrs"]:
                at_name = ATT_TYPE.get(a["att_type"], f"UNKNOWN_{a['att_type']}")
                dt_name = DATA_TYPE.get(a["data_type"], f"UNKNOWN_{a['data_type']}")
                sd_name = SEQ_DECODER_TYPE.get(
                    a["seq_decoder_type"], f"UNKNOWN_{a['seq_decoder_type']}"
                )
                ps_name = PRED_SCHEME.get(
                    a["prediction_scheme"], f"UNKNOWN_{a['prediction_scheme']}"
                )
                pt_name = PRED_TRANSFORM.get(
                    a["prediction_transform"], f"UNKNOWN_{a['prediction_transform']}"
                )
                att_types[at_name] += 1
                data_types[dt_name] += 1
                num_comps[str(a["num_components"])] += 1
                normalized_flags[str(a["normalized"])] += 1
                seq_dec_types[sd_name] += 1
                pred_schemes[ps_name] += 1
                pred_schemes_by_att_type[at_name][ps_name] += 1
                pred_transforms[pt_name] += 1
                pred_scheme_transform_pairs[f"{ps_name}+{pt_name}"] += 1
                compressed_flags[str(a["compressed"])] += 1
                if a["uncompressed_num_bytes"] >= 0:
                    uncomp_bytes[str(a["uncompressed_num_bytes"])] += 1
                if a["quantization_bits"] >= 0:
                    qbits_all[a["quantization_bits"]] += 1
                    if sd_name == "QUANTIZATION":
                        qbits_quant[a["quantization_bits"]] += 1
                    elif sd_name == "NORMALS":
                        qbits_normal[a["quantization_bits"]] += 1
                e["attr_schemes"].append(
                    f"{at_name}:{sd_name}:{ps_name}:{pt_name}:q{a['quantization_bits']}"
                )

            for pz in st["rans_bit_prob_zeros"]:
                prob_zeros[pz] += 1

            for s in st["symbol_decodes"]:
                sn = SYM_SCHEME.get(s["scheme"], f"UNKNOWN_{s['scheme']}")
                sym_schemes[sn] += 1
                if sn == "RAW":
                    raw_mbls[s["mbl"]] += 1
                if s["pb"] > 0:
                    pbs[s["pb"]] += 1
                if s["num_alphabet_symbols"] > 0:
                    n_sym = s["num_alphabet_symbols"]
                    alpha_syms_min = n_sym if alpha_syms_min is None else min(alpha_syms_min, n_sym)
                    alpha_syms_max = n_sym if alpha_syms_max is None else max(alpha_syms_max, n_sym)

        decoded_ok += 1
        total_faces += parsed["num_faces"]
        total_points += parsed["num_points"]
        total_attrs += len(parsed["attrs"])
        total_golden_bytes += parsed["byte_size"]

        e["num_faces"] = parsed["num_faces"]
        e["num_points"] = parsed["num_points"]
        e["num_attributes"] = len(parsed["attrs"])
        e["golden_bytes"] = parsed["byte_size"]
        e["golden_sha256"] = hashlib.sha256(gold_path.read_bytes()).hexdigest()

    models_list = sorted({e["model"] for e in entries})
    manifest: dict = {
        "schema_version": 2,
        "draco_ref_tag": "1.5.7",
        "telemetry_enabled": telemetry_bin is not None,
        "models_count": len(models_list),
        "models": models_list,
        "total_buffer_views": len(entries),
        "unique_sha256_blobs": len({e["sha256"] for e in entries}),
        "oracle_decoded_ok": decoded_ok,
        "oracle_failed_count": len(failed),
        "oracle_failed": failed,
        "totals": {
            "faces": total_faces,
            "points": total_points,
            "attributes": total_attrs,
            "golden_bytes": total_golden_bytes,
        },
        "entries": entries,
    }
    if telemetry_bin is not None:
        manifest.update({
            "bitstream_versions": dict(sorted(versions.items())),
            "has_metadata_blobs": has_metadata_count,
            "non_identity_mapping_blobs": non_identity_mapping_blobs,
            "connectivity": {
                "modes": dict(sorted(conn_modes.items())),
                "sequential_methods": dict(sorted(seq_conn_methods.items())),
                "num_topology_splits_total": topo_splits_total,
                "num_topology_splits_nonzero_blobs": topo_splits_nonzero_blobs,
                "num_topology_splits_max": topo_splits_max,
                "num_encoded_split_symbols_nonzero_blobs": enc_splits_nonzero_blobs,
                "num_encoded_split_symbols_max": enc_splits_max,
                "num_hole_events_total": hole_events_total,
                "num_attribute_data_counts": dict(
                    sorted(attr_data_counts.items(), key=lambda kv: int(kv[0]))
                ),
                "seam_edge_nonzero_attr_streams": seam_edge_nonzero_attrs,
                "seam_edge_max_corners": seam_edge_max,
                "valence_context_total_symbols": dict(sorted(valence_ctx_counts_used.items())),
            },
            "traversal_types": {
                "attr_decoder_types": dict(sorted(attr_dec_types.items())),
                "traversal_methods": dict(sorted(traversal_types.items())),
                "by_decoder_type": dict(sorted(traversal_by_dec_type.items())),
            },
            "attributes": {
                "att_types": dict(sorted(att_types.items())),
                "data_types": dict(sorted(data_types.items())),
                "num_components": dict(sorted(num_comps.items(), key=lambda kv: int(kv[0]))),
                "normalized": dict(sorted(normalized_flags.items())),
                "seq_decoder_types": dict(sorted(seq_dec_types.items())),
                "prediction_schemes": dict(sorted(pred_schemes.items())),
                "prediction_schemes_by_att_type": {
                    k: dict(sorted(v.items())) for k, v in sorted(pred_schemes_by_att_type.items())
                },
                "prediction_transforms": dict(sorted(pred_transforms.items())),
                "prediction_scheme_transform_pairs": dict(
                    sorted(pred_scheme_transform_pairs.items())
                ),
                "compressed_flags": dict(sorted(compressed_flags.items())),
                "uncompressed_num_bytes": dict(sorted(uncomp_bytes.items())),
                "quantization_bits": {
                    "all_min": min(qbits_all) if qbits_all else None,
                    "all_max": max(qbits_all) if qbits_all else None,
                    "all_counts": {str(k): v for k, v in sorted(qbits_all.items())},
                    "quantization_min": min(qbits_quant) if qbits_quant else None,
                    "quantization_max": max(qbits_quant) if qbits_quant else None,
                    "quantization_counts": {str(k): v for k, v in sorted(qbits_quant.items())},
                    "normals_min": min(qbits_normal) if qbits_normal else None,
                    "normals_max": max(qbits_normal) if qbits_normal else None,
                    "normals_counts": {str(k): v for k, v in sorted(qbits_normal.items())},
                },
            },
            "rans": {
                "prob_zero_min": min(prob_zeros) if prob_zeros else None,
                "prob_zero_max": max(prob_zeros) if prob_zeros else None,
                "prob_zero_unique_count": len(prob_zeros),
                "prob_zero_total_streams": sum(prob_zeros.values()),
                "prob_zero_has_0": 0 in prob_zeros,
                "prob_zero_has_255": 255 in prob_zeros,
                "prob_zero_low_values": {str(k): v for k, v in sorted(prob_zeros.items()) if k <= 4},
                "prob_zero_high_values": {
                    str(k): v for k, v in sorted(prob_zeros.items()) if k >= 251
                },
                "symbol_schemes": dict(sorted(sym_schemes.items())),
                "mbl_min": min(raw_mbls) if raw_mbls else None,
                "mbl_max": max(raw_mbls) if raw_mbls else None,
                "mbl_counts": {str(k): v for k, v in sorted(raw_mbls.items())},
                "pb_min": min(pbs) if pbs else None,
                "pb_max": max(pbs) if pbs else None,
                "pb_counts": {str(k): v for k, v in sorted(pbs.items())},
                "alphabet_symbols_min": alpha_syms_min,
                "alphabet_symbols_max": alpha_syms_max,
            },
        })
    return manifest


def compare_cli(
    cli_path: Path,
    entries: list[dict],
    blobs_dir: Path,
    golden_dir: Path,
    cand_dir: Path,
    oracle_failed: list[dict],
) -> dict:
    if not entries:
        return {
            "cli": str(cli_path),
            "total": 0,
            "passed": 0,
            "failed": 1,
            "skipped": 0,
            "false_accepts": 0,
            "failures": [{"name": "<corpus>", "reason": "zero bufferViews in manifest"}],
        }
    if not cli_path.is_file():
        return {
            "cli": str(cli_path),
            "total": len(entries),
            "passed": 0,
            "failed": len(entries),
            "skipped": 0,
            "false_accepts": 0,
            "failures": [{"name": "<cli>", "reason": f"missing CLI binary: {cli_path}"}],
        }

    cand_dir.mkdir(parents=True, exist_ok=True)
    for old in cand_dir.glob("*.bin"):
        old.unlink()

    oracle_failed_names = {f["name"] for f in oracle_failed if f.get("stage") == "oracle"}
    telemetry_failed_names = {
        f["name"] for f in oracle_failed if f.get("stage") == "telemetry"
    }
    passed = 0
    false_accepts = 0
    mismatches: list[dict] = []

    for e in entries:
        drc_path = blobs_dir / e["name"]
        gold_path = golden_dir / (e["name"] + ".bin")
        cand_path = cand_dir / (e["name"] + ".bin")
        if cand_path.exists():
            cand_path.unlink()

        if e["name"] in oracle_failed_names:
            r = subprocess.run(
                [str(cli_path), str(drc_path), str(cand_path)],
                capture_output=True,
                text=True,
                errors="replace",
            )
            if r.returncode == 0:
                false_accepts += 1
                mismatches.append({
                    "name": e["name"],
                    "reason": "false accept: CLI succeeded on oracle-rejected blob",
                })
            else:
                mismatches.append({"name": e["name"], "reason": "oracle failed"})
            continue

        if e["name"] in telemetry_failed_names:
            mismatches.append({"name": e["name"], "reason": "telemetry failed"})
            continue

        if not gold_path.is_file():
            mismatches.append({"name": e["name"], "reason": "missing golden DRC0 file"})
            continue

        r = subprocess.run(
            [str(cli_path), str(drc_path), str(cand_path)],
            capture_output=True,
            text=True,
            errors="replace",
        )
        if r.returncode != 0 or not cand_path.is_file():
            mismatches.append({
                "name": e["name"],
                "reason": f"exit={r.returncode}: {r.stderr.strip()[:160]}",
            })
            continue
        gbytes = gold_path.read_bytes()
        cbytes = cand_path.read_bytes()
        if gbytes == cbytes:
            passed += 1
            continue
        try:
            g = parse_drc0(gold_path)
            c = parse_drc0(cand_path)
            if g["num_faces"] != c["num_faces"] or g["num_points"] != c["num_points"]:
                reason = (
                    f"counts gold=({g['num_faces']},{g['num_points']}) "
                    f"cand=({c['num_faces']},{c['num_points']})"
                )
            elif g["indices"] != c["indices"]:
                reason = "indices mismatch"
            elif len(g["attrs"]) != len(c["attrs"]):
                reason = f"num_attrs gold={len(g['attrs'])} cand={len(c['attrs'])}"
            else:
                diffs = []
                for i, (ga, ca) in enumerate(zip(g["attrs"], c["attrs"])):
                    if ga != ca:
                        if len(ga["data"]) != len(ca["data"]):
                            diffs.append(
                                f"attr{i}(uid={ga['unique_id']}) len "
                                f"gold={len(ga['data'])} cand={len(ca['data'])}"
                            )
                        elif ga["data"] != ca["data"]:
                            first_diff = next(
                                j for j in range(len(ga["data"])) if ga["data"][j] != ca["data"][j]
                            )
                            g_hex = ga["data"][first_diff:first_diff + 4].hex()
                            c_hex = ca["data"][first_diff:first_diff + 4].hex()
                            diffs.append(
                                f"attr{i}(uid={ga['unique_id']}) byte@{first_diff} "
                                f"gold={g_hex} cand={c_hex}"
                            )
                        else:
                            diffs.append(f"attr{i} meta")
                reason = ", ".join(diffs) or "byte mismatch"
        except Exception as ex:
            reason = f"bad DRC0: {ex}"
        mismatches.append({"name": e["name"], "reason": reason})

    return {
        "cli": str(cli_path),
        "total": len(entries),
        "passed": passed,
        "failed": len(mismatches),
        "skipped": 0,
        "false_accepts": false_accepts,
        "failures": mismatches,
    }


def render_summary(report: dict) -> str:
    t = report["totals"]
    lines = [
        "### Draco v2.2 Differential Extraction & Verification",
        "",
        f"- Models: **{report['models_count']}** | BufferViews: **{report['total_buffer_views']}** "
        f"(unique SHA-256: **{report['unique_sha256_blobs']}**)",
        f"- Oracle decoded: **{report['oracle_decoded_ok']}/{report['total_buffer_views']}** "
        f"(failed: **{report['oracle_failed_count']}**)",
        f"- Decoded volume: **{t['golden_bytes']:,}** bytes, **{t['faces']:,}** faces, "
        f"**{t['points']:,}** points, **{t['attributes']:,}** attributes",
    ]
    cmp_res = report.get("compare")
    if cmp_res is not None:
        lines.append(
            f"- Blood CLI comparison: **{cmp_res['passed']}/{cmp_res['total']}** exact "
            f"byte-for-byte PASS, **{cmp_res['failed']}** FAIL, "
            f"**{cmp_res['false_accepts']}** false accepts"
        )
        for item in cmp_res["failures"][:20]:
            lines.append(f"  - FAIL `{item['name']}`: {item['reason']}")
        if len(cmp_res["failures"]) > 20:
            lines.append(f"  - ... ({len(cmp_res['failures']) - 20} more)")
    return "\n".join(lines) + "\n"


def env_path(name: str) -> Path | None:
    val = os.environ.get(name)
    return Path(val) if val else None


def execute(args: argparse.Namespace, work_dir: Path) -> int:
    blobs_dir = work_dir / "blobs"
    golden_dir = work_dir / "golden"
    stats_dir = work_dir / "stats"
    cand_dir = work_dir / "candidate_out"
    manifest_path = work_dir / "corpus_manifest.json"

    if args.skip_extract:
        if not manifest_path.is_file():
            print(f"error: manifest not found for --skip-extract: {manifest_path}", file=sys.stderr)
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_models = len({e["model"] for e in manifest["entries"]})
        if actual_models == 0 or not manifest["entries"]:
            print("error: empty corpus manifest (0 models or 0 bufferViews)", file=sys.stderr)
            return 1
        if "models_count" in manifest and manifest["models_count"] != actual_models:
            print(
                f"error: manifest models_count mismatch "
                f"(recorded={manifest['models_count']}, actual={actual_models})",
                file=sys.stderr,
            )
            return 1
    else:
        if args.models_dir is None:
            print("error: --models-dir (or DRACO_MODELS_DIR) is required", file=sys.stderr)
            return 2
        if args.oracle_bin is None:
            print("error: --oracle-bin (or DRACO_ORACLE_BIN) is required", file=sys.stderr)
            return 2
        try:
            entries, models, unique_sha = extract_blobs(args.models_dir, blobs_dir)
        except Exception as exc:
            print(f"error: extraction failed: {exc}", file=sys.stderr)
            return 1
        if len(models) == 0 or len(entries) == 0:
            print(
                f"error: no Draco bufferViews extracted from {args.models_dir} "
                f"(models={len(models)}, bufferViews={len(entries)})",
                file=sys.stderr,
            )
            return 1
        manifest = run_oracle_and_telemetry(
            entries, blobs_dir, golden_dir, stats_dir, args.oracle_bin, args.telemetry_bin
        )
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Models: {len(models)}, bufferViews: {len(entries)}, unique SHA-256: {unique_sha}")
        print(
            f"draco_oracle decoded: {manifest['oracle_decoded_ok']}/{len(entries)} "
            f"(failed: {manifest['oracle_failed_count']})"
        )
        for f in manifest["oracle_failed"][:10]:
            print(f"  ORACLE FAIL: {f}", file=sys.stderr)

    report = {
        "models_count": manifest["models_count"],
        "models": manifest.get("models", sorted({e["model"] for e in manifest["entries"]})),
        "total_buffer_views": manifest["total_buffer_views"],
        "unique_sha256_blobs": manifest["unique_sha256_blobs"],
        "oracle_decoded_ok": manifest["oracle_decoded_ok"],
        "oracle_failed_count": manifest["oracle_failed_count"],
        "oracle_failed": manifest["oracle_failed"],
        "telemetry_enabled": manifest.get("telemetry_enabled", False),
        "totals": manifest["totals"],
        "compare": None,
    }

    if args.compare_cli is not None:
        cmp_res = compare_cli(
            args.compare_cli,
            manifest["entries"],
            blobs_dir,
            golden_dir,
            cand_dir,
            manifest["oracle_failed"],
        )
        report["compare"] = cmp_res
        print(
            f"blood_draco_cli comparison: {cmp_res['passed']}/{cmp_res['total']} "
            f"exact byte-for-byte PASS, {cmp_res['failed']} FAIL, "
            f"{cmp_res['false_accepts']} false accepts"
        )
        for item in cmp_res["failures"][:20]:
            print(f"  FAIL {item['name']}: {item['reason']}", file=sys.stderr)
        if len(cmp_res["failures"]) > 20:
            print(f"  ... ({len(cmp_res['failures']) - 20} more)", file=sys.stderr)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(render_summary(report), encoding="utf-8")

    if manifest["models_count"] == 0 or manifest["total_buffer_views"] == 0:
        return 1
    if manifest["oracle_decoded_ok"] == 0 or manifest["oracle_failed_count"] > 0:
        return 1
    if report["compare"] is not None:
        cmp_res = report["compare"]
        if cmp_res["total"] == 0 or cmp_res["failed"] > 0 or cmp_res["false_accepts"] > 0:
            return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=env_path("DRACO_MODELS_DIR"))
    ap.add_argument("--work-dir", type=Path, default=env_path("DRACO_WORK_DIR"))
    ap.add_argument("--oracle-bin", type=Path, default=env_path("DRACO_ORACLE_BIN"))
    ap.add_argument("--telemetry-bin", type=Path, default=env_path("DRACO_TELEMETRY_BIN"))
    ap.add_argument("--compare-cli", type=Path, default=env_path("DRACO_COMPARE_CLI"))
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument(
        "--skip-extract",
        action="store_true",
        help="Reuse existing <work-dir>/corpus_manifest.json when running --compare-cli.",
    )
    args = ap.parse_args()

    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        return execute(args, args.work_dir)
    if args.skip_extract:
        print("error: --skip-extract requires --work-dir", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="draco_extract_") as td:
        return execute(args, Path(td))


if __name__ == "__main__":
    sys.exit(main())
