#!/usr/bin/env python3
"""Warm in-process benchmark suite (schema: blood-bench-v1) for blood-draco.

Compares blood-draco (--release) vs unmodified C++ google/draco@1.5.7 (-O3,
-ffp-contract=off) across all 18 pinned Khronos Draco models (296 unique .drc
blobs), verifies byte-exact DRC0 SHA-256 parity, measures peak_rss_kb via
wait4(2), reports zero-import WASM size (raw / gzip -9), and measures warm
Node.js/V8 WASM throughput (--export-memory).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
CONF_DIR = REPO_ROOT / "conformance"
if str(CONF_DIR) not in sys.path:
    sys.path.insert(0, str(CONF_DIR))

import run as conf_run  # noqa: E402
from draco_ref import extract_and_verify  # noqa: E402
import check_wasm_imports  # noqa: E402

SCHEMA = "blood-bench-v1"
BLOOD_BENCH_DIR = SCRIPT_DIR / "blood_bench"
CPP_BENCH_SRC = SCRIPT_DIR / "cpp_bench.cpp"
WASM_BENCH_DIR = SCRIPT_DIR / "wasm_bench"
WASM_BENCH_JS = WASM_BENCH_DIR / "run_wasm_bench.mjs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_gnu_time(time_bin: str) -> bool:
    try:
        res = subprocess.run([time_bin, "--version"], capture_output=True, text=True, timeout=5)
    except Exception:
        return False
    return res.returncode == 0 and "GNU" in (res.stdout + res.stderr)


def run_with_rusage(cmd: list[str], cwd: Path | None = None, timeout_s: float = 300.0) -> tuple[int, str, str, int]:
    """Run cmd and return (returncode, stdout, stderr, peak_rss_kb).

    Uses GNU `/usr/bin/time -f %M` when detected, otherwise launches a clean
    minimal Python child calling communicate(timeout=...) + RUSAGE_CHILDREN so
    pipes never deadlock, timeouts kill the child and raise TimeoutExpired, and
    peak_rss_kb is never polluted by parent hiwater_rss.
    """
    time_bin = shutil.which("/usr/bin/time") or shutil.which("time")
    if time_bin and Path(time_bin).is_file() and _is_gnu_time(time_bin):
        with tempfile.NamedTemporaryFile(prefix="draco_rss_", delete=False) as tf:
            rss_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [time_bin, "-f", "%M", "-o", str(rss_path), *cmd],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            rss_text = rss_path.read_text(encoding="utf-8").strip() if rss_path.is_file() else ""
            peak_rss_kb = 0
            if rss_text:
                last_line = rss_text.splitlines()[-1].strip()
                try:
                    peak_rss_kb = int(last_line)
                except ValueError as exc:
                    if proc.returncode == 0:
                        raise RuntimeError(f"malformed GNU time RSS output: {last_line!r}") from exc
            return proc.returncode, proc.stdout, proc.stderr, peak_rss_kb
        finally:
            if rss_path.exists():
                rss_path.unlink()
    rss_marker = "__DRACO_RSS_KB__="
    timeout_marker = "__DRACO_TIMEOUT__="
    wrapper = (
        "import resource, subprocess, sys\n"
        "timeout = float(sys.argv[1])\n"
        "p = subprocess.Popen(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)\n"
        "try:\n"
        "    out, err = p.communicate(timeout=timeout)\n"
        "except subprocess.TimeoutExpired:\n"
        "    p.kill()\n"
        "    out, err = p.communicate()\n"
        f"    sys.stderr.write({timeout_marker!r} + str(p.pid) + '\\n' + (err or ''))\n"
        "    sys.stdout.write(out or '')\n"
        "    sys.exit(124)\n"
        "rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss\n"
        "rss_kb = (rss // 1024) if sys.platform == 'darwin' else rss\n"
        f"sys.stderr.write({rss_marker!r} + str(rss_kb) + '\\n' + err)\n"
        "sys.stdout.write(out)\n"
        "sys.exit(p.returncode)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", wrapper, str(timeout_s), *cmd],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout_s + 10.0,
    )
    err = proc.stderr
    if err.startswith(timeout_marker):
        _, _, rest = err.partition("\n")
        raise subprocess.TimeoutExpired(cmd, timeout_s, output=proc.stdout, stderr=rest)
    peak_rss_kb = 0
    if err.startswith(rss_marker):
        first, _, rest = err[len(rss_marker):].partition("\n")
        try:
            peak_rss_kb = int(first)
        except ValueError as exc:
            if proc.returncode == 0:
                raise RuntimeError(f"malformed fallback RSS output: {first!r}") from exc
        err = rest
    return proc.returncode, proc.stdout, err, peak_rss_kb


def build_bundle(models_dir: Path, tmp_root: Path) -> tuple[Path, dict]:
    blobs_dir = tmp_root / "blobs"
    entries, models, unique_sha = extract_and_verify.extract_blobs(models_dir, blobs_dir)
    if not models or not entries:
        raise RuntimeError(f"no Draco bufferViews extracted from {models_dir}")
    seen: set[str] = set()
    unique_blobs: list[bytes] = []
    for e in entries:
        if e["sha256"] in seen:
            continue
        seen.add(e["sha256"])
        unique_blobs.append((blobs_dir / e["name"]).read_bytes())
    bundle_path = tmp_root / "corpus_unique.drcb"
    with bundle_path.open("wb") as f:
        f.write(b"DRCB")
        f.write(struct.pack("<I", len(unique_blobs)))
        for blob in unique_blobs:
            f.write(struct.pack("<I", len(blob)))
            f.write(blob)
    meta = {
        "models_count": len(models),
        "total_buffer_views": len(entries),
        "unique_blobs": len(unique_blobs),
        "bundle_bytes": bundle_path.stat().st_size,
        "unique_sha_check": unique_sha,
    }
    return bundle_path, meta


def build_blood_bench_bin(repo_root: Path, blood_bin: str, ws_dir: Path, out_bin: Path) -> Path:
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n    members: ["bench_cli", "draco"]\n}\n',
        encoding="utf-8",
    )
    shutil.copytree(BLOOD_BENCH_DIR, ws_dir / "bench_cli")
    conf_run.copy_live_draco_sources(repo_root, ws_dir / "draco")
    conf_run.prepare_temp_workspace_lock(repo_root, ws_dir, blood_bin)
    print("[bench] building Blood draco_bench_cli (--release)")
    conf_run.run([blood_bin, "build", "draco_bench_cli.main", "--release", "-o", str(out_bin)], cwd=ws_dir)
    return out_bin


def build_cpp_bench_bin(draco_dir: Path, draco_build_dir: Path, out_bin: Path, reuse_build: bool) -> Path:
    cmake_bin = shutil.which("cmake")
    cxx_bin = shutil.which("g++") or shutil.which("c++")
    if not cxx_bin:
        raise RuntimeError("g++ or c++ is required for cpp_bench")
    lib_path = draco_build_dir / "libdraco.a"
    if not (reuse_build and lib_path.is_file()):
        if not cmake_bin:
            raise RuntimeError("cmake is required to build libdraco.a")
        draco_build_dir.mkdir(parents=True, exist_ok=True)
        cmake_cmd = [
            cmake_bin,
            "-S", str(draco_dir),
            "-B", str(draco_build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_C_FLAGS=-O3 -ffp-contract=off",
            "-DCMAKE_CXX_FLAGS=-O3 -ffp-contract=off",
            "-DDRACO_TESTS=OFF",
            "-DDRACO_TRANSCODER_SUPPORTED=OFF",
        ]
        if shutil.which("ninja"):
            cmake_cmd.extend(["-G", "Ninja"])
        print(f"[bench] configuring libdraco.a (-O3 -ffp-contract=off) from {draco_dir}")
        conf_run.run(cmake_cmd)
        jobs = str(max(1, os.cpu_count() or 2))
        conf_run.run([cmake_bin, "--build", str(draco_build_dir), "--target", "draco_static", "-j", jobs])
    if not lib_path.is_file():
        raise FileNotFoundError(f"missing {lib_path}")
    print("[bench] compiling cpp_bench (-O3 -ffp-contract=off)")
    conf_run.run([
        cxx_bin,
        "-std=c++17",
        "-O3",
        "-ffp-contract=off",
        f"-I{draco_dir / 'src'}",
        f"-I{draco_build_dir}",
        str(CPP_BENCH_SRC),
        str(lib_path),
        "-o", str(out_bin),
    ])
    return out_bin


def build_wasm_artifacts(repo_root: Path, blood_bin: str, tmp_root: Path) -> tuple[Path, Path]:
    smoke_wasm = tmp_root / "draco_smoke_optz.wasm"
    rc = conf_run.build_and_check_wasm_smoke(repo_root, blood_bin, smoke_wasm)
    if rc != 0:
        raise RuntimeError("draco_wasm_smoke build or 0-import check failed")

    ws_dir = tmp_root / "wasm_bench_ws"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n    members: ["wasm_bench", "draco"]\n}\n',
        encoding="utf-8",
    )
    shutil.copytree(WASM_BENCH_DIR, ws_dir / "wasm_bench")
    conf_run.copy_live_draco_sources(repo_root, ws_dir / "draco")
    conf_run.prepare_temp_workspace_lock(repo_root, ws_dir, blood_bin)
    bench_wasm = tmp_root / "draco_wasm_bench_opt3.wasm"
    print("[bench] building draco_wasm_bench (--release --opt 3 --export-memory)")
    conf_run.run([
        blood_bin,
        "build",
        "draco_wasm_bench",
        "--target",
        "wasm32-unknown-unknown",
        "--emit",
        "cdylib",
        "--release",
        "--opt",
        "3",
        "-o",
        str(bench_wasm),
    ], cwd=ws_dir)
    rc = subprocess.run([
        sys.executable,
        str(conf_run.WASM_CHECK_SCRIPT),
        "--require-export",
        "draco_wasm_bench_decode",
        str(bench_wasm),
    ], text=True).returncode
    if rc != 0:
        raise RuntimeError("draco_wasm_bench 0-import check failed")
    return smoke_wasm, bench_wasm


def summarize_timings(elapsed_ns: list[int], decoded_bytes: int) -> dict:
    med_ns = float(statistics.median(elapsed_ns))
    min_ns = float(min(elapsed_ns))
    max_ns = float(max(elapsed_ns))
    mb_s = (decoded_bytes / (1024.0 * 1024.0)) / (med_ns / 1e9) if med_ns > 0 else 0.0
    return {
        "median_ns": round(med_ns, 1),
        "median_ms": round(med_ns / 1e6, 3),
        "min_ms": round(min_ns / 1e6, 3),
        "max_ms": round(max_ns / 1e6, 3),
        "mib_per_s": round(mb_s, 2),
        "mb_per_s_dec": round((decoded_bytes / 1e6) / (med_ns / 1e9), 2) if med_ns > 0 else 0.0,
        "elapsed_ns": elapsed_ns,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--pins", type=Path, default=conf_run.PINS_PATH)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=CONF_DIR / ".cache")
    ap.add_argument("--draco-dir", type=Path, default=None)
    ap.add_argument("--draco-build-dir", type=Path, default=None)
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--blood-bin", default="blood")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--wasm-warmup", type=int, default=1)
    ap.add_argument("--wasm-iters", type=int, default=5)
    ap.add_argument("--skip-wasm-v8", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "bench-report.json")
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args()
    if args.warmup < 0:
        ap.error("--warmup must be >= 0")
    if args.iters < 1:
        ap.error("--iters must be >= 1")
    if args.wasm_warmup < 0:
        ap.error("--wasm-warmup must be >= 0")
    if args.wasm_iters < 1:
        ap.error("--wasm-iters must be >= 1")
    if not args.skip_wasm_v8 and shutil.which("node") is None:
        raise RuntimeError("node is required for WASM V8 benchmark (pass --skip-wasm-v8 to skip)")

    repo_root = args.repo_root.resolve()
    pins = conf_run.load_pins(args.pins)
    blood_version = conf_run.detect_blood_version(args.blood_bin)
    commit = conf_run.detect_repo_commit(repo_root)
    cxx_bin = shutil.which("g++") or shutil.which("c++") or "g++"
    cxx_ver = conf_run.run_capture([cxx_bin, "--version"]).splitlines()[0]

    with tempfile.TemporaryDirectory(prefix="blood_draco_bench_") as td:
        tmp_root = Path(td)
        draco_dir = args.draco_dir
        if draco_dir is None:
            if not args.fetch:
                raise RuntimeError("pass --draco-dir or --fetch")
            dp = pins["draco"]
            draco_dir = conf_run.ensure_sparse_checkout(
                args.cache_dir / "draco", dp["url"], dp["commit"], dp["sparse_paths"], use_cone=False
            )
        models_dir = conf_run.resolve_models_dir(args, pins)
        bundle_path, corpus_meta = build_bundle(models_dir, tmp_root)
        print(
            f"[bench] corpus: {corpus_meta['models_count']} models, "
            f"{corpus_meta['total_buffer_views']} bvs, "
            f"{corpus_meta['unique_blobs']} unique blobs "
            f"({corpus_meta['bundle_bytes']:,} compressed bytes)"
        )

        reuse_build = args.draco_build_dir is not None
        draco_build_dir = args.draco_build_dir if args.draco_build_dir is not None else tmp_root / "draco_build"
        blood_bin_path = build_blood_bench_bin(repo_root, args.blood_bin, tmp_root / "blood_ws", tmp_root / "blood_bench_cli")
        cpp_bin_path = build_cpp_bench_bin(draco_dir, draco_build_dir, tmp_root / "cpp_bench", reuse_build)

        blood_dump = tmp_root / "blood_out.bin"
        cpp_dump = tmp_root / "cpp_out.bin"

        print(f"[bench] running Blood native ({args.warmup} warmup + {args.iters} timed passes)")
        rc, bout, berr, blood_rss_kb = run_with_rusage(
            [str(blood_bin_path), str(bundle_path), str(args.warmup), str(args.iters), str(blood_dump)]
        )
        if rc != 0:
            raise RuntimeError(f"Blood bench failed (rc={rc}): {berr}")
        blood_res = json.loads(bout.strip())

        print(f"[bench] running C++ google/draco ({args.warmup} warmup + {args.iters} timed passes)")
        rc, cout, cerr, cpp_rss_kb = run_with_rusage(
            [str(cpp_bin_path), str(bundle_path), str(args.warmup), str(args.iters), str(cpp_dump)]
        )
        if rc != 0:
            raise RuntimeError(f"C++ bench failed (rc={rc}): {cerr}")
        cpp_res = json.loads(cout.strip())

        blood_sha = sha256_file(blood_dump)
        cpp_sha = sha256_file(cpp_dump)
        checksum_match = int(blood_res["checksum"]) == int(cpp_res["checksum"])
        sha_match = (
            blood_sha == cpp_sha
            and int(blood_res["decoded_bytes"]) == int(cpp_res["decoded_bytes"])
            and checksum_match
        )
        decoded_bytes = int(blood_res["decoded_bytes"])
        blood_stats = summarize_timings(blood_res["elapsed_ns"], decoded_bytes)
        cpp_stats = summarize_timings(cpp_res["elapsed_ns"], decoded_bytes)
        speed_ratio = round(blood_stats["median_ns"] / cpp_stats["median_ns"], 3) if cpp_stats["median_ns"] > 0 else 0.0

        smoke_wasm, bench_wasm = build_wasm_artifacts(repo_root, args.blood_bin, tmp_root)
        smoke_bytes = smoke_wasm.read_bytes()
        bench_wasm_bytes = bench_wasm.read_bytes()
        smoke_imports, _, _ = check_wasm_imports.inspect_wasm(smoke_bytes)
        bench_imports, _, _ = check_wasm_imports.inspect_wasm(bench_wasm_bytes)
        wasm_info = {
            "smoke_opt_z": {
                "raw_bytes": len(smoke_bytes),
                "gzip9_bytes": len(gzip.compress(smoke_bytes, compresslevel=9)),
                "imports": len(smoke_imports),
            },
            "bench_opt_3": {
                "raw_bytes": len(bench_wasm_bytes),
                "gzip9_bytes": len(gzip.compress(bench_wasm_bytes, compresslevel=9)),
                "imports": len(bench_imports),
            },
            "v8": None,
        }

        node_bin = shutil.which("node")
        if not args.skip_wasm_v8 and node_bin:
            print(f"[bench] running warm Node.js/V8 WASM ({args.wasm_warmup} warmup + {args.wasm_iters} timed passes)")
            rc, wout, werr, wasm_rss_kb = run_with_rusage([
                node_bin,
                str(WASM_BENCH_JS),
                str(bench_wasm),
                str(bundle_path),
                str(args.wasm_warmup),
                str(args.wasm_iters),
            ])
            if rc != 0:
                raise RuntimeError(f"WASM V8 bench failed (rc={rc}): {werr}")
            wres = json.loads(wout.strip())
            if int(wres["decoded_bytes"]) != decoded_bytes:
                raise RuntimeError(
                    f"WASM decoded_bytes mismatch: {wres['decoded_bytes']} != {decoded_bytes}"
                )
            wstats = summarize_timings(wres["elapsed_ns"], decoded_bytes)
            wstats["peak_rss_kb"] = wasm_rss_kb
            wstats["node_version"] = wres["node_version"]
            wstats["imports"] = int(wres["imports"])
            wasm_info["v8"] = wstats

        report = {
            "schema": SCHEMA,
            "repo": "TON14/blood-draco",
            "commit": commit,
            "blood_version": blood_version,
            "cxx_version": cxx_ver,
            "host": {
                "os": platform.platform(),
                "arch": platform.machine(),
                "cpus": os.cpu_count(),
                "python": platform.python_version(),
            },
            "pinned_commits": pins,
            "corpus": {
                **corpus_meta,
                "decoded_bytes": decoded_bytes,
            },
            "parity": {
                "sha256_exact_match": sha_match,
                "checksum_match": checksum_match,
                "blood_checksum": int(blood_res["checksum"]),
                "cpp_checksum": int(cpp_res["checksum"]),
                "blood_sha256": blood_sha,
                "cpp_sha256": cpp_sha,
            },
            "blood_native": {
                **blood_stats,
                "peak_rss_kb": blood_rss_kb,
            },
            "cpp_draco": {
                **cpp_stats,
                "peak_rss_kb": cpp_rss_kb,
                "flags": "-O3 -ffp-contract=off",
            },
            "blood_vs_cpp_time_ratio": speed_ratio,
            "wasm": wasm_info,
        }

        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        md = [
            "## blood-draco Benchmark Summary (`blood-bench-v1`)",
            "",
            f"- Commit: `{commit}` | Toolchain: `{blood_version}` | C++: `{cxx_ver}`",
            f"- Corpus: **{corpus_meta['models_count']}** models, **{corpus_meta['unique_blobs']}** unique `.drc` blobs, **{decoded_bytes:,}** decoded DRC0 bytes",
            f"- SHA-256 + bytes + checksum parity: **{'EXACT MATCH' if sha_match else 'MISMATCH'}** (`{blood_sha[:16]}...`)",
            "",
            "| Runtime | Median ms | MB/s (dec) | MiB/s | Peak RSS (KiB) |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| Blood `--release` | {blood_stats['median_ms']} | {blood_stats['mb_per_s_dec']} | {blood_stats['mib_per_s']} | {blood_rss_kb:,} |",
            f"| C++ `google/draco@1.5.7` `-O3` | {cpp_stats['median_ms']} | {cpp_stats['mb_per_s_dec']} | {cpp_stats['mib_per_s']} | {cpp_rss_kb:,} |",
        ]
        if wasm_info["v8"]:
            v8 = wasm_info["v8"]
            md.append(
                f"| Blood WASM (`--opt 3`, Node {v8['node_version']}) | {v8['median_ms']} | {v8['mb_per_s_dec']} | {v8['mib_per_s']} | {v8['peak_rss_kb']:,} |"
            )
        md.extend([
            "",
            f"- Blood / C++ median time ratio: **`{speed_ratio}x`**",
            f"- WASM `--opt z` smoke: `{wasm_info['smoke_opt_z']['raw_bytes']:,}` raw / `{wasm_info['smoke_opt_z']['gzip9_bytes']:,}` gzip `-9` / `{wasm_info['smoke_opt_z']['imports']}` imports",
            f"- WASM `--opt 3` bench: `{wasm_info['bench_opt_3']['raw_bytes']:,}` raw / `{wasm_info['bench_opt_3']['gzip9_bytes']:,}` gzip `-9` / `{wasm_info['bench_opt_3']['imports']}` imports",
        ])
        md_text = "\n".join(md) + "\n"
        print(md_text)
        if args.summary is not None:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            with args.summary.open("a", encoding="utf-8") as sf:
                sf.write(md_text)

        if not sha_match:
            print("ERROR: DRC0 SHA-256 or checksum mismatch between Blood and C++!", file=sys.stderr)
            return 1
        return 0


if __name__ == "__main__":
    sys.exit(main())
