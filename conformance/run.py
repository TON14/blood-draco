#!/usr/bin/env python3
"""One-command Draco v2.2 differential conformance runner for blood-draco.

Reads pinned upstream commits from conformance/pinned-commits.json, optionally
fetches them with shallow blobless sparse checkout, builds google/draco's
draco_oracle (or reuses a prebuilt/cached binary), builds the Blood oracle CLI
from live repo sources in a temporary workspace, executes extract_and_verify.py,
and emits a JSON report plus an optional Markdown summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_SLUG = "TON14/blood-draco"
SCRIPT_DIR = Path(__file__).resolve().parent
PINS_PATH = SCRIPT_DIR / "pinned-commits.json"
ORACLE_CPP = SCRIPT_DIR / "draco_ref" / "draco_oracle.cpp"
CLI_TEMPLATE_DIR = SCRIPT_DIR / "draco_ref" / "blood_ws" / "cli"
WASM_SMOKE_DIR = SCRIPT_DIR / "wasm_smoke"
WASM_CHECK_SCRIPT = SCRIPT_DIR / "check_wasm_imports.py"
EXTRACT_SCRIPT = SCRIPT_DIR / "draco_ref" / "extract_and_verify.py"

ROOT_EXCLUDE_DIRS = {".git", ".blood", ".github", "conformance", "__pycache__"}
ANY_EXCLUDE_DIRS = {".git", ".blood", "__pycache__"}
EXCLUDE_FILES = {"conformance-report.json"}
EXCLUDE_SUFFIXES = {".wasm", ".o", ".so", ".a", ".pyc"}
ORACLE_BUILD_FLAGS = {
    "cmake_build_type": "Release",
    "cmake_c_flags": "-ffp-contract=off",
    "cmake_cxx_flags": "-ffp-contract=off",
    "draco_tests": "OFF",
    "draco_transcoder_supported": "OFF",
    "cmake_target": "draco_static",
    "cxx_flags": ["-std=c++17", "-O2", "-ffp-contract=off"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def oracle_meta_path(bin_path: Path) -> Path:
    return bin_path.with_name(bin_path.name + ".meta.json")


def expected_oracle_meta(draco_commit: str) -> dict:
    return {
        "draco_commit": draco_commit,
        "draco_oracle_cpp_sha256": sha256_file(ORACLE_CPP),
        "build_flags": ORACLE_BUILD_FLAGS,
    }


def write_oracle_meta(bin_path: Path, meta: dict) -> None:
    meta_path = oracle_meta_path(bin_path)
    tmp_meta = meta_path.with_name(f".{meta_path.name}.tmp.{os.getpid()}")
    try:
        tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_meta, meta_path)
    finally:
        if tmp_meta.exists():
            tmp_meta.unlink()


def oracle_cache_valid(bin_path: Path, expected_meta: dict) -> bool:
    meta_path = oracle_meta_path(bin_path)
    if not bin_path.is_file() or not meta_path.is_file():
        return False
    try:
        actual = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return actual == expected_meta


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, env=env, check=True, text=True)


def run_capture(cmd: list[str], cwd: Path | None = None) -> str:
    res = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    return res.stdout.strip()


def detect_repo_commit(repo_root: Path) -> str:
    try:
        return run_capture(["git", "rev-parse", "HEAD"], cwd=repo_root)
    except Exception:
        return "unknown"


def detect_blood_version(blood_bin: str) -> str:
    return run_capture([blood_bin, "--version"])


def load_pins(pins_path: Path) -> dict:
    data = json.loads(pins_path.read_text(encoding="utf-8"))
    for key in ("draco", "glTF-Sample-Assets"):
        if key not in data:
            raise ValueError(f"missing '{key}' entry in {pins_path}")
        entry = data[key]
        for field in ("url", "commit", "sparse_paths"):
            if not entry.get(field):
                raise ValueError(f"missing '{key}.{field}' in {pins_path}")
    return data


def sparse_patterns_no_cone(paths: list[str]) -> list[str]:
    patterns = []
    for p in paths:
        clean = p.strip("/")
        patterns.append(f"/{clean}")
    return patterns


def pinned_model_names(pins: dict) -> set[str]:
    names: set[str] = set()
    for p in pins["glTF-Sample-Assets"]["sparse_paths"]:
        parts = Path(p).parts
        if len(parts) < 2 or parts[0] != "Models":
            raise ValueError(f"unexpected glTF-Sample-Assets sparse path: {p}")
        names.add(parts[1])
    return names


def sparse_paths_non_empty(dest: Path, sparse_paths: list[str]) -> list[str]:
    missing: list[str] = []
    for rel in sparse_paths:
        target = dest / rel
        if not target.exists():
            missing.append(rel)
        elif target.is_dir() and not any(target.iterdir()):
            missing.append(rel)
        elif target.is_file() and target.stat().st_size == 0:
            missing.append(rel)
    return missing


def apply_sparse_checkout(dest: Path, sparse_paths: list[str], use_cone: bool) -> None:
    if use_cone:
        run(["git", "sparse-checkout", "init", "--cone"], cwd=dest)
        run(["git", "sparse-checkout", "set", "--cone", *sparse_paths], cwd=dest)
    else:
        run(["git", "sparse-checkout", "init", "--no-cone"], cwd=dest)
        run(
            ["git", "sparse-checkout", "set", "--no-cone", *sparse_patterns_no_cone(sparse_paths)],
            cwd=dest,
        )


def ensure_sparse_checkout(dest: Path, url: str, commit: str, sparse_paths: list[str], use_cone: bool) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"invalid 40-hex commit SHA for {dest.name}: {commit!r}")
    if (dest / ".git").is_dir():
        try:
            head = run_capture(["git", "rev-parse", "HEAD"], cwd=dest)
        except Exception:
            head = ""
        try:
            origin_url = run_capture(["git", "remote", "get-url", "origin"], cwd=dest)
        except Exception:
            origin_url = ""
        if head == commit and origin_url == url:
            try:
                cur_sparse = run_capture(["git", "sparse-checkout", "list"], cwd=dest).splitlines()
            except Exception:
                cur_sparse = []
            want_sparse = sparse_paths if use_cone else sparse_patterns_no_cone(sparse_paths)
            missing = sparse_paths_non_empty(dest, sparse_paths)
            if sorted(cur_sparse) == sorted(want_sparse) and not missing:
                print(f"[fetch] reusing cached {dest.name} @ {commit[:12]}")
                return dest
            print(f"[fetch] updating sparse checkout for {dest.name} (missing={len(missing)})")
            apply_sparse_checkout(dest, sparse_paths, use_cone)
            run(["git", "checkout", "-q", "--force", "--detach", commit], cwd=dest)
            missing_after = sparse_paths_non_empty(dest, sparse_paths)
            if missing_after:
                raise RuntimeError(
                    f"sparse paths missing/empty after update for {dest.name}: {missing_after}"
                )
            return dest
        print(
            f"[fetch] cached {dest.name} mismatch "
            f"(head={head or 'invalid'}, url={origin_url or 'missing'}); refetching"
        )
        shutil.rmtree(dest)
    elif dest.exists():
        raise RuntimeError(f"cache path exists without .git: {dest}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] fetching {url} @ {commit[:12]} ({len(sparse_paths)} sparse paths)")
    run(["git", "init", "-q"], cwd=dest)
    run(["git", "remote", "add", "origin", url], cwd=dest)
    apply_sparse_checkout(dest, sparse_paths, use_cone)
    run(["git", "fetch", "--depth", "1", "--filter=blob:none", "origin", commit], cwd=dest)
    run(["git", "checkout", "-q", "--detach", commit], cwd=dest)
    head = run_capture(["git", "rev-parse", "HEAD"], cwd=dest)
    if head != commit:
        raise RuntimeError(f"HEAD mismatch for {dest.name}: got {head}, expected {commit}")
    missing = sparse_paths_non_empty(dest, sparse_paths)
    if missing:
        raise RuntimeError(f"sparse paths missing/empty after checkout for {dest.name}: {missing}")
    return dest


def build_draco_oracle(
    draco_dir: Path, out_bin: Path, build_dir: Path, meta: dict | None = None
) -> Path:
    if not draco_dir.is_dir():
        raise FileNotFoundError(f"draco source directory not found: {draco_dir}")
    if not ORACLE_CPP.is_file():
        raise FileNotFoundError(f"draco_oracle.cpp not found: {ORACLE_CPP}")

    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        raise RuntimeError("cmake is required to build draco_oracle")
    cxx_bin = shutil.which("g++") or shutil.which("c++")
    if not cxx_bin:
        raise RuntimeError("g++ or c++ is required to build draco_oracle")

    cxx_ver = run_capture([cxx_bin, "--version"]).splitlines()[0]
    print(f"[oracle] compiler: {cxx_bin} ({cxx_ver})")
    build_dir.mkdir(parents=True, exist_ok=True)
    cmake_cmd = [
        cmake_bin,
        "-S", str(draco_dir),
        "-B", str(build_dir),
        f"-DCMAKE_BUILD_TYPE={ORACLE_BUILD_FLAGS['cmake_build_type']}",
        f"-DCMAKE_C_FLAGS={ORACLE_BUILD_FLAGS['cmake_c_flags']}",
        f"-DCMAKE_CXX_FLAGS={ORACLE_BUILD_FLAGS['cmake_cxx_flags']}",
        f"-DDRACO_TESTS={ORACLE_BUILD_FLAGS['draco_tests']}",
        f"-DDRACO_TRANSCODER_SUPPORTED={ORACLE_BUILD_FLAGS['draco_transcoder_supported']}",
    ]
    if shutil.which("ninja"):
        cmake_cmd.extend(["-G", "Ninja"])
    print(f"[oracle] configuring libdraco.a from {draco_dir}")
    run(cmake_cmd)

    jobs = str(max(1, os.cpu_count() or 2))
    target = ORACLE_BUILD_FLAGS["cmake_target"]
    print(f"[oracle] building target {target} (-j {jobs})")
    run([cmake_bin, "--build", str(build_dir), "--target", target, "-j", jobs])

    lib_path = build_dir / "libdraco.a"
    if not lib_path.is_file():
        raise FileNotFoundError(f"expected static library not produced: {lib_path}")

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_bin.parent / f".{out_bin.name}.tmp.{os.getpid()}"
    try:
        print(f"[oracle] linking {out_bin}")
        run([
            cxx_bin,
            *ORACLE_BUILD_FLAGS["cxx_flags"],
            f"-I{draco_dir / 'src'}",
            f"-I{build_dir}",
            str(ORACLE_CPP),
            str(lib_path),
            "-o", str(tmp_bin),
        ])
        tmp_bin.chmod(0o755)
        os.replace(tmp_bin, out_bin)
        if meta is not None:
            write_oracle_meta(out_bin, meta)
    finally:
        if tmp_bin.exists():
            tmp_bin.unlink()
    return out_bin


def resolve_oracle_bin(args: argparse.Namespace, pins: dict, tmp_root: Path) -> Path:
    if args.oracle_bin is not None:
        if not args.oracle_bin.is_file():
            raise FileNotFoundError(f"--oracle-bin does not exist: {args.oracle_bin}")
        print(f"[oracle] using provided {args.oracle_bin}")
        return args.oracle_bin

    cache_meta = expected_oracle_meta(pins["draco"]["commit"])
    if args.oracle_cache is not None and oracle_cache_valid(args.oracle_cache, cache_meta):
        print(f"[oracle] reusing cached {args.oracle_cache}")
        return args.oracle_cache
    if args.oracle_cache is not None and args.oracle_cache.exists():
        print(f"[oracle] cache sidecar missing/stale for {args.oracle_cache}; rebuilding")

    draco_dir = args.draco_dir
    if draco_dir is None:
        if not args.fetch:
            raise RuntimeError(
                "no oracle source specified; pass --oracle-bin, --draco-dir, or --fetch"
            )
        draco_pin = pins["draco"]
        draco_dir = ensure_sparse_checkout(
            args.cache_dir / "draco",
            draco_pin["url"],
            draco_pin["commit"],
            draco_pin["sparse_paths"],
            use_cone=False,
        )

    target_bin = args.oracle_cache if args.oracle_cache is not None else tmp_root / "draco_oracle"
    meta_to_write = cache_meta if args.oracle_cache is not None else None
    return build_draco_oracle(draco_dir, target_bin, tmp_root / "draco_build", meta=meta_to_write)


def resolve_models_dir(args: argparse.Namespace, pins: dict) -> Path:
    if args.models_dir is not None:
        if not args.models_dir.is_dir():
            raise FileNotFoundError(f"--models-dir does not exist: {args.models_dir}")
        print(f"[models] using provided {args.models_dir}")
        return args.models_dir

    if not args.fetch:
        raise RuntimeError("no models source specified; pass --models-dir or --fetch")
    assets_pin = pins["glTF-Sample-Assets"]
    assets_dir = ensure_sparse_checkout(
        args.cache_dir / "glTF-Sample-Assets",
        assets_pin["url"],
        assets_pin["commit"],
        assets_pin["sparse_paths"],
        use_cone=True,
    )
    models_dir = assets_dir / "Models"
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models/ directory missing after checkout: {models_dir}")
    return models_dir


def copy_live_draco_sources(repo_root: Path, dest_dir: Path) -> None:
    if not (repo_root / "package.blood").is_file():
        raise FileNotFoundError(f"package.blood not found in --repo-root: {repo_root}")

    def _ignore(directory: str, names: list[str]) -> set[str]:
        cur = Path(directory)
        is_root = cur.resolve() == repo_root.resolve()
        ignored: set[str] = set()
        for name in names:
            p = cur / name
            if p.is_dir():
                if name in (ROOT_EXCLUDE_DIRS if is_root else ANY_EXCLUDE_DIRS):
                    ignored.add(name)
            else:
                if name in EXCLUDE_FILES or p.suffix in EXCLUDE_SUFFIXES:
                    ignored.add(name)
        return ignored

    shutil.copytree(repo_root, dest_dir, ignore=_ignore)


def build_blood_cli(
    repo_root: Path, blood_bin: str, profile: str, ws_dir: Path, out_bin: Path
) -> Path:
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n    members: ["cli", "draco"]\n}\n',
        encoding="utf-8",
    )
    shutil.copytree(CLI_TEMPLATE_DIR, ws_dir / "cli")
    copy_live_draco_sources(repo_root, ws_dir / "draco")

    prof_flag = "--release" if profile == "release" else "--dev"
    print(f"[blood] building draco_oracle_cli ({profile}) against live {repo_root}")
    run([blood_bin, "build", "draco_oracle_cli.main", prof_flag, "-o", str(out_bin)], cwd=ws_dir)
    if not out_bin.is_file():
        raise RuntimeError(f"blood build did not produce {out_bin}")
    return out_bin


def build_and_check_wasm_smoke(
    repo_root: Path, blood_bin: str, out_wasm: Path
) -> int:
    with tempfile.TemporaryDirectory(prefix="blood_draco_wasm_") as td:
        ws_dir = Path(td)
        (ws_dir / "workspace.blood").write_text(
            'Workspace {\n    members: ["smoke", "draco"]\n}\n',
            encoding="utf-8",
        )
        shutil.copytree(WASM_SMOKE_DIR, ws_dir / "smoke")
        copy_live_draco_sources(repo_root, ws_dir / "draco")
        out_wasm.parent.mkdir(parents=True, exist_ok=True)
        if out_wasm.exists():
            out_wasm.unlink()
        print(f"[wasm] building draco_wasm_smoke -> {out_wasm}")
        run(
            [
                blood_bin,
                "build",
                "draco_wasm_smoke",
                "--target",
                "wasm32-unknown-unknown",
                "--emit",
                "cdylib",
                "--release",
                "--opt",
                "z",
                "-o",
                str(out_wasm),
            ],
            cwd=ws_dir,
        )
        if not out_wasm.is_file():
            raise RuntimeError(f"blood build did not produce {out_wasm}")
    proc = subprocess.run(
        [
            sys.executable,
            str(WASM_CHECK_SCRIPT),
            "--require-export",
            "draco_wasm_smoke_decode",
            str(out_wasm),
        ],
        text=True,
    )
    return proc.returncode


def render_markdown_summary(report: dict) -> str:
    t = report["totals"]
    lines = [
        f"## {report['repo']} Conformance Report",
        "",
        f"- Overall status: **{report['overall_status']}**",
        f"- Commit: `{report['commit']}`",
        f"- Toolchain: `{report['blood_version']}`",
        f"- Pinned `google/draco`: `{report['pinned_commits']['draco']['tag']}` "
        f"(`{report['pinned_commits']['draco']['commit'][:12]}`)",
        f"- Pinned `KhronosGroup/glTF-Sample-Assets`: "
        f"`{report['pinned_commits']['glTF-Sample-Assets']['commit'][:12]}` "
        f"({len(report['pinned_commits']['glTF-Sample-Assets']['sparse_paths'])} models)",
        "",
        "| Suite | Status | Total | Passed | Failed | Skipped | False Accepts |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["suites"]:
        lines.append(
            f"| `{s['name']}` | **{s['status']}** | {s['total']} | {s['passed']} | "
            f"{s['failed']} | {s['skipped']} | {s['false_accepts']} |"
        )
    lines.append(
        f"| **TOTAL** | **{report['overall_status']}** | **{t['total']}** | **{t['passed']}** | "
        f"**{t['failed']}** | **{t['skipped']}** | **{t['false_accepts']}** |"
    )
    for s in report["suites"]:
        vol = s.get("decoded_totals")
        if vol:
            lines.extend([
                "",
                f"- `{s['name']}` corpus: **{s['models_count']}** models, "
                f"**{s['total']}** bufferViews, **{vol['golden_bytes']:,}** decoded bytes, "
                f"**{vol['faces']:,}** faces, **{vol['points']:,}** points, "
                f"**{vol['attributes']:,}** attributes",
            ])
        for item in s.get("failures", [])[:20]:
            lines.append(f"  - FAIL `{item['name']}`: {item['reason']}")
        if len(s.get("failures", [])) > 20:
            lines.append(f"  - ... ({len(s['failures']) - 20} more)")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=SCRIPT_DIR.parent)
    ap.add_argument("--pins", type=Path, default=PINS_PATH)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=SCRIPT_DIR / ".cache")
    ap.add_argument("--draco-dir", type=Path, default=None)
    ap.add_argument("--oracle-bin", type=Path, default=None)
    ap.add_argument("--oracle-cache", type=Path, default=None)
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--telemetry-bin", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--blood-bin", default="blood")
    ap.add_argument("--build-profile", choices=("release", "dev"), default="release")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument(
        "--expected-models",
        type=int,
        default=None,
        help="Require exact model count (defaults to pinned sparse_paths count when --models-dir is omitted).",
    )
    ap.add_argument(
        "--expected-bvs",
        type=int,
        default=None,
        help="Require exact bufferView count (defaults to pinned expected_buffer_views when --models-dir is omitted).",
    )
    ap.add_argument(
        "--wasm-smoke-out",
        type=Path,
        default=None,
        help="Build conformance/wasm_smoke against live repo sources, check 0 imports, and exit.",
    )
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    if args.wasm_smoke_out is not None:
        return build_and_check_wasm_smoke(
            repo_root, args.blood_bin, args.wasm_smoke_out.resolve()
        )
    report_path = (args.report if args.report is not None else repo_root / "conformance-report.json").resolve()
    pins = load_pins(args.pins)
    blood_version = detect_blood_version(args.blood_bin)
    commit = detect_repo_commit(repo_root)

    with tempfile.TemporaryDirectory(prefix="blood_draco_conf_") as td:
        tmp_root = Path(td)
        oracle_bin = resolve_oracle_bin(args, pins, tmp_root)
        models_dir = resolve_models_dir(args, pins)

        cli_bin = build_blood_cli(
            repo_root,
            args.blood_bin,
            args.build_profile,
            tmp_root / "blood_ws",
            tmp_root / "blood_draco_cli",
        )

        extract_report_path = tmp_root / "extract_report.json"
        extract_work_dir = args.work_dir if args.work_dir is not None else tmp_root / "extract_work"
        extract_cmd = [
            sys.executable,
            str(EXTRACT_SCRIPT),
            "--models-dir", str(models_dir),
            "--work-dir", str(extract_work_dir),
            "--oracle-bin", str(oracle_bin),
            "--compare-cli", str(cli_bin),
            "--report", str(extract_report_path),
        ]
        if args.telemetry_bin is not None:
            extract_cmd.extend(["--telemetry-bin", str(args.telemetry_bin)])

        print("[verify] running extract_and_verify.py")
        proc = subprocess.run(extract_cmd, text=True)

        if not extract_report_path.is_file():
            raise RuntimeError(
                f"extract_and_verify.py did not produce report (exit={proc.returncode})"
            )
        ext = json.loads(extract_report_path.read_text(encoding="utf-8"))
        cmp_res = ext.get("compare") or {}
        total = int(cmp_res.get("total", 0))
        passed = int(cmp_res.get("passed", 0))
        failed = int(cmp_res.get("failed", 0))
        skipped = int(cmp_res.get("skipped", 0))
        false_accepts = int(cmp_res.get("false_accepts", 0))
        failures = list(cmp_res.get("failures", []))

        pinned_models = pinned_model_names(pins)
        models_count = int(ext.get("models_count", 0))
        actual_models = set(ext.get("models", []))
        expected_models = args.expected_models
        expected_bvs = args.expected_bvs
        if args.models_dir is None:
            if expected_models is None:
                expected_models = len(pinned_models)
            if expected_bvs is None:
                expected_bvs = pins["glTF-Sample-Assets"].get("expected_buffer_views")

        missing_models: list[str] = []
        if args.models_dir is None or expected_models == len(pinned_models):
            missing_models = sorted(pinned_models - actual_models)
            if missing_models:
                failures.append({
                    "name": "<corpus>",
                    "reason": f"missing pinned models: {', '.join(missing_models)}",
                })
        if expected_models is not None and models_count != expected_models:
            failures.append({
                "name": "<corpus>",
                "reason": f"model count mismatch: got {models_count}, expected {expected_models}",
            })
        if expected_bvs is not None and total != expected_bvs:
            failures.append({
                "name": "<corpus>",
                "reason": f"bufferView count mismatch: got {total}, expected {expected_bvs}",
            })

        completeness_ok = (
            not missing_models
            and (expected_models is None or models_count == expected_models)
            and (expected_bvs is None or total == expected_bvs)
        )
        suite_ok = (
            proc.returncode == 0
            and models_count > 0
            and total > 0
            and passed == total
            and failed == 0
            and skipped == 0
            and false_accepts == 0
            and ext.get("oracle_failed_count", 0) == 0
            and completeness_ok
        )
        reported_failed = failed if failed > 0 else (0 if suite_ok else max(1, len(failures)))

        suite = {
            "name": "differential_draco_v2_2",
            "status": "PASS" if suite_ok else "FAIL",
            "models_count": models_count,
            "oracle_decoded_ok": ext.get("oracle_decoded_ok", 0),
            "oracle_failed": ext.get("oracle_failed_count", 0),
            "total": total,
            "passed": passed,
            "failed": reported_failed,
            "skipped": skipped,
            "false_accepts": false_accepts,
            "decoded_totals": ext.get("totals"),
            "failures": failures,
        }
        report = {
            "repo": REPO_SLUG,
            "commit": commit,
            "blood_version": blood_version,
            "pinned_commits": pins,
            "suites": [suite],
            "totals": {
                "total": total,
                "passed": passed,
                "failed": reported_failed,
                "skipped": skipped,
                "false_accepts": false_accepts,
            },
            "overall_status": "PASS" if suite_ok else "FAIL",
        }

        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[report] wrote {report_path} (overall_status={report['overall_status']})")

        if args.summary is not None:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(render_markdown_summary(report), encoding="utf-8")
            print(f"[summary] wrote {args.summary}")

        return 0 if suite_ok else 1


if __name__ == "__main__":
    sys.exit(main())
