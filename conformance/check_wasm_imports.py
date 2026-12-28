#!/usr/bin/env python3
"""Verify a compiled WebAssembly binary has zero imports, non-empty code, and
required function exports, and report raw/gzip sizes.

Parses the binary WASM module structure using only the Python standard library,
validates the header and section framing, ensures section 2 (Import) is either
absent or has count == 0, verifies section 10 (Code) has at least one body,
optionally checks required function exports in section 7 (Export), and prints
raw and gzip -9 sizes.
"""
from __future__ import annotations

import argparse
import gzip
import struct
import sys
from pathlib import Path

WASM_MAGIC = b"\x00asm"
WASM_VERSION = 1
SECTION_CUSTOM = 0
SECTION_IMPORT = 2
SECTION_EXPORT = 7
SECTION_CODE = 10
MAX_VALID_SECTION_ID = 13
# WASM section ordering: Tag (13) sits after Global (6) before Export (7);
# DataCount (12) sits after Element (9) before Code (10).
SECTION_ORDER = {
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    13: 7,
    7: 8,
    8: 9,
    9: 10,
    12: 11,
    10: 12,
    11: 13,
}


def read_uleb128(data: bytes, offset: int, limit: int) -> tuple[int, int]:
    result = 0
    shift = 0
    pos = offset
    while True:
        if pos >= limit:
            raise ValueError(f"truncated ULEB128 at offset {offset}")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            if shift == 28 and (byte & 0xF0) != 0:
                raise ValueError(f"ULEB128 overflows u32 at offset {offset}")
            return result, pos
        shift += 7
        if shift > 28:
            raise ValueError(f"ULEB128 exceeds 5 bytes at offset {offset}")


def read_name(data: bytes, offset: int, limit: int) -> tuple[str, int]:
    length, pos = read_uleb128(data, offset, limit)
    end = pos + length
    if end > limit:
        raise ValueError(f"truncated name at offset {offset}")
    try:
        name = data[pos:end].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 name at offset {offset}: {exc}") from exc
    return name, end


def skip_import_desc(data: bytes, offset: int, limit: int) -> tuple[str, int]:
    if offset >= limit:
        raise ValueError(f"truncated import descriptor at offset {offset}")
    kind = data[offset]
    pos = offset + 1
    if kind == 0x00:  # func: typeidx
        _, pos = read_uleb128(data, pos, limit)
        return "func", pos
    if kind == 0x01:  # table: reftype + limits
        if pos >= limit:
            raise ValueError(f"truncated table import at offset {offset}")
        pos += 1
        flags, pos = read_uleb128(data, pos, limit)
        _, pos = read_uleb128(data, pos, limit)
        if flags & 0x01:
            _, pos = read_uleb128(data, pos, limit)
        return "table", pos
    if kind == 0x02:  # mem: limits
        flags, pos = read_uleb128(data, pos, limit)
        _, pos = read_uleb128(data, pos, limit)
        if flags & 0x01:
            _, pos = read_uleb128(data, pos, limit)
        return "memory", pos
    if kind == 0x03:  # global: valtype + mut
        if pos + 2 > limit:
            raise ValueError(f"truncated global import at offset {offset}")
        return "global", pos + 2
    if kind == 0x04:  # tag: attribute + typeidx
        if pos >= limit:
            raise ValueError(f"truncated tag import at offset {offset}")
        pos += 1
        _, pos = read_uleb128(data, pos, limit)
        return "tag", pos
    raise ValueError(f"unknown import descriptor kind 0x{kind:02x} at offset {offset}")


def inspect_wasm(data: bytes) -> tuple[list[str], set[str], int]:
    """Validate WASM framing and return (imports, func_exports, code_count)."""
    if len(data) < 8:
        raise ValueError(f"file too short for WASM header ({len(data)} bytes)")
    if data[:4] != WASM_MAGIC:
        raise ValueError(f"bad WASM magic: {data[:4]!r}")
    (version,) = struct.unpack_from("<I", data, 4)
    if version != WASM_VERSION:
        raise ValueError(f"unsupported WASM version: {version}")

    pos = 8
    size = len(data)
    imports: list[str] = []
    func_exports: set[str] = set()
    seen_export_names: set[str] = set()
    code_count = 0
    seen_code_section = False
    last_non_custom = -1

    while pos < size:
        sec_start = pos
        sec_id = data[pos]
        pos += 1
        if sec_id > MAX_VALID_SECTION_ID:
            raise ValueError(f"unknown WASM section id {sec_id} at offset {sec_start}")
        sec_len, pos = read_uleb128(data, pos, size)
        sec_end = pos + sec_len
        if sec_end > size:
            raise ValueError(
                f"section {sec_id} at offset {sec_start} extends past EOF ({sec_end} > {size})"
            )
        if sec_id != SECTION_CUSTOM:
            rank = SECTION_ORDER[sec_id]
            if rank <= last_non_custom:
                raise ValueError(
                    f"duplicate or out-of-order section {sec_id} at offset {sec_start}"
                )
            last_non_custom = rank

        if sec_id == SECTION_IMPORT:
            count, ipos = read_uleb128(data, pos, sec_end)
            for _ in range(count):
                mod, ipos = read_name(data, ipos, sec_end)
                field, ipos = read_name(data, ipos, sec_end)
                kind, ipos = skip_import_desc(data, ipos, sec_end)
                imports.append(f"{mod}.{field} ({kind})")
            if ipos != sec_end:
                raise ValueError(
                    f"trailing bytes in import section at offset {sec_start} "
                    f"({sec_end - ipos} bytes)"
                )
        elif sec_id == SECTION_EXPORT:
            count, epos = read_uleb128(data, pos, sec_end)
            for _ in range(count):
                exp_name, epos = read_name(data, epos, sec_end)
                if exp_name in seen_export_names:
                    raise ValueError(
                        f"duplicate export name '{exp_name}' in export section at offset {sec_start}"
                    )
                seen_export_names.add(exp_name)
                if epos >= sec_end:
                    raise ValueError(
                        f"truncated export descriptor for '{exp_name}' at offset {sec_start}"
                    )
                kind = data[epos]
                epos += 1
                if kind > 0x04:
                    raise ValueError(
                        f"unknown export descriptor kind 0x{kind:02x} for '{exp_name}' "
                        f"at offset {sec_start}"
                    )
                _, epos = read_uleb128(data, epos, sec_end)
                if kind == 0x00:
                    func_exports.add(exp_name)
            if epos != sec_end:
                raise ValueError(
                    f"trailing bytes in export section at offset {sec_start} "
                    f"({sec_end - epos} bytes)"
                )
        elif sec_id == SECTION_CODE:
            seen_code_section = True
            code_count, cpos = read_uleb128(data, pos, sec_end)
            for _ in range(code_count):
                body_len, cpos = read_uleb128(data, cpos, sec_end)
                if cpos + body_len > sec_end:
                    raise ValueError(
                        f"truncated code body in section 10 at offset {sec_start}"
                    )
                cpos += body_len
            if cpos != sec_end:
                raise ValueError(
                    f"trailing bytes in code section at offset {sec_start} "
                    f"({sec_end - cpos} bytes)"
                )
        pos = sec_end

    if not seen_code_section or code_count == 0:
        raise ValueError("missing or empty code section (section 10 count must be > 0)")

    return imports, func_exports, code_count


def parse_wasm_imports(data: bytes) -> list[str]:
    imports, _, _ = inspect_wasm(data)
    return imports


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wasm_path", type=Path, help="Path to compiled .wasm binary")
    ap.add_argument(
        "--require-export",
        action="append",
        default=[],
        metavar="NAME",
        help="Require function export NAME (kind 0x00) in Export section (repeatable)",
    )
    args = ap.parse_args(argv)

    wasm_path: Path = args.wasm_path
    if not wasm_path.is_file():
        print(f"error: WASM file not found: {wasm_path}", file=sys.stderr)
        return 1
    data = wasm_path.read_bytes()
    try:
        imports, func_exports, code_count = inspect_wasm(data)
    except ValueError as exc:
        print(f"error: invalid WASM {wasm_path}: {exc}", file=sys.stderr)
        return 1

    raw_size = len(data)
    gz_size = len(gzip.compress(data, compresslevel=9))
    print(
        f"wasm: {wasm_path} raw={raw_size} bytes gzip-9={gz_size} bytes "
        f"imports={len(imports)} func_exports={len(func_exports)} code_bodies={code_count}"
    )

    failed = False
    if imports:
        print("error: unexpected WASM imports:", file=sys.stderr)
        for imp in imports:
            print(f"  - {imp}", file=sys.stderr)
        failed = True

    missing_exports = [name for name in args.require_export if name not in func_exports]
    if missing_exports:
        print("error: missing required function exports:", file=sys.stderr)
        for name in missing_exports:
            print(f"  - {name}", file=sys.stderr)
        failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
