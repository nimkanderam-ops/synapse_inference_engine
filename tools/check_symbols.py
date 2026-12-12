#!/usr/bin/env python3
"""
Verify SIMD translation unit symbol isolation.

SIMD object files (AVX2, AVX-512, NEON) must export ONLY C-ABI raw-pointer
symbols (starting with `synapse_`) and must not emit weak, COMDAT, or
C++-mangled symbols that could leak across baseline translation units via ODR.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


MANGLED_PREFIXES = ("_Z", "__Z", "?")
WEAK_OR_COMDAT_NM_TYPES = {"W", "w", "V", "v", "u"}
DEFINED_EXTERNAL_NM_TYPES = {"T", "D", "R", "B", "C", "S", "G"}
NM_LINE_RE = re.compile(r"^(?:[0-9a-fA-F]+\s+)?([A-Za-z?])\s+(.+)$")


def normalize_c_name(name: str) -> str:
    # Mach-O prefixes C symbols with a single underscore; COFF/ELF x64 do not
    # (except 32-bit x86 COFF, which is not a target here).
    if sys.platform == "darwin" and name.startswith("_") and not name.startswith("__Z"):
        return name[1:]
    return name


def is_cpp_mangled(name: str) -> bool:
    if name.startswith(MANGLED_PREFIXES):
        return True
    if "$_Z" in name or ".gnu.linkonce." in name or "::" in name:
        return True
    return False


def check_with_nm(obj_path: Path, nm_exe: str, prefix: str) -> list[str]:
    errors: list[str] = []

    res = subprocess.run(
        [nm_exe, "-a", str(obj_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return [f"{obj_path}: failed to run '{nm_exe}': {res.stderr.strip()}"]

    exported_count = 0
    for raw_line in res.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = NM_LINE_RE.match(line)
        if not match:
            continue
        sym_type, sym_name = match.group(1), match.group(2).strip()

        if sym_type in WEAK_OR_COMDAT_NM_TYPES:
            errors.append(
                f"{obj_path}: forbidden weak/COMDAT symbol '{sym_name}' (type '{sym_type}')"
            )
            continue

        if is_cpp_mangled(sym_name):
            errors.append(
                f"{obj_path}: forbidden C++-mangled/COMDAT symbol '{sym_name}' (type '{sym_type}')"
            )
            continue

        if sym_type in DEFINED_EXTERNAL_NM_TYPES:
            c_name = normalize_c_name(sym_name)
            if sym_type != "T":
                errors.append(
                    f"{obj_path}: unexpected external non-text symbol '{sym_name}' (type '{sym_type}')"
                )
            elif not c_name.startswith(prefix):
                errors.append(
                    f"{obj_path}: exported symbol '{sym_name}' does not match required prefix '{prefix}'"
                )
            else:
                exported_count += 1

    if exported_count == 0:
        errors.append(
            f"{obj_path}: expected at least one exported '{prefix}*' extern \"C\" symbol, found 0"
        )

    return errors


def check_with_dumpbin(obj_path: Path, dumpbin_exe: str, prefix: str) -> list[str]:
    errors: list[str] = []

    res = subprocess.run(
        [dumpbin_exe, "/NOLOGO", "/SYMBOLS", str(obj_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return [f"{obj_path}: failed to run '{dumpbin_exe}': {res.stderr.strip()}"]

    exported_count = 0
    for line in res.stdout.splitlines():
        if "|" not in line:
            continue
        left, right = line.split("|", 1)
        sym_name = right.strip().split()[0] if right.strip() else ""
        if not sym_name:
            continue

        if "WeakExternal" in left:
            errors.append(f"{obj_path}: forbidden WeakExternal symbol '{sym_name}'")
            continue

        if is_cpp_mangled(sym_name):
            errors.append(f"{obj_path}: forbidden C++-mangled symbol '{sym_name}'")
            continue

        if "External" in left and "UNDEF" not in left:
            if not sym_name.startswith(prefix):
                errors.append(
                    f"{obj_path}: exported symbol '{sym_name}' does not match required prefix '{prefix}'"
                )
            else:
                exported_count += 1

    # Also inspect section headers for COMDAT sections.
    hdr = subprocess.run(
        [dumpbin_exe, "/NOLOGO", "/HEADERS", str(obj_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if hdr.returncode == 0 and "COMDAT;" in hdr.stdout:
        for line in hdr.stdout.splitlines():
            if "COMDAT;" in line:
                errors.append(f"{obj_path}: forbidden COMDAT section detected ({line.strip()})")

    if exported_count == 0:
        errors.append(
            f"{obj_path}: expected at least one exported '{prefix}*' extern \"C\" symbol, found 0"
        )

    return errors


def detect_tool(requested: str, nm_path: str | None, dumpbin_path: str | None) -> tuple[str, str]:
    if requested == "nm":
        exe = nm_path or shutil.which("nm")
        if not exe:
            raise RuntimeError("Requested 'nm' tool was not found on PATH.")
        return ("nm", exe)
    if requested == "dumpbin":
        exe = dumpbin_path or shutil.which("dumpbin")
        if not exe:
            raise RuntimeError("Requested 'dumpbin' tool was not found on PATH.")
        return ("dumpbin", exe)

    if nm_path and Path(nm_path).exists():
        return ("nm", nm_path)
    if dumpbin_path and Path(dumpbin_path).exists():
        return ("dumpbin", dumpbin_path)

    nm_found = shutil.which("nm")
    if nm_found:
        return ("nm", nm_found)
    dumpbin_found = shutil.which("dumpbin")
    if dumpbin_found:
        return ("dumpbin", dumpbin_found)

    raise RuntimeError("Neither 'nm' nor 'dumpbin' was found to inspect SIMD object files.")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Verify SIMD object files export only isolated extern \"C\" symbols."
    )
    parser.add_argument("--tool", choices=("auto", "nm", "dumpbin"), default="auto")
    parser.add_argument("--nm", dest="nm_path", default=None)
    parser.add_argument("--dumpbin", dest="dumpbin_path", default=None)
    parser.add_argument("--prefix", default="synapse_")
    parser.add_argument("objects", nargs="+", help="Object files (.o / .obj) to inspect.")
    args = parser.parse_args(argv)

    try:
        kind, exe = detect_tool(args.tool, args.nm_path, args.dumpbin_path)
    except RuntimeError as exc:
        print(f"[check_symbols] ERROR: {exc}", file=sys.stderr)
        return 2

    all_errors: list[str] = []
    for obj_str in args.objects:
        obj_path = Path(obj_str)
        if not obj_path.exists():
            all_errors.append(f"{obj_path}: object file does not exist")
            continue
        if kind == "nm":
            all_errors.extend(check_with_nm(obj_path, exe, args.prefix))
        else:
            all_errors.extend(check_with_dumpbin(obj_path, exe, args.prefix))

    if all_errors:
        print("[check_symbols] SIMD symbol isolation check FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[check_symbols] OK ({len(args.objects)} SIMD object(s) verified via {os.path.basename(exe)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
