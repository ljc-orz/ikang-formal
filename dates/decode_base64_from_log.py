#!/usr/bin/env python3
"""Extract base64 output from a shell log and decode to a binary file.

Usage:
    python decode_base64_from_log.py 20260416.log -o decoded.bin
"""

from __future__ import annotations

import argparse
import base64
import re
from pathlib import Path


BASE64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=]+$")


def is_valid_base64(s: str) -> bool:
    """Return True if s is a strict and decodable base64 string."""
    if not s:
        return False
    if len(s) % 4 != 0:
        return False
    if not BASE64_CHARS_RE.fullmatch(s):
        return False
    try:
        base64.b64decode(s, validate=True)
        return True
    except Exception:
        return False


def extract_base64_segments(log_text: str) -> list[str]:
    """Extract base64 chunks produced by `base64 ...` commands in shell logs."""
    # Example command line:
    # (base) user@host:/path$ base64 -w 0 b64example.txt
    cmd_pattern = re.compile(
        r"(?P<prompt>\([^\n)]*\)\s+[^\n$]+\$ )base64\b[^\n]*\n"
    )

    segments: list[str] = []

    for match in cmd_pattern.finditer(log_text):
        prompt = match.group("prompt")
        output_start = match.end()
        next_prompt_pos = log_text.find(prompt, output_start)
        output_end = next_prompt_pos if next_prompt_pos != -1 else len(log_text)

        raw_output = log_text[output_start:output_end]
        compact = "".join(raw_output.split())

        if is_valid_base64(compact):
            segments.append(compact)

    return segments


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse shell log, locate base64 output, and decode to binary file."
    )
    parser.add_argument("log_file", type=Path, help="Path to shell log file")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("decoded.bin"), help="Output binary file path"
    )
    parser.add_argument(
        "-n",
        "--index",
        type=int,
        default=1,
        help="1-based index of extracted base64 segment to decode (default: 1)",
    )

    args = parser.parse_args()
    log_text = args.log_file.read_text(encoding="utf-8", errors="replace")

    segments = extract_base64_segments(log_text)
    if not segments:
        raise SystemExit("No valid base64 output found in log.")

    if args.index < 1 or args.index > len(segments):
        raise SystemExit(
            f"Invalid --index {args.index}. Valid range: 1..{len(segments)}"
        )

    selected = segments[args.index - 1]
    decoded = base64.b64decode(selected, validate=True)
    args.output.write_bytes(decoded)

    print(f"Found {len(segments)} base64 segment(s).")
    # print(f"Using segment #{args.index}: {selected}")
    print(f"Wrote {len(decoded)} bytes to: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())