#!/usr/bin/env python3
"""Reproducible token-savings and throughput benchmark for ToolOutputCompactor."""

from __future__ import annotations

import time
from typing import Dict

from rlvr_verifier.compactor import ToolOutputCompactor


def build_synthetic_workloads() -> Dict[str, str]:
    cargo_warnings = "\n".join(
        [
            "\x1b[1;33mwarning\x1b[0m: unused variable `cache_hit` in `src/engine.rs:42`"
            for _ in range(35)
        ]
    )
    cargo_log = (
        "\x1b[1;32m   Compiling\x1b[0m core-runtime v0.4.2\n"
        + "========================================\n"
        + cargo_warnings
        + "\n\x1b[1;31merror[E0308]\x1b[0m: mismatched types in `src/engine.rs:118`\n"
        + "expected `u64`, found `usize`\n"
        + "error: could not compile `core-runtime` due to 1 previous error\n"
    )

    progress_frames = "\r".join(
        [f"Downloading model_weights.bin [{i:>3d}%] {i * 1.2:5.1f} MB/s" for i in range(1, 101)]
    )
    pip_log = (
        "Reading package lists...\n"
        "Building dependency tree...\n"
        + progress_frames
        + "\nDownload complete: model_weights.bin (120.0 MB)\n"
        + "SHA256 verified OK.\n"
    )

    pytest_noise = "\n".join(
        [f"\x1b[32mtests/test_suite.py::test_case_{i:03d} PASSED\x1b[0m" for i in range(80)]
    )
    pytest_log = (
        "========================================\n"
        "platform linux -- Python 3.11 -- pytest-8.2.0\n"
        + pytest_noise
        + "\n\x1b[31mFAILED tests/test_parity.py::test_file_write_lock - AssertionError: missing path\x1b[0m\n"
        + "Traceback (most recent call last):\n"
        + "  File \"tests/test_parity.py\", line 29, in test_file_write_lock\n"
        + "    assert res.passed is True\n"
        + "AssertionError: missing path\n"
        + "\x1b[1;31m1 failed, 80 passed in 1.42s\x1b[0m\n"
    )

    poll_log = "\n".join(
        ["[INFO] Polling worker queue... status=RUNNING"] * 60
        + ["[ERROR] Worker timed out after 30s (exit code 124)"]
    )

    return {
        "cargo_ansi_warnings": cargo_log,
        "download_cr_progress": pip_log,
        "pytest_80pass_1fail": pytest_log,
        "repetitive_poll_log": poll_log,
    }


def main() -> None:
    compactor = ToolOutputCompactor(max_chars=1500)
    workloads = build_synthetic_workloads()

    print("| Workload | Raw Chars | Compact Chars | Char Saved | Est. Token Saved | Latency (ms) |")
    print("|---|---:|---:|---:|---:|---:|")

    total_raw_tok = 0
    total_cmp_tok = 0
    for name, payload in workloads.items():
        t0 = time.perf_counter()
        result = compactor.compact(payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        s = result.stats
        total_raw_tok += s.raw_tokens_est
        total_cmp_tok += s.compacted_tokens_est
        print(
            f"| `{name}` | {s.raw_chars:,} | {s.compacted_chars:,} | "
            f"{s.char_savings_pct:.1f}% | {s.token_savings_pct:.1f}% | {dt_ms:.3f} |"
        )

    overall_tok = (1.0 - total_cmp_tok / max(1, total_raw_tok)) * 100.0
    print(f"\nOverall estimated token reduction: **{overall_tok:.1f}%**")


if __name__ == "__main__":
    main()
