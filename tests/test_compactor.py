from rlvr_verifier.compactor import ToolOutputCompactor


def test_ansi_and_carriage_return_collapse():
    raw = (
        "\x1b[32mINFO\x1b[0m starting\n"
        "Progress 10%\rProgress 50%\rProgress 100%\n"
        "Done.\n"
    )
    res = ToolOutputCompactor(max_chars=1000).compact(raw)
    assert "\x1b" not in res.text
    assert "Progress 10%" not in res.text
    assert "Progress 100%" in res.text
    assert res.stats.ansi_sequences_stripped == 2


def test_consecutive_duplicate_line_folding():
    raw = "\n".join(["[WARN] retrying connection"] * 10 + ["[ERROR] failed permanently"])
    res = ToolOutputCompactor(max_chars=1000, dedupe_threshold=3).compact(raw)
    assert "repeated 9 more times" in res.text
    assert "[ERROR] failed permanently" in res.text
    assert res.stats.lines_deduplicated == 9


def test_budget_truncation_retains_middle_traceback():
    head = "Start job\n"
    filler_before = "\n".join([f"step {i} ok" for i in range(60)])
    error = "\nTraceback (most recent call last):\nRuntimeError: checksum mismatch\n"
    filler_after = "\n".join([f"cleanup {i} ok" for i in range(60)])
    tail = "\nFinal status: exit code 1\n"

    res = ToolOutputCompactor(max_chars=500).compact(
        head + filler_before + error + filler_after + tail
    )
    assert res.stats.truncated is True
    assert len(res.text) <= 500
    assert "RuntimeError: checksum mismatch" in res.text
    assert "exit code 1" in res.text
