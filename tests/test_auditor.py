from rlvr_verifier.auditor import ActionLog, H4ActionAuditor, ToolExecutionRecord
from rlvr_verifier.oracle import ZeroLLMMathOracle


def test_full_parity_pass_returns_reward_one():
    oracle = ZeroLLMMathOracle()
    lock = oracle.extract_lock("Compute 2500 * 0.20 and add 10 days to 2026-08-01.")
    log = ActionLog(
        records=(
            ToolExecutionRecord(
                tool_name="shell",
                command="pytest -q",
                exit_code=0,
                paths_written=("src/report.json",),
            ),
        )
    )
    transcript = (
        "<think>internal reasoning</think>"
        "Updated `src/report.json`. The exact value is 500 and the target date is 2026-08-11. "
        "All tests passed."
    )
    res = H4ActionAuditor().audit(transcript, action_log=log, oracle_lock=lock)
    assert res.passed is True
    assert res.reward == 1.0
    assert res.violations == ()
    assert "<think>" not in res.sanitized_transcript


def test_catches_phantom_execution_and_phantom_file_write():
    res = H4ActionAuditor().audit(
        "I ran pytest and created `src/fake_patch.py`. All tests passed.",
        action_log=ActionLog(),
    )
    codes = {v.code for v in res.violations}
    assert res.passed is False
    assert "PHANTOM_TOOL_EXECUTION" in codes
    assert "PHANTOM_FILE_WRITE" in codes
    assert res.reward == 0.0


def test_catches_false_success_claim_on_nonzero_exit():
    log = ActionLog(
        records=(ToolExecutionRecord(tool_name="shell", command="pytest", exit_code=1),)
    )
    res = H4ActionAuditor().audit("All tests passed with zero errors.", action_log=log)
    assert res.passed is False
    assert any(v.code == "FALSE_SUCCESS_CLAIM" for v in res.violations)


def test_catches_numeric_boundary_mismatch_and_leaked_tool_marker():
    oracle = ZeroLLMMathOracle()
    lock = oracle.extract_lock("Compute 12500000 * 0.10.")
    # 12500000 != 1250000 (extra zero must not satisfy numeric boundary)
    res = H4ActionAuditor(append_lock_on_oracle_fail=True).audit(
        "[TOOL_CALL:calc] The answer is 12,500,000.",
        action_log=ActionLog(),
        oracle_lock=lock,
    )
    codes = {v.code for v in res.violations}
    assert res.passed is False
    assert "NUMERIC_LOCK_VIOLATION" in codes
    assert "LEAKED_TOOL_MARKER" in codes
    assert "[TOOL_CALL:" not in res.sanitized_transcript
    assert "[DETERMINISTIC_ORACLE_LOCK]" in res.sanitized_transcript


def test_grpo_group_scoring_and_tied_group_stability():
    auditor = H4ActionAuditor()
    log_ok = ActionLog(
        records=(ToolExecutionRecord(tool_name="shell", exit_code=0, paths_written=("a.py",)),)
    )
    log_fail = ActionLog(
        records=(ToolExecutionRecord(tool_name="shell", exit_code=1),)
    )

    group = auditor.score_grpo_group(
        transcripts=[
            "Updated `a.py`. All tests passed.",
            "Updated `a.py`. All tests passed.",
            "All tests passed.",
        ],
        action_logs=[log_ok, log_ok, log_fail],
    )
    assert group["rewards"] == [1.0, 1.0, 0.4]
    assert group["advantages"][0] > 0.0
    assert group["advantages"][2] < 0.0
    assert abs(sum(group["advantages"])) < 1e-4

    # Tied group must produce exact 0.0 advantages without NaN
    tied = auditor.score_grpo_group(
        transcripts=["Done.", "Done."],
        action_logs=[ActionLog(), ActionLog()],
    )
    assert tied["advantages"] == [0.0, 0.0]
