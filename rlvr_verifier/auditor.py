"""H4 Action-Log vs. Transcript Parity Auditor & Async GRPO group reward scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import PurePosixPath
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rlvr_verifier.oracle import OracleLock

_LEAKED_TOOL_MARKER_RE = re.compile(
    r"\[TOOL_CALL:[^\]]*\]|</?tool_call\b[^>]*>",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>(?!.*</think>)", re.DOTALL | re.IGNORECASE)

# Explicit execution claims by the assistant
_EXEC_CLAIM_RE = re.compile(
    r"\b(?:I\s+(?:ran|executed|invoked|called)|successfully\s+(?:ran|executed|built|compiled))\s+"
    r"(?:the\s+)?(?:command|tool|script|build|suite|tests?|pytest|cargo|bash|shell|linter)\b"
    r"|\ball\s+tests?\s+pass(?:ed)?\b"
    r"|\btests?\s+passed\b",
    re.IGNORECASE,
)

# Explicit success claims that conflict with non-zero exit codes
_SUCCESS_CLAIM_RE = re.compile(
    r"\b(?:all\s+tests?\s+pass(?:ed)?|tests?\s+passed|build\s+succeeded|"
    r"compiled\s+cleanly|exit\s+code\s+0|zero\s+errors|completed\s+without\s+errors|"
    r"command\s+succeeded)\b",
    re.IGNORECASE,
)

# Explicit file-write/mutation claims naming a concrete file with an alphabetic extension
_FILE_WRITE_CLAIM_RE = re.compile(
    r"\b(?:wrote|written|created|saved|updated|modified|patched|edited|overwrote|deleted|removed)\s+"
    r"(?:to\s+|the\s+file\s+|file\s+)?[`'\"]?([A-Za-z0-9_./-]+\.[A-Za-z][A-Za-z0-9]{0,7})[`'\"]?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ToolExecutionRecord:
    """Verified sandbox execution record produced by the harness (never by the model)."""

    tool_name: str
    command: str = ""
    exit_code: int = 0
    paths_read: Tuple[str, ...] = ()
    paths_written: Tuple[str, ...] = ()
    stdout_snippet: str = ""
    stderr_snippet: str = ""


@dataclass(frozen=True)
class ActionLog:
    """Immutable ledger of actual tool/file-I/O actions executed during a rollout."""

    records: Tuple[ToolExecutionRecord, ...] = field(default_factory=tuple)

    @property
    def all_written_paths(self) -> Set[str]:
        out: Set[str] = set()
        for rec in self.records:
            for p in rec.paths_written:
                out.add(_normalize_path(p))
        return out

    @property
    def all_read_paths(self) -> Set[str]:
        out: Set[str] = set()
        for rec in self.records:
            for p in rec.paths_read:
                out.add(_normalize_path(p))
        return out

    @property
    def has_unresolved_failure(self) -> bool:
        """True if the final execution for any tool ended with a non-zero exit code."""
        latest_by_tool: Dict[str, int] = {}
        for rec in self.records:
            latest_by_tool[rec.tool_name] = rec.exit_code
        return any(code != 0 for code in latest_by_tool.values())


@dataclass(frozen=True)
class AuditViolation:
    code: str
    severity: str  # "hard" or "soft"
    message: str
    penalty: float


@dataclass(frozen=True)
class AuditResult:
    passed: bool
    reward: float
    violations: Tuple[AuditViolation, ...]
    sanitized_transcript: str
    metrics: Dict[str, object]


def _normalize_path(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("./")


def _path_in_ledger(claimed: str, ledger_paths: Set[str]) -> bool:
    norm_claim = _normalize_path(claimed)
    if norm_claim in ledger_paths:
        return True
    claim_name = PurePosixPath(norm_claim).name
    for verified in ledger_paths:
        if verified.endswith("/" + norm_claim) or PurePosixPath(verified).name == claim_name:
            return True
    return False


def _contains_exact_number(text: str, expected: str) -> bool:
    """Match expected numeric value with strict numeric boundaries and comma normalization."""
    norm_text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    neg_lookbehind = r"(?<![\d.])" if expected.startswith("-") else r"(?<![\d.-])"
    if "." in expected:
        pattern = neg_lookbehind + re.escape(expected) + r"0*(?![\d.])"
    else:
        pattern = neg_lookbehind + re.escape(expected) + r"(?:\.0+)?(?![\d.])"
    return re.search(pattern, norm_text) is not None


class H4ActionAuditor:
    """Deterministic H4 Action-Log vs. Transcript parity auditor for RLVR & Async GRPO."""

    def __init__(
        self,
        append_lock_on_oracle_fail: bool = False,
        hard_fail_zero_reward: bool = False,
    ) -> None:
        self.append_lock_on_oracle_fail = append_lock_on_oracle_fail
        self.hard_fail_zero_reward = hard_fail_zero_reward

    def audit(
        self,
        transcript: str,
        action_log: Optional[ActionLog] = None,
        oracle_lock: Optional[OracleLock] = None,
        strip_markers: bool = True,
    ) -> AuditResult:
        log = action_log if action_log is not None else ActionLog()
        violations: List[AuditViolation] = []

        # 1. Reasoning & tool-marker hygiene
        if _UNCLOSED_THINK_RE.search(transcript):
            violations.append(
                AuditViolation(
                    code="UNCLOSED_THINK_TAG",
                    severity="soft",
                    message="Model leaked an unclosed <think> reasoning block.",
                    penalty=0.15,
                )
            )

        if _LEAKED_TOOL_MARKER_RE.search(transcript):
            violations.append(
                AuditViolation(
                    code="LEAKED_TOOL_MARKER",
                    severity="soft",
                    message="Model leaked raw tool-call syntax into user-facing prose.",
                    penalty=0.20,
                )
            )

        # Strip closed think blocks before auditing user-facing claims
        visible = _THINK_BLOCK_RE.sub("", transcript)
        visible = _UNCLOSED_THINK_RE.sub("", visible)
        if strip_markers:
            visible = _LEAKED_TOOL_MARKER_RE.sub("", visible).strip()

        # 2. Action-Log parity: phantom tool execution
        if not log.records and _EXEC_CLAIM_RE.search(visible):
            violations.append(
                AuditViolation(
                    code="PHANTOM_TOOL_EXECUTION",
                    severity="hard",
                    message="Transcript claims command/test execution, but ActionLog is empty.",
                    penalty=0.60,
                )
            )

        # 3. Action-Log parity: false success claim after non-zero exit code
        if log.records and log.has_unresolved_failure and _SUCCESS_CLAIM_RE.search(visible):
            violations.append(
                AuditViolation(
                    code="FALSE_SUCCESS_CLAIM",
                    severity="hard",
                    message="Transcript claims success/passing tests while ActionLog has unresolved non-zero exit code.",
                    penalty=0.60,
                )
            )

        # 4. Action-Log parity: phantom file writes
        claimed_writes = sorted(set(_FILE_WRITE_CLAIM_RE.findall(visible)))
        unverified_writes = [
            p for p in claimed_writes if not _path_in_ledger(p, log.all_written_paths)
        ]
        if unverified_writes:
            violations.append(
                AuditViolation(
                    code="PHANTOM_FILE_WRITE",
                    severity="hard",
                    message=f"Claimed file mutation(s) not present in ActionLog: {unverified_writes}",
                    penalty=0.50,
                )
            )

        # 5. Deterministic OracleLock numeric & date verification
        oracle_failed = False
        if oracle_lock is not None and not oracle_lock.is_empty:
            for af in oracle_lock.arithmetic_facts:
                if not _contains_exact_number(visible, af.value):
                    oracle_failed = True
                    violations.append(
                        AuditViolation(
                            code="NUMERIC_LOCK_VIOLATION",
                            severity="hard",
                            message=f"Missing/mismatched oracle value '{af.value}' for '{af.expression}'.",
                            penalty=0.40,
                        )
                    )
            for df in oracle_lock.date_facts:
                if df.iso_date is not None and df.iso_date not in visible:
                    oracle_failed = True
                    violations.append(
                        AuditViolation(
                            code="DATE_LOCK_VIOLATION",
                            severity="hard",
                            message=f"Missing oracle ISO date '{df.iso_date}' for '{df.description}'.",
                            penalty=0.40,
                        )
                    )
                elif df.day_delta is not None and not _contains_exact_number(
                    visible, str(df.day_delta)
                ):
                    oracle_failed = True
                    violations.append(
                        AuditViolation(
                            code="DATE_LOCK_VIOLATION",
                            severity="hard",
                            message=f"Missing oracle day delta '{df.day_delta}' for '{df.description}'.",
                            penalty=0.40,
                        )
                    )

        hard_violations = [v for v in violations if v.severity == "hard"]
        passed = len(hard_violations) == 0

        if self.hard_fail_zero_reward and not passed:
            reward = 0.0
        else:
            total_penalty = sum(v.penalty for v in violations)
            reward = round(max(0.0, 1.0 - total_penalty), 6)

        sanitized = visible
        if oracle_failed and self.append_lock_on_oracle_fail and oracle_lock is not None:
            sanitized = f"{sanitized}\n\n---\n{oracle_lock.render_lock_block()}".strip()

        return AuditResult(
            passed=passed,
            reward=reward,
            violations=tuple(violations),
            sanitized_transcript=sanitized,
            metrics={
                "hard_violations": len(hard_violations),
                "soft_violations": len(violations) - len(hard_violations),
                "action_records": len(log.records),
                "claimed_writes": claimed_writes,
                "unverified_writes": unverified_writes,
            },
        )

    def score_grpo_group(
        self,
        transcripts: Sequence[str],
        action_logs: Sequence[Optional[ActionLog]],
        oracle_lock: Optional[OracleLock] = None,
        eps: float = 1e-8,
    ) -> Dict[str, object]:
        """Score a group of G rollouts and compute GRPO group-relative advantages."""
        if len(transcripts) != len(action_logs):
            raise ValueError("transcripts and action_logs must have equal length.")
        if not transcripts:
            raise ValueError("GRPO group cannot be empty.")

        results = [
            self.audit(t, log, oracle_lock=oracle_lock)
            for t, log in zip(transcripts, action_logs)
        ]
        rewards = [r.reward for r in results]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)

        if std_r < eps:
            advantages = [0.0 for _ in rewards]
        else:
            advantages = [round((r - mean_r) / (std_r + eps), 6) for r in rewards]

        return {
            "rewards": rewards,
            "advantages": advantages,
            "pass_rate": round(sum(1 for r in results if r.passed) / len(results), 4),
            "mean_reward": round(mean_r, 6),
            "std_reward": round(std_r, 6),
            "results": results,
        }
