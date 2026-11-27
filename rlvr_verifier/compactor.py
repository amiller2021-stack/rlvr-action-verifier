"""Mechanical, zero-LLM tool-output compactor for RLVR rollouts and agent harnesses."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Pattern, Sequence, Tuple

# ANSI CSI, OSC, and 2-byte ESC sequences
_ANSI_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|\x1b[@-Z\\-_]"
)
# Non-printable C0/DEL control chars except \t (0x09) and \n (0x0a)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]")
# Deterministic BPE-proxy token counter (words + individual punctuation)
_TOKEN_PROXY_RE = re.compile(r"\w+|[^\w\s]")

DEFAULT_BOILERPLATE_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(r"^\s*Downloading\s+\S+.*(?:\d+%|\d+\.\d+\s*[kMG]?B/s).*$", re.IGNORECASE),
    re.compile(r"^\s*(?:Reading package lists|Building dependency tree|Reading state information)\.\.\..*$"),
    re.compile(r"^\s*[-\\|/\u2800-\u28ff]\s*(?:Loading|Waiting|Fetching|Resolving).*$", re.IGNORECASE),
    re.compile(r"^\s*[=\-#_]{20,}\s*$"),
)

_HIGH_SIGNAL_LINE_RE = re.compile(
    r"\b(?:error|failed|failure|exception|traceback|assert|panic|fatal|exit code|errno|violation)\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Fast, deterministic dependency-free token count proxy."""
    if not text:
        return 0
    return len(_TOKEN_PROXY_RE.findall(text))


@dataclass(frozen=True)
class CompactionStats:
    raw_chars: int
    compacted_chars: int
    raw_tokens_est: int
    compacted_tokens_est: int
    ansi_sequences_stripped: int
    lines_deduplicated: int
    boilerplate_lines_dropped: int
    truncated: bool

    @property
    def char_savings_pct(self) -> float:
        if self.raw_chars == 0:
            return 0.0
        return round((1.0 - self.compacted_chars / self.raw_chars) * 100.0, 2)

    @property
    def token_savings_pct(self) -> float:
        if self.raw_tokens_est == 0:
            return 0.0
        return round((1.0 - self.compacted_tokens_est / self.raw_tokens_est) * 100.0, 2)


@dataclass(frozen=True)
class CompactionResult:
    text: str
    stats: CompactionStats


class ToolOutputCompactor:
    """Deterministic pipeline: CRLF/CR collapse -> ANSI strip -> boilerplate drop -> dedupe -> budget slice."""

    def __init__(
        self,
        max_chars: int = 4000,
        dedupe_threshold: int = 3,
        extra_boilerplate: Sequence[Pattern[str]] = (),
    ) -> None:
        self.max_chars = max(200, int(max_chars))
        self.dedupe_threshold = max(2, int(dedupe_threshold))
        self.boilerplate_patterns = (*DEFAULT_BOILERPLATE_PATTERNS, *extra_boilerplate)

    def compact(self, raw_output: str) -> CompactionResult:
        raw_chars = len(raw_output)
        raw_tokens = estimate_tokens(raw_output)

        if not raw_output:
            empty_stats = CompactionStats(0, 0, 0, 0, 0, 0, 0, False)
            return CompactionResult(text="", stats=empty_stats)

        # 1. Strip ANSI escape sequences
        cleaned, ansi_count = _ANSI_RE.subn("", raw_output)

        # 2. Normalize CRLF -> LF, then resolve bare \r terminal progress-bar overwrites
        cleaned = cleaned.replace("\r\n", "\n")
        resolved_lines: List[str] = []
        for line in cleaned.split("\n"):
            if "\r" in line:
                frames = [seg for seg in line.split("\r") if seg.strip()]
                line = frames[-1] if frames else ""
            line = _CONTROL_RE.sub("", line).rstrip()
            resolved_lines.append(line)

        # 3. Drop boilerplate & collapse excessive blank runs
        filtered_lines: List[str] = []
        boilerplate_dropped = 0
        prev_blank = False
        for line in resolved_lines:
            if not line:
                if not prev_blank:
                    filtered_lines.append("")
                    prev_blank = True
                continue
            prev_blank = False
            if any(pat.search(line) for pat in self.boilerplate_patterns):
                boilerplate_dropped += 1
                continue
            filtered_lines.append(line)

        # 4. Collapse consecutive duplicate lines
        deduped_lines, lines_deduped = self._deduplicate_consecutive(filtered_lines)
        joined = "\n".join(deduped_lines).strip()

        # 5. Budgeted truncation preserving head, high-signal error lines, and tail
        truncated = False
        if len(joined) > self.max_chars:
            joined = self._budget_truncate(deduped_lines, self.max_chars)
            truncated = True

        stats = CompactionStats(
            raw_chars=raw_chars,
            compacted_chars=len(joined),
            raw_tokens_est=raw_tokens,
            compacted_tokens_est=estimate_tokens(joined),
            ansi_sequences_stripped=ansi_count,
            lines_deduplicated=lines_deduped,
            boilerplate_lines_dropped=boilerplate_dropped,
            truncated=truncated,
        )
        return CompactionResult(text=joined, stats=stats)

    def _deduplicate_consecutive(self, lines: List[str]) -> Tuple[List[str], int]:
        if not lines:
            return [], 0
        out: List[str] = []
        deduped = 0
        i = 0
        n = len(lines)
        while i < n:
            j = i + 1
            while j < n and lines[j] == lines[i]:
                j += 1
            run_len = j - i
            if run_len >= self.dedupe_threshold and lines[i] != "":
                out.append(lines[i])
                out.append(f"... [repeated {run_len - 1} more times]")
                deduped += run_len - 1
            else:
                out.extend(lines[i:j])
            i = j
        return out, deduped

    def _budget_truncate(self, lines: List[str], budget: int) -> str:
        """Preserve head context, error/traceback lines from middle, and tail summary."""
        head_budget = int(budget * 0.30)
        tail_budget = int(budget * 0.45)
        mid_budget = max(0, budget - head_budget - tail_budget - 64)

        head_lines: List[str] = []
        used = 0
        head_idx = 0
        for idx, line in enumerate(lines):
            if used + len(line) + 1 > head_budget:
                break
            head_lines.append(line)
            used += len(line) + 1
            head_idx = idx + 1

        tail_lines: List[str] = []
        used = 0
        tail_start = len(lines)
        for idx in range(len(lines) - 1, head_idx - 1, -1):
            line = lines[idx]
            if used + len(line) + 1 > tail_budget:
                break
            tail_lines.append(line)
            used += len(line) + 1
            tail_start = idx
        tail_lines.reverse()

        # Extract high-signal middle lines (errors/tracebacks) within remaining budget
        mid_signal: List[str] = []
        mid_used = 0
        omitted_mid = 0
        for line in lines[head_idx:tail_start]:
            if _HIGH_SIGNAL_LINE_RE.search(line) and (mid_used + len(line) + 1 <= mid_budget):
                mid_signal.append(line)
                mid_used += len(line) + 1
            else:
                omitted_mid += 1

        parts: List[str] = []
        if head_lines:
            parts.append("\n".join(head_lines))
        if mid_signal:
            parts.append(f"... [compacted {omitted_mid} non-error lines; retained key diagnostics] ...")
            parts.append("\n".join(mid_signal))
        else:
            parts.append(f"... [compacted {max(0, tail_start - head_idx)} middle lines] ...")
        if tail_lines:
            parts.append("\n".join(tail_lines))

        result = "\n".join(parts).strip()
        if len(result) > budget:
            return result[: max(0, budget - 18)].rstrip() + "\n... [truncated]"
        return result
