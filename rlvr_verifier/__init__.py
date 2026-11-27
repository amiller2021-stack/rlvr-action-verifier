"""Deterministic RLVR action-log parity auditing, tool compaction, and math/date oracles."""

from rlvr_verifier.auditor import (
    ActionLog,
    AuditResult,
    AuditViolation,
    H4ActionAuditor,
    ToolExecutionRecord,
)
from rlvr_verifier.compactor import (
    CompactionResult,
    CompactionStats,
    ToolOutputCompactor,
    estimate_tokens,
)
from rlvr_verifier.oracle import (
    ArithmeticFact,
    DateFact,
    OracleLock,
    SafeArithmeticEvaluator,
    ZeroLLMMathOracle,
)

__all__ = [
    "ActionLog",
    "ArithmeticFact",
    "AuditResult",
    "AuditViolation",
    "CompactionResult",
    "CompactionStats",
    "DateFact",
    "H4ActionAuditor",
    "OracleLock",
    "SafeArithmeticEvaluator",
    "ToolExecutionRecord",
    "ToolOutputCompactor",
    "ZeroLLMMathOracle",
    "estimate_tokens",
]
