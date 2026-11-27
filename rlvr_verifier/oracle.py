"""Domain-agnostic AST-safe Decimal arithmetic and calendar-safe ISO date oracle."""

from __future__ import annotations

import ast
import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import re
from typing import Dict, List, Tuple

MAX_EXPR_LENGTH = 512
MAX_AST_DEPTH = 32
MAX_EXPONENT = 1000

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")

# Matches arithmetic expressions containing numbers and operators while avoiding
# bare identifiers; ISO dates are masked prior to scanning.
_ARITH_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(\(?\s*-?\d+(?:,\d{3})*(?:\.\d+)?"
    r"(?:\s*(?:\*\*|[+\-*/%]|//)\s*\(?\s*-?\d+(?:,\d{3})*(?:\.\d+)?\s*\)?)+"
    r"\s*\)?)"
    r"(?![A-Za-z0-9_.])"
)

_DATE_OFFSET_AFTER_RE = re.compile(
    r"\b(?P<date>\d{4}-\d{2}-\d{2})\s*(?P<sign>[+-])\s*"
    r"(?P<qty>\d+)\s*(?P<unit>days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)

_DATE_PHRASE_RE = re.compile(
    r"\b(?P<qty>\d+)\s+(?P<unit>days?|weeks?|months?|years?)\s+"
    r"(?P<dir>after|before|from|prior\s+to)\s+(?P<date>\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)

_DATE_ADD_VERB_RE = re.compile(
    r"\b(?P<verb>add|subtract)\s+(?P<qty>\d+)\s+(?P<unit>days?|weeks?|months?|years?)\s+"
    r"(?:to|from)\s+(?P<date>\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)

_DATE_BETWEEN_RE = re.compile(
    r"\bdays\s+between\s+(?P<d1>\d{4}-\d{2}-\d{2})\s+and\s+(?P<d2>\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def format_decimal(val: Decimal) -> str:
    """Format Decimal cleanly without scientific notation or redundant trailing zeros."""
    if val == 0:
        return "0"
    if val == val.to_integral_value():
        return str(val.quantize(Decimal("1")))
    text = format(val.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def add_months(base: date, months: int) -> date:
    """Calendar-safe month addition that clamps day-of-month (e.g., Jan 31 + 1m -> Feb 28/29)."""
    total_months = (base.year * 12 + (base.month - 1)) + months
    year, month_idx = divmod(total_months, 12)
    month = month_idx + 1
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(base.day, max_day))


def apply_date_offset(base: date, qty: int, unit: str, sign: int = 1) -> date:
    """Apply a signed day/week/month/year offset to an ISO date."""
    u = unit.lower().rstrip("s")
    signed = qty * sign
    if u == "day":
        return base + timedelta(days=signed)
    if u == "week":
        return base + timedelta(weeks=signed)
    if u == "month":
        return add_months(base, signed)
    if u == "year":
        return add_months(base, signed * 12)
    raise ValueError(f"Unsupported date unit: {unit!r}")


class SafeArithmeticEvaluator(ast.NodeVisitor):
    """Strict AST-based Decimal arithmetic evaluator (no eval, calls, or attributes)."""

    def __init__(self, max_depth: int = MAX_AST_DEPTH, max_exp: int = MAX_EXPONENT) -> None:
        self.max_depth = max_depth
        self.max_exp = max_exp
        self._depth = 0

    def evaluate(self, expression: str) -> Decimal:
        expr = expression.strip()
        if not expr or len(expr) > MAX_EXPR_LENGTH:
            raise ValueError("Expression is empty or exceeds length limit.")
        cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)
        tree = ast.parse(cleaned, mode="eval")
        self._depth = 0
        return self.visit(tree)

    def visit(self, node: ast.AST) -> Decimal:
        self._depth += 1
        if self._depth > self.max_depth:
            raise ValueError("AST nesting depth limit exceeded.")
        try:
            return super().visit(node)
        finally:
            self._depth -= 1

    def visit_Expression(self, node: ast.Expression) -> Decimal:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Decimal:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal type: {type(node.value).__name__}")
        try:
            return Decimal(str(node.value))
        except InvalidOperation as exc:
            raise ValueError(f"Invalid numeric literal: {node.value!r}") from exc

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Decimal:
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")

    def visit_BinOp(self, node: ast.BinOp) -> Decimal:
        left = self.visit(node.left)
        right = self.visit(node.right)

        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero.")
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("Floor division by zero.")
            return left // right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("Modulo by zero.")
            return left % right
        if isinstance(node.op, ast.Pow):
            if abs(right) > self.max_exp:
                raise ValueError(f"Exponent magnitude {abs(right)} exceeds cap {self.max_exp}.")
            if right == right.to_integral_value():
                return left ** int(right)
            return Decimal(str(float(left) ** float(right)))
        raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")

    def generic_visit(self, node: ast.AST) -> Decimal:
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")


@dataclass(frozen=True)
class ArithmeticFact:
    expression: str
    value: str


@dataclass(frozen=True)
class DateFact:
    description: str
    iso_date: str | None = None
    day_delta: int | None = None


@dataclass(frozen=True)
class OracleLock:
    arithmetic_facts: Tuple[ArithmeticFact, ...] = field(default_factory=tuple)
    date_facts: Tuple[DateFact, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        return not self.arithmetic_facts and not self.date_facts

    def render_lock_block(self) -> str:
        """Render an immutable ground-truth block suitable for inference-time appending."""
        if self.is_empty:
            return ""
        lines = ["[DETERMINISTIC_ORACLE_LOCK]"]
        for af in self.arithmetic_facts:
            lines.append(f"- Arithmetic: {af.expression} = {af.value}")
        for df in self.date_facts:
            if df.iso_date is not None:
                lines.append(f"- Date: {df.description} = {df.iso_date}")
            elif df.day_delta is not None:
                lines.append(f"- Date Delta: {df.description} = {df.day_delta} days")
        return "\n".join(lines)


class ZeroLLMMathOracle:
    """Extracts and solves arithmetic expressions and calendar-offset queries deterministically."""

    def __init__(self) -> None:
        self.evaluator = SafeArithmeticEvaluator()

    def evaluate_expression(self, expression: str) -> str:
        return format_decimal(self.evaluator.evaluate(expression))

    def extract_lock(self, prompt: str) -> OracleLock:
        arith_facts = self._extract_arithmetic(prompt)
        date_facts = self._extract_dates(prompt)
        return OracleLock(
            arithmetic_facts=tuple(arith_facts),
            date_facts=tuple(date_facts),
        )

    def _extract_arithmetic(self, text: str) -> List[ArithmeticFact]:
        # Mask ISO dates so YYYY-MM-DD is never mistaken for subtraction
        masked = _ISO_DATE_RE.sub(lambda m: " " * len(m.group(0)), text)
        seen: Dict[str, ArithmeticFact] = {}

        for match in _ARITH_CANDIDATE_RE.finditer(masked):
            raw_expr = match.group(1).strip()
            # Ignore compact hyphenated ranges like "14-22" unless spaced ("14 - 22")
            if (
                "-" in raw_expr
                and not any(op in raw_expr for op in ("+", "*", "/", "%"))
                and " - " not in raw_expr
            ):
                continue
            try:
                val = self.evaluate_expression(raw_expr)
            except (ValueError, ZeroDivisionError, SyntaxError, OverflowError):
                continue
            key = re.sub(r"\s+", " ", raw_expr)
            if key not in seen:
                seen[key] = ArithmeticFact(expression=key, value=val)
        return list(seen.values())

    def _extract_dates(self, text: str) -> List[DateFact]:
        facts: List[DateFact] = []
        seen_keys = set()

        def _parse_iso(s: str) -> date | None:
            try:
                return date.fromisoformat(s)
            except ValueError:
                return None

        # 1. Explicit symbolic offsets: "2026-08-15 + 12 months"
        for m in _DATE_OFFSET_AFTER_RE.finditer(text):
            base = _parse_iso(m.group("date"))
            if base is None:
                continue
            sign = 1 if m.group("sign") == "+" else -1
            qty = int(m.group("qty"))
            unit = m.group("unit").lower()
            target = apply_date_offset(base, qty, unit, sign)
            desc = f"{base.isoformat()} {'+' if sign > 0 else '-'} {qty} {unit}"
            if (desc, target.isoformat()) not in seen_keys:
                seen_keys.add((desc, target.isoformat()))
                facts.append(DateFact(description=desc, iso_date=target.isoformat()))

        # 2. Natural-language relative phrases: "90 days after 2026-08-15"
        for m in _DATE_PHRASE_RE.finditer(text):
            base = _parse_iso(m.group("date"))
            if base is None:
                continue
            direction = m.group("dir").lower()
            sign = -1 if ("before" in direction or "prior" in direction) else 1
            qty = int(m.group("qty"))
            unit = m.group("unit").lower()
            target = apply_date_offset(base, qty, unit, sign)
            desc = f"{qty} {unit} {direction} {base.isoformat()}"
            if (desc, target.isoformat()) not in seen_keys:
                seen_keys.add((desc, target.isoformat()))
                facts.append(DateFact(description=desc, iso_date=target.isoformat()))

        # 3. Imperative phrases: "add 12 months to 2026-08-15"
        for m in _DATE_ADD_VERB_RE.finditer(text):
            base = _parse_iso(m.group("date"))
            if base is None:
                continue
            verb = m.group("verb").lower()
            sign = 1 if verb == "add" else -1
            qty = int(m.group("qty"))
            unit = m.group("unit").lower()
            target = apply_date_offset(base, qty, unit, sign)
            desc = f"{verb} {qty} {unit} ({base.isoformat()})"
            if (desc, target.isoformat()) not in seen_keys:
                seen_keys.add((desc, target.isoformat()))
                facts.append(DateFact(description=desc, iso_date=target.isoformat()))

        # 4. Day deltas: "days between 2026-01-01 and 2026-03-01"
        for m in _DATE_BETWEEN_RE.finditer(text):
            d1, d2 = _parse_iso(m.group("d1")), _parse_iso(m.group("d2"))
            if d1 is None or d2 is None:
                continue
            delta = abs((d2 - d1).days)
            desc = f"days between {d1.isoformat()} and {d2.isoformat()}"
            if (desc, delta) not in seen_keys:
                seen_keys.add((desc, delta))
                facts.append(DateFact(description=desc, day_delta=delta))

        return facts
