import pytest

from rlvr_verifier.oracle import SafeArithmeticEvaluator, ZeroLLMMathOracle


def test_decimal_precision_and_precedence():
    ev = SafeArithmeticEvaluator()
    assert str(ev.evaluate("0.1 + 0.2")) == "0.3"
    assert str(ev.evaluate("(450 + 50) / 8")) == "62.5"
    assert str(ev.evaluate("12,500,000 * 0.10")) == "1250000.00"


def test_ast_safety_blocks_code_execution_and_huge_exponents():
    ev = SafeArithmeticEvaluator()
    with pytest.raises(ValueError):
        ev.evaluate("__import__('os').system('echo pwn')")
    with pytest.raises(ValueError):
        ev.evaluate("10 ** 100000")
    with pytest.raises(ZeroDivisionError):
        ev.evaluate("42 / 0")


def test_extract_lock_solves_math_and_leap_year_dates_without_misreading_iso_dates():
    oracle = ZeroLLMMathOracle()
    prompt = (
        "Evaluate 12500000 * 0.10, add 1 month to 2024-01-31, "
        "and compute days between 2026-01-01 and 2026-01-31. Ignore Layers 14-22."
    )
    lock = oracle.extract_lock(prompt)
    assert len(lock.arithmetic_facts) == 1
    assert lock.arithmetic_facts[0].value == "1250000"

    iso_dates = {df.iso_date for df in lock.date_facts if df.iso_date}
    deltas = {df.day_delta for df in lock.date_facts if df.day_delta is not None}
    assert "2024-02-29" in iso_dates
    assert 30 in deltas
