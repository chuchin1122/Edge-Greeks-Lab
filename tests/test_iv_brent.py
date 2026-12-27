"""Regression tests for the pure Python Brent fallback in gexlab.engine.iv."""
import math
import sys

import pytest

from gexlab.engine import iv as ivmod
from gexlab.engine.bsm import option_price
from gexlab.engine.iv import _brentq, implied_volatility


def test_iv_module_has_no_scipy_dependency():
    assert "scipy" not in ivmod.__dict__
    src = open(ivmod.__file__, encoding="utf-8").read()
    assert "import scipy" not in src and "from scipy" not in src


def test_brentq_finds_simple_roots():
    assert _brentq(lambda x: x * x - 2.0, 0.0, 2.0, xtol=1e-12) == pytest.approx(math.sqrt(2), abs=1e-11)
    assert _brentq(math.cos, 1.0, 2.0, xtol=1e-12) == pytest.approx(math.pi / 2, abs=1e-11)


def test_brentq_endpoint_roots_returned_directly():
    assert _brentq(lambda x: x - 1.0, 1.0, 3.0) == 1.0
    assert _brentq(lambda x: x - 3.0, 1.0, 3.0) == 3.0


def test_brentq_errors_match_scipy_semantics():
    with pytest.raises(ValueError):
        _brentq(lambda x: x * x + 1.0, -1.0, 1.0)
    with pytest.raises(ValueError):
        _brentq(lambda x: float("nan"), 0.0, 1.0)
    with pytest.raises(RuntimeError):
        _brentq(lambda x: math.exp(x) - 2.0, 0.0, 5.0, xtol=1e-15, maxiter=0)


@pytest.mark.parametrize("opt", ["call", "put"])
@pytest.mark.parametrize("K", [60.0, 95.0, 100.0, 110.0, 180.0])
@pytest.mark.parametrize("T", [1 / 365, 30 / 365, 1.0])
@pytest.mark.parametrize("sigma", [0.05, 0.25, 0.8, 2.5])
def test_brent_fallback_recovers_sigma(opt, K, T, sigma):
    S = 100.0
    p = option_price(S, K, T, 0.0, sigma, opt, 0.0)
    f = lambda s: option_price(S, K, T, 0.0, s, opt, 0.0) - p
    if f(ivmod._IV_MIN) > 0 or f(ivmod._IV_MAX) < 0:
        pytest.skip("price not bracketed in the IV domain")
    root = _brentq(f, ivmod._IV_MIN, ivmod._IV_MAX, xtol=1e-6, maxiter=100)
    assert abs(f(root)) < 1e-4 or abs(root - sigma) < 1e-4


def test_brentq_survives_underflowed_function_values():
    # Deep OTM: f(_IV_MIN) underflows to ~1e-286, so the secant denominator hits 0.0.
    S, K, T = 100.0, 101.0, 7 / 365
    p = option_price(S, K, T, 0.0, 0.002, "call", 0.0)
    f = lambda s: option_price(S, K, T, 0.0, s, "call", 0.0) - p
    root = _brentq(f, ivmod._IV_MIN, ivmod._IV_MAX, xtol=1e-6, maxiter=100)
    assert root == pytest.approx(0.002, abs=1e-5)


def test_implied_volatility_boundaries_unchanged():
    assert math.isnan(implied_volatility(0.0, 100, 100, 0.1, 0.0, "call"))
    assert math.isnan(implied_volatility(-1.0, 100, 100, 0.1, 0.0, "put"))
    assert math.isnan(implied_volatility(5.0, 100, 100, 0.0, 0.0, "call"))
    assert math.isnan(implied_volatility(10.0, 100, 80, 0.1, 0.0, "call"))  # below intrinsic
    assert math.isnan(implied_volatility(150.0, 100, 100, 0.1, 0.0, "call"))  # above S, unbracketed


def test_matches_scipy_brentq_when_available():
    scipy_opt = pytest.importorskip("scipy.optimize")
    S = 100.0
    for opt in ("call", "put"):
        for K in (50.0, 90.0, 100.0, 120.0, 250.0):
            for T in (1 / 365 / 24, 7 / 365, 0.25, 3.0):
                for sigma in (0.002, 0.1, 0.4, 1.5, 4.5):
                    p = option_price(S, K, T, 0.0, sigma, opt, 0.0)
                    f = lambda s: option_price(S, K, T, 0.0, s, opt, 0.0) - p
                    if f(ivmod._IV_MIN) > 0 or f(ivmod._IV_MAX) < 0 or p <= 0:
                        continue
                    for maxiter in (100, 5):
                        try:
                            a = scipy_opt.brentq(f, ivmod._IV_MIN, ivmod._IV_MAX, xtol=1e-6, maxiter=maxiter)
                        except (RuntimeError, ValueError):
                            a = float("nan")
                        try:
                            b = _brentq(f, ivmod._IV_MIN, ivmod._IV_MAX, xtol=1e-6, maxiter=maxiter)
                        except (RuntimeError, ValueError):
                            b = float("nan")
                        assert (math.isnan(a) and math.isnan(b)) or a == b
