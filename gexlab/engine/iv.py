"""
Implied volatility back-solver.
Newton-Raphson with Brenner-Subrahmanyam initial guess, Brent fallback.

Adapted from the author's earlier options project (its wheel_system engine).
Unchanged logic; imports point at gexlab.engine.bsm (which has no time floor).
Edge GEX Lab calls it with r = q = 0 on European BSM, a documented approximation for
American-style equity options (model v1.0).
"""

import math

from .bsm import option_price, vega, intrinsic_value, OptionType

_IV_MIN = 0.001
_IV_MAX = 5.0
_VEGA_FLOOR = 1e-10
_BRENT_RTOL = 4 * 2.220446049250313e-16   # scipy.optimize.brentq default rtol


def _brentq(f, xa: float, xb: float, xtol: float = 2e-12,
            rtol: float = _BRENT_RTOL, maxiter: int = 100) -> float:
    """
    Pure Python port of scipy.optimize.brentq (scipy/optimize/Zeros/brentq.c).
    Same iteration and stopping rule, so results match scipy bit for bit.
    Raises ValueError on a non-bracketing interval or a NaN function value,
    RuntimeError when maxiter is exhausted (scipy's disp=True behavior).
    """
    def call(x):
        fx = f(x)
        if math.isnan(fx):
            raise ValueError("The function value at x=%f is NaN." % x)
        return fx

    xpre, xcur = float(xa), float(xb)
    xblk = fblk = spre = scur = 0.0
    fpre, fcur = call(xpre), call(xcur)
    if fpre == 0:
        return xpre
    if fcur == 0:
        return xcur
    if math.copysign(1.0, fpre) == math.copysign(1.0, fcur):
        raise ValueError("f(a) and f(b) must have different signs")

    for _ in range(maxiter):
        if fpre != 0 and fcur != 0 and math.copysign(1.0, fpre) != math.copysign(1.0, fcur):
            xblk, fblk = xpre, fpre
            spre = scur = xcur - xpre
        if abs(fblk) < abs(fcur):
            xpre, xcur, xblk = xcur, xblk, xcur
            fpre, fcur, fblk = fcur, fblk, fcur

        delta = (xtol + rtol * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        if fcur == 0 or abs(sbis) < delta:
            return xcur

        if abs(spre) > delta and abs(fcur) < abs(fpre):
            try:
                if xpre == xblk:
                    stry = -fcur * (xcur - xpre) / (fcur - fpre)        # interpolate
                else:
                    dpre = (fpre - fcur) / (xpre - xcur)                # extrapolate
                    dblk = (fblk - fcur) / (xblk - xcur)
                    stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            except ZeroDivisionError:
                stry = math.nan   # C yields inf/nan here (underflowed f), which forces a bisect
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta):
                spre, scur = scur, stry                                 # good short step
            else:
                spre = scur = sbis                                      # bisect
        else:
            spre = scur = sbis                                          # bisect

        xpre, fpre = xcur, fcur
        if abs(scur) > delta:
            xcur += scur
        else:
            xcur += delta if sbis > 0 else -delta
        fcur = call(xcur)

    raise RuntimeError("Failed to converge after %d iterations, value is %s" % (maxiter, xcur))


def _initial_guess(market_price, S, K, T) -> float:
    """Brenner-Subrahmanyam ATM approximation."""
    if T <= 0:
        return 0.30
    return max(_IV_MIN, min(math.sqrt(2 * math.pi / T) * (market_price / S), _IV_MAX))


def implied_volatility(
    market_price: float, S: float, K: float, T: float, r: float,
    option_type: OptionType, q: float = 0.0,
    precision: float = 1e-6, max_iter: int = 100,
) -> float:
    """
    Back-solve IV from a market price.
    Returns NaN if price <= 0, below intrinsic, or expired.
    """
    intrinsic = intrinsic_value(S, K, option_type)
    if market_price <= 0 or market_price < intrinsic - precision or T <= 0:
        return float("nan")

    market_price = max(market_price, intrinsic + 1e-8)

    # Newton-Raphson
    sigma = _initial_guess(market_price, S, K, T)
    for _ in range(max_iter):
        price = option_price(S, K, T, r, sigma, option_type, q)
        v = vega(S, K, T, r, sigma, q) * 100.0   # convert back from per-1% to raw
        diff = price - market_price
        if abs(diff) < precision:
            return sigma
        if abs(v) < _VEGA_FLOOR:
            break
        sigma -= diff / v
        sigma = max(_IV_MIN, min(sigma, _IV_MAX))

    # Brent fallback
    try:
        def objective(s):
            return option_price(S, K, T, r, s, option_type, q) - market_price
        lo, hi = objective(_IV_MIN), objective(_IV_MAX)
        if lo > 0 or hi < 0:
            return float("nan")
        return _brentq(objective, _IV_MIN, _IV_MAX, xtol=precision, maxiter=max_iter)
    except Exception:
        return float("nan")
