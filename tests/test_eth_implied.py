"""Unit tests for non-RTH SPX ETH / ES-implied derivation and Schwab futures_quote."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from gexlab import config, contour_adapter, futures, heatmap, service
from gexlab.engine import gex as G
from gexlab.engine.calendar import TradingCalendar
from gexlab.models import Chain, Contract, Spot
from gexlab.sources import schwab
from gexlab.sources.base import SourceError

UTC = timezone.utc
CAL = TradingCalendar.weekdays(date(2026, 12, 1), date(2026, 12, 31))
# 2026-12-18 19:00 ET (2026-12-19 00:00 UTC): Friday evening ETH after 16:00 ET close.
ETH_NOW = datetime(2026, 12, 19, 0, 0, 0, tzinfo=UTC)
# Last RTH frame captured at 15:59 ET (20:59 UTC) while 12/18 0DTE is still alive.
CLOSE_TS = datetime(2026, 12, 18, 20, 59, 0, tzinfo=UTC)


def _base_spx_chain() -> Chain:
    d0 = date(2026, 12, 18)  # already settled by ETH_NOW
    d1 = date(2026, 12, 21)  # next session expiry, still alive
    contracts = [
        Contract(
            symbol="SPXW261218C06000000",
            root="SPXW",
            expiry=d0,
            settlement="PM",
            strike=6000.0,
            type="call",
            multiplier=100,
            oi=5000,
            iv=0.18,
            valid=True,
        ),
        Contract(
            symbol="SPXW261221C06000000",
            root="SPXW",
            expiry=d1,
            settlement="PM",
            strike=6000.0,
            type="call",
            multiplier=100,
            oi=4000,
            iv=0.16,
            valid=True,
        ),
        Contract(
            symbol="SPXW261221P05950000",
            root="SPXW",
            expiry=d1,
            settlement="PM",
            strike=5950.0,
            type="put",
            multiplier=100,
            oi=3500,
            iv=0.17,
            valid=True,
        ),
    ]
    finalized = G.finalize(contracts, 6000.0, CLOSE_TS, CAL)
    return Chain(
        ticker="SPX",
        as_of=CLOSE_TS,
        spot=Spot(price=6000.0, ts=CLOSE_TS, source="schwab", basis="regular_close"),
        feed="schwab",
        contracts=finalized,
        oi_date="2026-12-17",
        raw_hash="base-spx-hash-1",
        valuation_ts=CLOSE_TS,
        oi_source="schwab",
    )


def _reset_eth_state():
    service._ETH_BASIS.clear()
    service._ETH_CHAINS.clear()
    service._CHAINS.clear()
    service._LEVEL_CACHE.clear()
    schwab._FAILS.clear()


def test_schwab_futures_quote_fallback_and_isolated_cooldown(monkeypatch):
    _reset_eth_state()
    ts_ms = int(ETH_NOW.timestamp() * 1000)
    calls: list[str] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    class _FakeClient:
        def quotes(self, sym: str, fields: str = "quote"):
            calls.append(sym)
            if sym == "/ESH27":
                return _FakeResp(400, {})
            return _FakeResp(
                200,
                {"/ES": {"quote": {"mark": 6045.5, "quoteTime": ts_ms}}},
            )

    monkeypatch.setattr(schwab, "_creds_or_raise", lambda: SimpleNamespace())
    monkeypatch.setattr(schwab, "_client", lambda _creds: _FakeClient())

    used_sym, spot = schwab.futures_quote("/ESH27", fallback="/ES", scope="ES_ETH")
    assert calls == ["/ESH27", "/ES"]
    assert used_sym == "/ES"
    assert spot.price == pytest.approx(6045.5)
    assert spot.basis == "eth_es_implied"
    assert not schwab.cooling_down("SPX")
    assert not schwab.cooling_down("ES_ETH")

    # Failure cools down ES_ETH only, never SPX option chains.
    class _FailClient:
        def quotes(self, sym: str, fields: str = "quote"):
            return _FakeResp(403, {})

    monkeypatch.setattr(schwab, "_client", lambda _creds: _FailClient())
    with pytest.raises(SourceError):
        schwab.futures_quote("/ESH27", fallback="/ES", scope="ES_ETH")
    assert schwab.cooling_down("ES_ETH") is True
    assert schwab.cooling_down("SPX") is False


def test_eth_derivation_recomputes_gex_drops_expired_0dte_and_preserves_base(monkeypatch):
    _reset_eth_state()
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)

    base = _base_spx_chain()
    assert len(base.contracts) == 3  # includes 12/18 0DTE at close

    front = futures.front_contract("SPX", date(2026, 12, 18))
    service._record_eth_basis("SPX", front.symbol, 20.0, source="rth_close_anchor", as_of=CLOSE_TS)

    es_spot = Spot(price=6050.0, ts=ETH_NOW - timedelta(seconds=10), source="schwab_es_eth", basis="eth_es_implied")
    monkeypatch.setattr(schwab, "futures_quote", lambda sym, fallback="/ES", scope="ES_ETH": (sym, es_spot))

    derived = service._derive_eth_chain(base, CAL, ETH_NOW)
    assert derived is not None
    assert derived.session_mode == "eth_es_implied"
    assert derived.spot.price == pytest.approx(6030.0)
    assert derived.spot.basis == "eth_es_implied"
    assert derived.eth_implied == {
        "futures_symbol": front.symbol,
        "futures_price": 6050.0,
        "basis": 20.0,
        "basis_source": "rth_close_anchor",
        "implied_spot": 6030.0,
        "quote_ts": "2026-12-18T23:59:50Z",
    }
    # Expired 2026-12-18 0DTE contract is naturally dropped by G.finalize at ETH_NOW.
    assert [c.expiry for c in derived.contracts] == [date(2026, 12, 21), date(2026, 12, 21)]
    # Original base chain is untouched (still 3 contracts, original close spot).
    assert len(base.contracts) == 3
    assert base.spot.price == pytest.approx(6000.0)

    # contour_adapter passes through read-only ETH metadata without altering aggregation.
    mat = contour_adapter.matrix_from_chain(derived, positions="oi", range_pct=5.0)
    assert mat["session_mode"] == "eth_es_implied"
    assert mat["eth_implied"]["implied_spot"] == pytest.approx(6030.0)
    assert mat["expirations"] == ["2026-12-21"]


def test_eth_guardrails_fall_back_silently_to_closed_view(monkeypatch):
    _reset_eth_state()
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)

    base = _base_spx_chain()
    front = futures.front_contract("SPX", date(2026, 12, 18))

    # 1. No basis anchor & quarterly_quotes unavailable -> None.
    monkeypatch.setattr(schwab, "quarterly_quotes", lambda *a, **k: (_ for _ in ()).throw(SourceError("no quotes")))
    assert service._derive_eth_chain(base, CAL, ETH_NOW) is None

    # 2. Stale /ES quote (> ETH_QUOTE_MAX_AGE_S) -> None.
    service._record_eth_basis("SPX", front.symbol, 20.0, source="rth_close_anchor", as_of=CLOSE_TS)
    stale_es = Spot(price=6050.0, ts=ETH_NOW - timedelta(seconds=config.ETH_QUOTE_MAX_AGE_S + 30),
                    source="schwab_es_eth", basis="eth_es_implied")
    monkeypatch.setattr(schwab, "futures_quote", lambda sym, fallback="/ES", scope="ES_ETH": (sym, stale_es))
    assert service._derive_eth_chain(base, CAL, ETH_NOW) is None

    # 3. Deviation > 15% from base spot -> None.
    wild_es = Spot(price=7500.0, ts=ETH_NOW - timedelta(seconds=5), source="schwab_es_eth", basis="eth_es_implied")
    monkeypatch.setattr(schwab, "futures_quote", lambda sym, fallback="/ES", scope="ES_ETH": (sym, wild_es))
    assert service._derive_eth_chain(base, CAL, ETH_NOW) is None

    # 4. Rollover invalidates old contract basis anchor.
    old_contract = futures.contract_for("SPX", 2026, 9)
    service._ETH_BASIS.clear()
    service._record_eth_basis("SPX", old_contract.symbol, 15.0, source="rth_close_anchor", as_of=CLOSE_TS)
    assert service._get_eth_basis("SPX", front, 6000.0, ETH_NOW, CAL) is None
    assert ("SPX", old_contract.symbol) not in service._ETH_BASIS


def test_eth_cached_chain_and_build_map_never_write_recorder_or_heatmap(monkeypatch):
    _reset_eth_state()
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)
    monkeypatch.setattr(service, "utc_now", lambda: ETH_NOW)
    monkeypatch.setattr(service, "get_calendar", lambda _now=None: CAL)

    base = _base_spx_chain()
    service._CHAINS["SPX"] = service._Entry(base)
    front = futures.front_contract("SPX", date(2026, 12, 18))
    service._record_eth_basis("SPX", front.symbol, 20.0, source="rth_close_anchor", as_of=CLOSE_TS)
    es_spot = Spot(price=6040.0, ts=ETH_NOW - timedelta(seconds=5), source="schwab_es_eth", basis="eth_es_implied")
    monkeypatch.setattr(schwab, "futures_quote", lambda sym, fallback="/ES", scope="ES_ETH": (sym, es_spot))

    side_effects = {"log_levels": 0, "observe": 0}
    monkeypatch.setattr(service, "_log_levels", lambda *a, **k: side_effects.__setitem__("log_levels", side_effects["log_levels"] + 1))
    monkeypatch.setattr(heatmap, "observe", lambda *a, **k: side_effects.__setitem__("observe", side_effects["observe"] + 1))
    monkeypatch.setattr(service, "_magnitude", lambda *a, **k: None)
    monkeypatch.setattr(service, "frozen_today", lambda *a, **k: None)

    out = service.build_map("SPX", None, signed=True, positions="oi")
    assert out["feed"]["market_open"] is False
    assert out["feed"]["session_mode"] == "eth_es_implied"
    assert out["feed"]["eth_implied"]["implied_spot"] == pytest.approx(6020.0)
    assert out["spot"]["price"] == pytest.approx(6020.0)
    assert out["spot"]["basis"] == "eth_es_implied"
    assert out["valuation"]["basis"] == "eth_es_implied"
    assert any("ETH / ES-implied mode" in w for w in out["warnings"])
    assert side_effects == {"log_levels": 0, "observe": 0}


def _zero_oi_overnight_chain() -> Chain:
    d0 = date(2026, 12, 18)  # already settled at ETH_NOW, still has leftover OI
    d1 = date(2026, 12, 21)  # unexpired, but Schwab reset OI to 0 overnight
    contracts = [
        Contract(
            symbol="SPXW261218C06000000",
            root="SPXW",
            expiry=d0,
            settlement="PM",
            strike=6000.0,
            type="call",
            multiplier=100,
            oi=5000,
            iv=0.18,
            valid=True,
        ),
        Contract(
            symbol="SPXW261221C06000000",
            root="SPXW",
            expiry=d1,
            settlement="PM",
            strike=6000.0,
            type="call",
            multiplier=100,
            oi=0,
            iv=0.16,
            valid=True,
        ),
    ]
    finalized = G.finalize(contracts, 6000.0, CLOSE_TS, CAL)
    return Chain(
        ticker="SPX",
        as_of=ETH_NOW,
        spot=Spot(price=6000.0, ts=ETH_NOW, source="schwab", basis="regular_close"),
        feed="schwab",
        contracts=finalized,
        oi_date="2026-12-17",
        raw_hash="overnight-zero-oi-hash",
        valuation_ts=CLOSE_TS,
        oi_source="schwab",
    )


def test_eth_cold_start_loads_persisted_base_when_overnight_oi_zero(monkeypatch, tmp_path):
    _reset_eth_state()
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)

    front = futures.front_contract("SPX", date(2026, 12, 18))
    base = _base_spx_chain()
    service._record_eth_basis("SPX", front.symbol, 22.5, source="rth_close_anchor", as_of=CLOSE_TS, persist=False)
    service._save_eth_base(base, CAL, CLOSE_TS)

    # Simulate cold start: wipe all in-memory caches and basis anchors.
    _reset_eth_state()
    overnight = _zero_oi_overnight_chain()
    es_spot = Spot(price=6052.5, ts=ETH_NOW - timedelta(seconds=5), source="schwab_es_eth", basis="eth_es_implied")
    monkeypatch.setattr(schwab, "futures_quote", lambda sym, fallback="/ES", scope="ES_ETH": (sym, es_spot))

    derived = service._derive_eth_chain(overnight, CAL, ETH_NOW)
    assert derived is not None
    assert derived.session_mode == "eth_es_implied"
    assert derived.spot.price == pytest.approx(6030.0)
    assert derived.eth_implied["basis"] == pytest.approx(22.5)
    assert derived.eth_implied["basis_source"] == "rth_close_anchor"
    assert all(c.expiry == date(2026, 12, 21) and (c.oi or 0) > 0 for c in derived.contracts)
    assert any(abs(c.gex or 0.0) > 0 for c in derived.contracts)
    assert any("persisted RTH snapshot" in w for w in derived.warnings)


def test_eth_cold_start_returns_none_without_persisted_base_and_zero_oi(monkeypatch, tmp_path):
    _reset_eth_state()
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)

    overnight = _zero_oi_overnight_chain()
    es_called = {"n": 0}
    monkeypatch.setattr(
        schwab,
        "futures_quote",
        lambda *a, **k: (es_called.__setitem__("n", es_called["n"] + 1), None),
    )

    assert service._derive_eth_chain(overnight, CAL, ETH_NOW) is None
    assert es_called["n"] == 0


def test_eth_base_atomic_persistence_skips_zero_oi_and_preserves_valid_file(monkeypatch, tmp_path):
    _reset_eth_state()
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")

    path = service._eth_base_path("SPX")
    assert not path.exists()

    # Valid RTH chain persists cleanly with basis anchor.
    front = futures.front_contract("SPX", date(2026, 12, 18))
    service._record_eth_basis("SPX", front.symbol, 19.25, source="rth_close_anchor", as_of=CLOSE_TS, persist=False)
    service._save_eth_base(_base_spx_chain(), CAL, CLOSE_TS)
    assert path.is_file()
    saved_text = path.read_text(encoding="utf-8")
    assert '"rth_close_anchor"' in saved_text
    assert '"19.25"' not in saved_text  # JSON number, not string
    assert "19.25" in saved_text

    # Overnight zero-OI chain must NOT overwrite the valid persisted base file.
    service._save_eth_base(_zero_oi_overnight_chain(), CAL, ETH_NOW)
    assert path.read_text(encoding="utf-8") == saved_text


def test_stale_cross_day_rth_anchor_discarded_and_overwritten_by_parity_fallback(monkeypatch, tmp_path):
    _reset_eth_state()
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)

    # Dec 22 close chain with an older Dec 18 rth_close_anchor persisted on disk.
    dec22_close = datetime(2026, 12, 22, 21, 0, 0, tzinfo=UTC)
    dec22_eth = datetime(2026, 12, 23, 0, 0, 0, tzinfo=UTC)
    front = futures.front_contract("SPX", date(2026, 12, 22))
    d_alive = date(2026, 12, 23)
    contracts = G.finalize(
        [Contract(symbol="SPXW261223C06000000", root="SPXW", expiry=d_alive, settlement="PM",
                  strike=6000.0, type="call", multiplier=100, oi=2000, iv=0.16, valid=True)],
        6000.0, dec22_close, CAL,
    )
    base_dec22 = Chain(
        ticker="SPX", as_of=dec22_close,
        spot=Spot(price=6000.0, ts=dec22_close, source="schwab", basis="regular_close"),
        feed="schwab", contracts=contracts, oi_date="2026-12-21",
        raw_hash="dec22-hash", valuation_ts=dec22_close, oi_source="schwab",
    )
    service._record_eth_basis("SPX", front.symbol, 62.91, source="rth_close_anchor", as_of=CLOSE_TS, persist=False)
    service._save_eth_base(base_dec22, CAL, dec22_close)

    # 1. _load_eth_base discards stale Dec 18 anchor when base spot is Dec 22.
    _reset_eth_state()
    loaded = service._load_eth_base("SPX", CAL, dec22_eth)
    assert loaded is not None
    assert ("SPX", front.symbol) not in service._ETH_BASIS

    # 2. In-memory stale rth_close_anchor is discarded by _get_eth_basis and falls back to parity_block().
    service._record_eth_basis("SPX", front.symbol, 62.91, source="rth_close_anchor", as_of=CLOSE_TS, persist=False)
    monkeypatch.setattr(schwab, "quarterly_quotes", lambda *a, **k: (
        Spot(price=6000.0, ts=dec22_close, source="schwab", basis="regular_close"),
        {f"SPX{front.expiry:%y%m%d}C06000000": {"latestQuote": {"bp": 100.0, "ap": 101.0}},
         f"SPX{front.expiry:%y%m%d}P06000000": {"latestQuote": {"bp": 66.0, "ap": 67.0}}},
    ))
    monkeypatch.setattr(futures, "parity_block", lambda *a, **k: {"available": True, "basis": 34.05, "spread": 0.25})
    got = service._get_eth_basis("SPX", front, 6000.0, dec22_eth, CAL, base_spot_ts=dec22_close)
    assert got == (pytest.approx(34.05), "parity_fallback")
    assert service._ETH_BASIS[("SPX", front.symbol)]["source"] == "parity_fallback"

    # 3. Stale rth_close_anchor can be directly overwritten by a valid post-close parity_fallback.
    service._ETH_BASIS.clear()
    service._record_eth_basis("SPX", front.symbol, 62.91, source="rth_close_anchor", as_of=CLOSE_TS, persist=False)
    service._record_eth_basis("SPX", front.symbol, 33.92, source="parity_fallback", as_of=dec22_eth, persist=False, cal=CAL, base_spot_ts=dec22_close)
    assert service._ETH_BASIS[("SPX", front.symbol)]["basis"] == pytest.approx(33.92)
    assert service._ETH_BASIS[("SPX", front.symbol)]["source"] == "parity_fallback"


def test_early_close_eth_falls_back_to_parity_and_keeps_same_day_rth_anchor(monkeypatch):
    _reset_eth_state()
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)

    early_cal = TradingCalendar.from_alpaca([
        {"date": "2026-12-23", "open": "09:30", "close": "16:00"},
        {"date": "2026-12-24", "open": "09:30", "close": "13:00"},
        {"date": "2026-12-28", "open": "09:30", "close": "16:00"},
    ])
    dec23_rth = datetime(2026, 12, 23, 20, 55, 0, tzinfo=UTC)
    dec24_rth = datetime(2026, 12, 24, 17, 30, 0, tzinfo=UTC)   # 12:30 ET before 13:00 ET early close
    dec24_eth = datetime(2026, 12, 24, 19, 30, 0, tzinfo=UTC)   # 14:30 ET after 13:00 ET early close
    front = futures.front_contract("SPX", date(2026, 12, 24))

    # Stale Dec 23 anchor is discarded after Dec 24 13:00 ET early close and falls back to parity.
    service._record_eth_basis("SPX", front.symbol, 62.91, source="rth_close_anchor", as_of=dec23_rth, persist=False)
    monkeypatch.setattr(schwab, "quarterly_quotes", lambda *a, **k: (
        Spot(price=6000.0, ts=dec24_eth, source="schwab", basis="regular_close"), {},
    ))
    monkeypatch.setattr(futures, "parity_block", lambda *a, **k: {"available": True, "basis": 33.92})
    got = service._get_eth_basis("SPX", front, 6000.0, dec24_eth, early_cal)
    assert got == (pytest.approx(33.92), "parity_fallback")

    # Fresh same-day Dec 24 RTH anchor (12:30 ET) is preserved after 13:00 ET close and blocks parity_fallback overwrite.
    service._ETH_BASIS.clear()
    service._record_eth_basis("SPX", front.symbol, 34.05, source="rth_close_anchor", as_of=dec24_rth, persist=False, cal=early_cal)
    service._record_eth_basis("SPX", front.symbol, 45.0, source="parity_fallback", as_of=dec24_eth, persist=False, cal=early_cal)
    assert service._ETH_BASIS[("SPX", front.symbol)]["basis"] == pytest.approx(34.05)
    assert service._ETH_BASIS[("SPX", front.symbol)]["source"] == "rth_close_anchor"
    assert service._get_eth_basis("SPX", front, 6000.0, dec24_eth, early_cal) == (pytest.approx(34.05), "rth_close_anchor")


def test_futures_view_rejects_noisy_spread_and_preserves_rth_anchor_in_eth(monkeypatch, tmp_path):
    _reset_eth_state()
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)
    monkeypatch.setattr(service, "source_pref", lambda _ticker: "schwab")
    monkeypatch.setattr(service, "load_credentials", lambda: None)

    early_cal = TradingCalendar.from_alpaca([
        {"date": "2026-12-23", "open": "09:30", "close": "16:00"},
        {"date": "2026-12-24", "open": "09:30", "close": "13:00"},
        {"date": "2026-12-28", "open": "09:30", "close": "16:00"},
    ])
    dec24_rth = datetime(2026, 12, 24, 17, 59, 0, tzinfo=UTC)   # 12:59:00 ET before 13:00 ET close
    dec24_eth = datetime(2026, 12, 24, 19, 30, 0, tzinfo=UTC)   # 14:30:00 ET after 13:00 ET close
    front = futures.front_contract("SPX", date(2026, 12, 24))

    base_spot = Spot(price=7430.92, ts=dec24_rth, source="schwab", basis="live")
    base_chain = Chain(
        ticker="SPX", as_of=dec24_rth, spot=base_spot, feed="schwab",
        contracts=G.finalize(
            [Contract(symbol="SPXW261228C07430000", root="SPXW", expiry=date(2026, 12, 28),
                      settlement="PM", strike=7430.0, type="call", multiplier=100, oi=2000, iv=0.16, valid=True)],
            7430.92, dec24_rth, early_cal,
        ),
        oi_date="2026-12-23", raw_hash="dec24-hash", valuation_ts=dec24_rth, oi_source="schwab",
    )
    service._CHAINS["SPX"] = service._Entry(base_chain)
    monkeypatch.setattr(service, "cached_chain", lambda _t: (base_chain, service._CHAINS["SPX"], False))
    monkeypatch.setattr(service, "get_calendar", lambda _now=None: early_cal)
    monkeypatch.setattr(schwab, "quarterly_quotes", lambda *a, **k: (base_spot, {}))

    # 1. Wide spread during RTH must NOT write rth_close_anchor.
    monkeypatch.setattr(service, "utc_now", lambda: dec24_rth)
    monkeypatch.setattr(futures, "build", lambda *a, **k: {
        "available": True,
        "reason": None,
        "basis": {"value": 62.91, "source": "parity", "label": "parity estimate"},
        "convert": {"ratio": 1.0, "basis": 62.91, "tick": config.FUTURES_TICK},
        "warnings": [],
        "parity": {"available": True, "basis": 62.91, "spread": 8.5, "index_spot": 7430.92},
    })
    service.futures_view("SPX")
    assert ("SPX", front.symbol) not in service._ETH_BASIS

    # 2. Seed valid Dec 24 RTH close anchor (+62.91) and persist it.
    service._record_eth_basis("SPX", front.symbol, 62.91, source="rth_close_anchor", as_of=dec24_rth, persist=False, cal=early_cal)
    service._save_eth_base(base_chain, early_cal, dec24_rth)
    path = service._eth_base_path("SPX")
    assert "62.91" in path.read_text(encoding="utf-8")

    # 3. Clean post-close parity (live options minus frozen spot: +35.64 after a 27 pt ETH drop)
    # must NOT overwrite the same-day rth_close_anchor, and futures_view aligns to +62.91.
    monkeypatch.setattr(service, "utc_now", lambda: dec24_eth)
    monkeypatch.setattr(futures, "build", lambda *a, **k: {
        "available": True,
        "reason": None,
        "basis": {"value": 35.64, "source": "parity", "label": "parity estimate"},
        "convert": {"ratio": 1.0, "basis": 35.64, "tick": config.FUTURES_TICK},
        "warnings": [],
        "parity": {"available": True, "basis": 35.64, "spread": 0.25, "index_spot": 7430.93},
    })
    out = service.futures_view("SPX")
    assert service._ETH_BASIS[("SPX", front.symbol)]["basis"] == pytest.approx(62.91)
    assert service._ETH_BASIS[("SPX", front.symbol)]["source"] == "rth_close_anchor"
    persisted = path.read_text(encoding="utf-8")
    assert "62.91" in persisted
    assert "35.64" not in persisted
    assert out["available"] is True
    assert out["basis"]["value"] == pytest.approx(62.91)
    assert out["basis"]["source"] == "parity"
    assert out["basis"]["label"] == "RTH close anchor"
    assert out["convert"]["basis"] == pytest.approx(62.91)
    assert out["parity"]["basis"] == pytest.approx(35.64)
    assert any("RTH close parity basis (+62.91)" in w for w in out["warnings"])
    # Index implied spot (/ESH27 7466.50 - 62.91 = 7403.59) converts back cleanly to /ESH27 7466.50.
    assert futures.to_futures(round(7466.50 - 62.91, 4), out["convert"]["basis"]) == pytest.approx(7466.50)

    # 4. If post-close parity is unavailable, futures_view still returns the fresh same-day RTH close anchor.
    monkeypatch.setattr(futures, "build", lambda *a, **k: {
        "available": False,
        "reason": "no quotes",
        "basis": None,
        "convert": None,
        "warnings": [],
        "parity": {"available": False, "basis": None},
    })
    out_unavail = service.futures_view("SPX")
    assert out_unavail["available"] is True
    assert out_unavail["reason"] is None
    assert out_unavail["convert"]["basis"] == pytest.approx(62.91)

    # 5. Explicit user override_price keeps the caller's override basis intact.
    monkeypatch.setattr(futures, "build", lambda *a, **k: {
        "available": True,
        "reason": None,
        "basis": {"value": 36.0, "source": "override", "label": "your price"},
        "convert": {"ratio": 1.0, "basis": 36.0, "tick": config.FUTURES_TICK},
        "warnings": [],
        "parity": {"available": True, "basis": 35.64, "spread": 0.25, "index_spot": 7430.93},
    })
    out_ov = service.futures_view("SPX", override_price=7466.93)
    assert out_ov["basis"] == {"value": 36.0, "source": "override", "label": "your price"}
    assert out_ov["convert"]["basis"] == pytest.approx(36.0)
    assert service._ETH_BASIS[("SPX", front.symbol)]["basis"] == pytest.approx(62.91)


def test_get_eth_basis_returns_same_day_anchor_without_parity_override(monkeypatch, tmp_path):
    _reset_eth_state()
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "ETH_IMPLIED_ENABLED", True)
    monkeypatch.setenv("GEXLAB_DEMO", "0")
    monkeypatch.setattr(schwab, "connected", lambda: True)

    early_cal = TradingCalendar.from_alpaca([
        {"date": "2026-12-23", "open": "09:30", "close": "16:00"},
        {"date": "2026-12-24", "open": "09:30", "close": "13:00"},
        {"date": "2026-12-28", "open": "09:30", "close": "16:00"},
    ])
    dec24_rth = datetime(2026, 12, 24, 17, 59, 0, tzinfo=UTC)
    dec24_eth = datetime(2026, 12, 24, 19, 30, 0, tzinfo=UTC)
    front = futures.front_contract("SPX", date(2026, 12, 24))

    base_spot = Spot(price=7430.92, ts=dec24_rth, source="schwab", basis="regular_close")
    base_chain = Chain(
        ticker="SPX", as_of=dec24_rth, spot=base_spot, feed="schwab",
        contracts=G.finalize(
            [Contract(symbol="SPXW261228C07430000", root="SPXW", expiry=date(2026, 12, 28),
                      settlement="PM", strike=7430.0, type="call", multiplier=100, oi=2000, iv=0.16, valid=True)],
            7430.92, dec24_rth, early_cal,
        ),
        oi_date="2026-12-23", raw_hash="dec24-hash-2", valuation_ts=dec24_rth, oi_source="schwab",
    )
    calls = {"n": 0}

    def _fake_quotes(*a, **k):
        calls["n"] += 1
        return Spot(price=7430.93, ts=dec24_eth, source="schwab", basis="regular_close"), {}

    monkeypatch.setattr(schwab, "quarterly_quotes", _fake_quotes)
    monkeypatch.setattr(futures, "parity_block", lambda *a, **k: {
        "available": True, "basis": 35.64, "spread": 0.25, "index_spot": 7430.93,
    })

    # Same-day RTH anchor (+62.91) is returned directly without querying Schwab or being overwritten by +35.64.
    service._record_eth_basis("SPX", front.symbol, 62.91, source="rth_close_anchor", as_of=dec24_rth, persist=False, cal=early_cal)
    service._save_eth_base(base_chain, early_cal, dec24_rth)
    assert service._get_eth_basis("SPX", front, 7430.92, dec24_eth, early_cal) == (pytest.approx(62.91), "rth_close_anchor")
    assert service._get_eth_basis("SPX", front, 7430.92, dec24_eth, early_cal) == (pytest.approx(62.91), "rth_close_anchor")
    assert calls["n"] == 0
    assert "62.91" in service._eth_base_path("SPX").read_text(encoding="utf-8")

    # Even across a weekend (Dec 28 pre-market, /ES already live while last_close is still Dec 24),
    # futures_view uses eth_implied's anchor without misclassifying it as stale via /ES quote ts.
    dec28_pre = datetime(2026, 12, 28, 13, 0, 0, tzinfo=UTC)  # 08:00 ET Mon before 09:30 open
    eth_chain = Chain(
        ticker="SPX", as_of=dec28_pre,
        spot=Spot(price=7403.59, ts=dec28_pre, source="schwab_es_eth", basis="eth_es_implied"),
        feed="schwab", contracts=base_chain.contracts, oi_date="2026-12-23",
        raw_hash="dec24-hash-2", valuation_ts=dec28_pre, oi_source="schwab",
        session_mode="eth_es_implied",
        eth_implied={
            "futures_symbol": front.symbol,
            "futures_price": 7466.50,
            "basis": 62.91,
            "basis_source": "rth_close_anchor",
            "implied_spot": 7403.59,
            "quote_ts": "2026-12-28T13:00:00Z",
        },
    )
    service._CHAINS["SPX"] = service._Entry(eth_chain)
    monkeypatch.setattr(service, "cached_chain", lambda _t: (eth_chain, service._CHAINS["SPX"], False))
    monkeypatch.setattr(service, "get_calendar", lambda _now=None: early_cal)
    monkeypatch.setattr(service, "utc_now", lambda: dec28_pre)
    monkeypatch.setattr(service, "source_pref", lambda _ticker: "schwab")
    monkeypatch.setattr(service, "load_credentials", lambda: None)
    monkeypatch.setattr(futures, "build", lambda *a, **k: {
        "available": True,
        "reason": None,
        "basis": {"value": 35.64, "source": "parity", "label": "parity estimate"},
        "convert": {"ratio": 1.0, "basis": 35.64, "tick": config.FUTURES_TICK},
        "warnings": [],
        "parity": {"available": True, "basis": 35.64, "spread": 0.25, "index_spot": 7430.93},
    })
    out_pre = service.futures_view("SPX")
    assert out_pre["basis"]["value"] == pytest.approx(62.91)
    assert out_pre["convert"]["basis"] == pytest.approx(62.91)


