"""dual-regime 전체 파이프라인 (Step 1-3) 실행 · 저장.

Step 1-2  자산별 RegimeMamba 롤링 국면 예측 (``forecast``) → 결합 국면 → BMDA/BMGA (``selection``)
Step 3    Exhibit 7 전략 백테스트 (``portfolio``) → 절대 · 국면별 · 액티브 성과, 거래비용 민감도 (``metrics``)
국면 평가 글로벌 국면 전이 (Exhibit 9), 국면 조건부 수익률 (10 · 12), 사후 기준 국면 대비 정확도 (11),
          자산별 0/1 RiskFree-Asset (13), 고른 jump penalty (22)
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, Optional

import pandas as pd

from regime_jm.macro import load_macro_features, merge_extra

from . import plotting
from .config import DualRegimeConfig
from .forecast import AssetForecast, load_forecasts, run_forecasts, save_forecast
from .metrics import (absolute_metrics, active_table, conditional_returns, forecast_accuracy, performance_table,
                      regime_performance, transition_summary)
from .portfolio import (BENCHMARK, BMDA_BMGA, BMDA_SP500, BUY_HOLD, STRATEGIES, applied_regime,
                        asset_switch_weights, run_strategies, strategy_weights)
from .selection import AssetSets, build_asset_sets, selection_frequency
from .universe import RISK_FREE, Universe, load_extra_features, load_universe

logger = logging.getLogger(__name__)


def _save(df: Optional[pd.DataFrame], out_dir: str, name: str, index: bool = True) -> None:
    if df is None:
        return
    path = os.path.join(out_dir, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")


def _write_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9\-]+", "_", name).strip("_")


def selected_jump_penalties(forecasts: Dict[str, AssetForecast]) -> Optional[pd.DataFrame]:
    """재추정 × 자산: 검증으로 고른 jump penalty λ* (시드 평균, --seed-mode best 면 고른 시드의 평균)."""
    cols = {}
    for a, fc in forecasts.items():
        if fc.selection is not None and "jump_penalty" in fc.selection.columns:
            sel = fc.selection
            cols[a] = sel.groupby(pd.to_datetime(sel.index))["jump_penalty"].mean()
            continue
        t = fc.tuning
        if t is None or t.empty or "selected" not in t.columns:
            continue
        sel = t[t["selected"].astype(bool)]
        cols[a] = sel.groupby(pd.to_datetime(sel["refit_date"]))["jump_penalty"].mean()
    if not cols:
        return None
    out = pd.DataFrame(cols)
    out.index.name = "refit_date"
    return out


def selected_seeds_table(forecasts: Dict[str, AssetForecast]) -> Optional[pd.DataFrame]:
    """(--seed-mode best) 재추정 × 자산: 고른 시드 (검증 순위 순, 콤마)."""
    cols = {}
    for a, fc in forecasts.items():
        if fc.selection is not None:
            sel = fc.selection.sort_values("rank", kind="stable")
            cols[a] = sel.groupby(pd.to_datetime(sel.index))["selected_seed"].agg(
                lambda v: ",".join(str(int(x)) for x in v))
    if not cols:
        return None
    out = pd.DataFrame(cols).sort_index()
    out.index.name = "refit_date"
    return out


def asset_switching_table(universe: Universe, sets: AssetSets, cfg: DualRegimeConfig) -> pd.DataFrame:
    """Exhibit 13: 자산별 Buy-and-Hold vs 0/1 RiskFree-Asset (자산별 국면: bull → 자산, bear → RiskFree)."""
    rows = []
    for a, strat in asset_switch_weights(sets.asset_bull, cfg.tradables).items():
        res = run_strategies(strat, universe.returns, delay=cfg.delay, cost=cfg.cost_bps / 1e4)
        for name, r in res.items():
            m = absolute_metrics(r["ret"], r["rf"], r["turnover"])
            rows.append({"asset": a, "strategy": name, **{k: m[k] for k in
                         ("excess_return", "excess_vol", "sharpe", "max_drawdown", "calmar", "turnover")}})
    return pd.DataFrame(rows).set_index(["asset", "strategy"])


def tc_sensitivity(weights: Dict[str, pd.DataFrame], universe: Universe, cfg: DualRegimeConfig) -> pd.DataFrame:
    """Exhibit 23: 편도 거래비용별 성과 (BMDA-BMGA · BMDA-SP500)."""
    rows = []
    sub = {k: weights[k] for k in (BMDA_BMGA, BMDA_SP500) if k in weights}
    for c in cfg.tc_grid:
        res = run_strategies(sub, universe.returns, delay=cfg.delay, cost=c / 1e4)
        for name, r in res.items():
            rows.append({"strategy": name, "cost_bps": c, **absolute_metrics(r["ret"], r["rf"], r["turnover"])})
    return pd.DataFrame(rows)


def current_state(cfg: DualRegimeConfig, forecasts: Dict[str, AssetForecast], sets: AssetSets,
                  weights: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """마지막 신호일의 예측 (다음 거래일에 적용): 글로벌 · 자산별 국면, BMDA/BMGA, 전략 목표 비중."""
    t = sets.global_bull.index[-1]
    g = forecasts[cfg.global_asset].regimes.loc[t]
    gb = bool(sets.global_bull.loc[t])
    run = sets.global_bull.ne(sets.global_bull.shift()).cumsum()
    state: Dict[str, Any] = {
        "asof": t.date().isoformat(),
        "applies_to": "next trading day",
        "global_regime": "bull" if gb else "bear",
        "global_prob_bear": float(g["prob_1"]),
        "days_in_global_regime": int((run == run.iloc[-1]).sum()),
        "refit_date": pd.Timestamp(g["refit_date"]).date().isoformat(),
        "assets": {a: {"regime": "bull" if bool(sets.asset_bull.at[t, a]) else "bear",
                       "prob_bull": float(forecasts[a].regimes.at[t, "prob_0"]),
                       "prob_bull_smoothed": float(sets.smoothed.at[t, a])}
                   for a in cfg.assets},
        "BMDA": [c for c in sets.bmda.columns if sets.bmda.at[t, c]] if not gb else [],
        "BMGA": [c for c in sets.bmga.columns if sets.bmga.at[t, c]] if gb else [],
    }
    if cfg.best_seeds:
        state["seed_mode"] = f"best (top {cfg.best_k} seeds per refit by validation score)"
        for a in cfg.assets:
            reg = forecasts[a].regimes
            if "selected_seeds" in reg.columns:
                state["assets"][a]["selected_seeds"] = [int(x) for x in str(reg.at[t, "selected_seeds"]).split(",")]
    for name in (BMDA_BMGA, BMDA_SP500):
        if name in weights:
            w = weights[name].loc[t]
            state[f"weights {name}"] = {c: round(float(v), 6) for c, v in w.items() if v > 0}
    return state


def run_dual_regime(cfg: DualRegimeConfig) -> Dict[str, Any]:
    """전체 실행. 결과 DataFrame 들을 dict 로 돌려주고 cfg.out_dir 에 저장한다."""
    cfg.validate()
    out = cfg.out_dir
    os.makedirs(out, exist_ok=True)
    _write_json(cfg.to_dict(), os.path.join(out, "run_config.json"))
    universe = load_universe(cfg.input, assets=cfg.assets, global_asset=cfg.global_asset, date_col=cfg.date_col,
                             columns=cfg.asset_columns, rf_col=cfg.rf_col, rf_unit=cfg.rf_unit, rf_const=cfg.rf_const,
                             asset_values=cfg.asset_values, start=cfg.start, end=cfg.end)
    logger.info("universe: %d assets + %s, %d days (%s ~ %s)", len(universe.assets), RISK_FREE, len(universe.index),
                universe.index[0].date(), universe.index[-1].date())

    # Step 1-2: 자산별 국면 예측
    if cfg.regimes_from:
        forecasts = load_forecasts(cfg.regimes_from, cfg.assets, cfg)
    else:
        extra = load_extra_features(cfg.extra_features, cfg.input, universe.index)
        if cfg.macro:
            macro_path = cfg.macro_file or cfg.input
            extra = merge_extra(extra, load_macro_features(cfg.macro, macro_path, universe.index,
                                                           cfg.date_col if macro_path == cfg.input else None))
        if extra is not None:
            logger.info("user variables %s -> %s", list(extra.columns),
                        ", ".join(cfg.macro_assets) if cfg.macro_assets else "all assets")
        forecasts = run_forecasts(cfg, universe, extra)
    for fc in forecasts.values():
        save_forecast(fc, out)

    # Step 2: 결합 국면 → BMDA / BMGA
    sets = build_asset_sets(forecasts[cfg.global_asset].regimes,
                            {a: forecasts[a].regimes for a in cfg.risky_assets}, global_asset=cfg.global_asset,
                            threshold=cfg.selection_threshold, window=cfg.smoothing_window)
    freq = selection_frequency(sets, cfg.split_date)
    logger.info("signals %s ~ %s: global bear %.0f%% of days", sets.global_bull.index[0].date(),
                sets.global_bull.index[-1].date(), 100 * (1 - sets.global_bull.mean()))

    # Step 3: 전략
    weights = strategy_weights(sets, cfg.tradables, global_asset=cfg.global_asset, growth_basket=cfg.growth_basket,
                               defensive_basket=cfg.defensive_basket, benchmark=dict(cfg.benchmark_weights))
    results = run_strategies(weights, universe.returns, delay=cfg.delay, cost=cfg.cost_bps / 1e4)
    days = results[BUY_HOLD].index
    applied_bull = applied_regime(sets.global_bull, days, cfg.delay)
    strategies = {k: results[k] for k in STRATEGIES if k in results}
    performance = performance_table({**strategies, BENCHMARK: results[BENCHMARK]})
    by_regime = regime_performance(strategies, applied_bull)
    active = active_table(results, results[BENCHMARK], applied_bull, strategies=[BMDA_BMGA, BMDA_SP500])
    tc = tc_sensitivity(weights, universe, cfg)

    # 국면 평가
    applied_asset = pd.DataFrame({a: applied_regime(sets.asset_bull[a], days, cfg.delay) for a in cfg.assets})
    returns = universe.returns.loc[days]
    transition = transition_summary(applied_bull)
    by_global = conditional_returns(returns, {a: applied_bull for a in cfg.tradables})
    by_asset = conditional_returns(returns, {a: applied_asset[a] for a in cfg.assets})
    accuracy = pd.DataFrame({a: forecast_accuracy(forecasts[a].regimes, cfg.delay) for a in cfg.assets}).T
    accuracy.index.name = "asset"
    switching = asset_switching_table(universe, sets, cfg)
    lambdas = selected_jump_penalties(forecasts)
    picked_seeds = selected_seeds_table(forecasts)
    state = current_state(cfg, forecasts, sets, weights)

    # 저장
    forecasts_wide = pd.concat({a: forecasts[a].regimes.loc[sets.global_bull.index, ["regime", "prob_1"]]
                                for a in cfg.assets}, axis=1)
    forecasts_wide.columns = [f"{c}_{a}".replace("prob_1", "prob_bear") for a, c in forecasts_wide.columns]
    daily = pd.DataFrame({name: r["ret"] for name, r in results.items()})
    daily.insert(0, "global_bull", applied_bull.astype(float))
    daily.insert(1, RISK_FREE, results[BUY_HOLD]["rf"])
    _save(forecasts_wide, out, "regime_forecasts.csv")
    _save(sets.frame(), out, "asset_sets.csv")
    _save(freq, out, "set_frequency.csv", index=False)
    _save(daily, out, "strategy_returns.csv")
    for name, r in results.items():
        _save(r, out, os.path.join("strategies", f"{slug(name)}.csv"))
    _save(performance, out, "performance.csv")
    _save(by_regime, out, "performance_by_regime.csv")
    _save(active, out, "active_performance.csv")
    _save(tc, out, "tc_sensitivity.csv", index=False)
    _save(transition, out, "global_transition.csv")
    _save(by_global, out, "returns_by_global_regime.csv")
    _save(by_asset, out, "returns_by_asset_regime.csv")
    _save(accuracy, out, "forecast_accuracy.csv")
    _save(switching, out, "asset_switching.csv")
    _save(lambdas, out, "jump_penalties.csv")
    _save(picked_seeds, out, "selected_seeds.csv")
    _write_json(state, os.path.join(out, "current_state.json"))

    if cfg.plots:
        plotting.plot_wealth({**strategies, BENCHMARK: results[BENCHMARK]}, applied_bull,
                             os.path.join(out, "wealth.png"))
        plotting.plot_asset_sets(sets.bmda, sets.bmga, sets.global_bull, freq, os.path.join(out, "asset_sets.png"))
        plotting.plot_global_regimes(returns, applied_bull, cfg.assets, os.path.join(out, "global_regimes.png"))
        plotting.plot_asset_regimes(universe.returns, applied_asset, os.path.join(out, "asset_regimes.png"))
        plotting.plot_tc_sensitivity(tc, os.path.join(out, "tc_sensitivity.png"))
        if lambdas is not None:
            plotting.plot_jump_penalties(lambdas, os.path.join(out, "jump_penalties.png"),
                                         [a for a in cfg.assets if a in lambdas.columns])

    logger.info("current state: %s", {k: state[k] for k in ("asof", "global_regime", "BMDA", "BMGA")})
    return {"config": cfg, "universe": universe, "forecasts": forecasts, "sets": sets, "set_frequency": freq,
            "weights": weights, "results": results, "applied_bull": applied_bull, "performance": performance,
            "performance_by_regime": by_regime, "active_performance": active, "tc_sensitivity": tc,
            "global_transition": transition, "returns_by_global_regime": by_global,
            "returns_by_asset_regime": by_asset, "forecast_accuracy": accuracy, "asset_switching": switching,
            "jump_penalties": lambdas, "selected_seeds": picked_seeds, "current_state": state}
