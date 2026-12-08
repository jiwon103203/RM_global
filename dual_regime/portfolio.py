"""Step 3: 국면 인식 포트폴리오 (Exhibit 7) 와 다중 자산 백테스트.

백테스트 (논문 각주 7)
    매일 장 시작에 목표 비중 w_t 로 리밸런싱한다. w_t 는 t-delay 신호일(기본 delay=1: 전날 종가까지의 예측)의 목표 비중.
    리밸런싱 전 비중 w̃_t 는 전날 비중이 전날 수익률로 표류한 값 w̃_t = w_{t-1}(1+r_{t-1}) / (1 + w_{t-1}·r_{t-1}).
    거래비용 TC_t = τ Σ|w_t - w̃_t| (편도 τ = 10bp), 포트폴리오 수익률 R_t = w_t·r_t - TC_t.
    turnover 는 Σ|w_t - w̃_t| 의 일평균이며, 첫날 포지션 구축 비용은 계산하지 않는다 (Buy-and-Hold 와 같은 조건).

전략 (신호일 t 의 글로벌 국면에 따라)
    SP500 Buy-and-Hold     항상 LargeCap
    0/1 RiskFree-SP500     bull: LargeCap / bear: RiskFree
    0/1 Treasury-SP500     bull: LargeCap / bear: Treasury        (Extension 1)
    0/1 Gold-SP500         bull: LargeCap / bear: Gold            (Extension 1)
    0/1 Fixed Basket       bull: 성장 바스켓 균등 / bear: 방어 바스켓 균등   (Extension 2 의 기준)
    0/1 BMDA-SP500         bull: LargeCap / bear: BMDA 균등       (Extension 2)
    0/1 BMDA-BMGA          bull: BMGA 균등 / bear: BMDA 균등      (Extension 2)
    75/25 Benchmark        고정 비중 (Exhibit 19, 액티브 성과의 기준)
"""

from __future__ import annotations

import logging
from typing import Dict, Mapping, Sequence

import numpy as np
import pandas as pd

from .selection import AssetSets
from .universe import RISK_FREE

logger = logging.getLogger(__name__)

BUY_HOLD = "SP500 Buy-and-Hold"
RF_SP500 = "0/1 RiskFree-SP500"
TREASURY_SP500 = "0/1 Treasury-SP500"
GOLD_SP500 = "0/1 Gold-SP500"
FIXED_BASKET = "0/1 Fixed Basket"
BMDA_SP500 = "0/1 BMDA-SP500"
BMDA_BMGA = "0/1 BMDA-BMGA"
BENCHMARK = "75/25 Benchmark"
STRATEGIES = (BMDA_BMGA, BMDA_SP500, FIXED_BASKET, TREASURY_SP500, GOLD_SP500, RF_SP500, BUY_HOLD)  # Exhibit 16 순서


def backtest_weights(weights: pd.DataFrame, returns: pd.DataFrame, *, delay: int = 1,
                     cost: float = 0.001) -> pd.DataFrame:
    """신호일별 목표 비중 → 일별 포트폴리오 (모듈 docstring 의 리밸런싱 · 거래비용).

    Args:
        weights: 신호일 × 자산 목표 비중 (행 합 1). 신호일은 returns 의 날짜여야 한다
        returns: 날짜 × 자산 일간 단순수익률 (RiskFree 열 포함)
        delay: 신호 → 적용 지연 (거래일). t 일 비중 = t-delay 신호일의 목표 비중
        cost: 편도 거래비용 (소수, 10bp = 0.001)

    Returns: DataFrame (적용일) — ret, gross_ret, cost, turnover, rf + 자산별 적용 비중 ``w_<자산>``
    """
    if delay < 1:
        raise ValueError("delay 는 1 이상이어야 합니다 (0 은 look-ahead)")
    missing = [c for c in weights.columns if c not in returns.columns]
    if missing:
        raise KeyError(f"수익률이 없는 자산: {missing}")
    bad = weights.index.difference(returns.index)
    if len(bad):
        raise ValueError(f"수익률 날짜에 없는 신호일이 {len(bad)}개 있습니다 (예: {bad[0].date()})")
    sums = weights.sum(axis=1).to_numpy()
    if not np.allclose(sums, 1.0, atol=1e-8):
        raise ValueError("목표 비중의 행 합이 1 이 아닙니다")
    cols = list(weights.columns)
    applied = weights.reindex(returns.index).shift(delay).dropna(how="all")
    applied = applied.loc[applied.index <= returns.index[-1]]
    if applied.empty:
        raise ValueError("적용할 비중이 없습니다 (신호일 뒤 수익률이 없음)")
    W = applied.to_numpy(dtype=float)
    R = returns.loc[applied.index, cols].to_numpy(dtype=float)
    gross = (W * R).sum(axis=1)
    pre = W.copy()
    grown = W[:-1] * (1.0 + R[:-1])
    denom = 1.0 + gross[:-1]
    pre[1:] = grown / np.where(np.abs(denom) > 1e-12, denom, np.nan)[:, None]
    turnover = np.nan_to_num(np.abs(W - pre).sum(axis=1))
    turnover[0] = 0.0
    out = pd.DataFrame({"gross_ret": gross, "turnover": turnover}, index=applied.index)
    out["cost"] = cost * out["turnover"]
    out["ret"] = out["gross_ret"] - out["cost"]
    out["rf"] = returns.loc[applied.index, RISK_FREE] if RISK_FREE in returns.columns else 0.0
    for j, c in enumerate(cols):
        out[f"w_{c}"] = W[:, j]
    out.index.name = "date"
    return out


def _equal_weight(members: pd.DataFrame) -> pd.DataFrame:
    m = members.astype(float)
    n = m.sum(axis=1).replace(0.0, np.nan)
    return m.div(n, axis=0).fillna(0.0)


def _single(index: pd.Index, columns: Sequence[str], asset: str) -> pd.DataFrame:
    w = pd.DataFrame(0.0, index=index, columns=list(columns))
    w[asset] = 1.0
    return w


def regime_switch(global_bull: pd.Series, bull_weights: pd.DataFrame, bear_weights: pd.DataFrame) -> pd.DataFrame:
    """글로벌 bull 일은 bull_weights, bear 일은 bear_weights."""
    gb = global_bull.to_numpy(dtype=bool)[:, None]
    return pd.DataFrame(np.where(gb, bull_weights.to_numpy(), bear_weights.to_numpy()),
                        index=global_bull.index, columns=bull_weights.columns)


def strategy_weights(sets: AssetSets, columns: Sequence[str], *, global_asset: str,
                     growth_basket: Sequence[str], defensive_basket: Sequence[str],
                     benchmark: Mapping[str, float]) -> Dict[str, pd.DataFrame]:
    """Exhibit 7 의 전략별 신호일 × 자산 목표 비중 (+ 75/25 기준). 유니버스에 없는 자산을 쓰는 전략은 건너뛴다."""
    idx = sets.global_bull.index
    cols = list(columns)
    gb = sets.global_bull
    sp = _single(idx, cols, global_asset)
    rf = _single(idx, cols, RISK_FREE)
    out: Dict[str, pd.DataFrame] = {BUY_HOLD: sp, RF_SP500: regime_switch(gb, sp, rf)}
    for name, hedge in ((TREASURY_SP500, "Treasury"), (GOLD_SP500, "Gold")):
        if hedge in cols:
            out[name] = regime_switch(gb, sp, _single(idx, cols, hedge))
        else:
            logger.warning("%s 가 유니버스에 없어 %s 를 건너뜁니다", hedge, name)
    basket = lambda names: _equal_weight(pd.DataFrame({c: c in names for c in cols}, index=idx))  # noqa: E731
    out[FIXED_BASKET] = regime_switch(gb, basket(growth_basket), basket(defensive_basket))
    bmda = _equal_weight(sets.bmda.reindex(columns=cols, fill_value=False))
    bmga = _equal_weight(sets.bmga.reindex(columns=cols, fill_value=False))
    out[BMDA_SP500] = regime_switch(gb, sp, bmda)
    out[BMDA_BMGA] = regime_switch(gb, bmga, bmda)
    bench = pd.DataFrame(0.0, index=idx, columns=cols)
    for a, w in benchmark.items():
        bench[a] = float(w)
    out[BENCHMARK] = bench
    return out


def asset_switch_weights(asset_bull: pd.DataFrame, columns: Sequence[str]) -> Dict[str, Dict[str, pd.DataFrame]]:
    """자산별 0/1 RiskFree-Asset (bull: 자산 / bear: RiskFree) 과 Buy-and-Hold 목표 비중 (Exhibit 13)."""
    cols = list(columns)
    idx = asset_bull.index
    rf = _single(idx, cols, RISK_FREE)
    out = {}
    for a in asset_bull.columns:
        hold = _single(idx, cols, a)
        out[a] = {"Buy-and-Hold": hold, "0/1 RiskFree-Asset": regime_switch(asset_bull[a], hold, rf)}
    return out


def run_strategies(weights: Mapping[str, pd.DataFrame], returns: pd.DataFrame, *, delay: int = 1,
                   cost: float = 0.001) -> Dict[str, pd.DataFrame]:
    """전략별 백테스트를 공통 적용일로 맞춘다."""
    res = {name: backtest_weights(w, returns, delay=delay, cost=cost) for name, w in weights.items()}
    common = None
    for r in res.values():
        common = r.index if common is None else common.intersection(r.index)
    return {name: r.loc[common] for name, r in res.items()}


def applied_regime(global_bull: pd.Series, index: pd.Index, delay: int = 1) -> pd.Series:
    """신호일 국면 → 적용일 국면 (적용일 t 의 국면 = t-delay 신호일의 예측)."""
    return global_bull.astype(bool).shift(delay).reindex(index).astype("boolean")
