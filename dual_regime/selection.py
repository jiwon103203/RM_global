"""Step 2 후반: 결합 국면 → 국면 의존 자산 집합 (BMDA · BMGA).

모든 표의 날짜 t 는 **신호일** 이다: t 일 종가까지의 데이터로 만든 t+1 일 예측 (ĥ_{t+1}, p_{i,t+1}) 이 t 행에 있고,
포트폴리오는 이를 t+1 일 수익률부터 적용한다 (``portfolio.backtest_weights`` 의 delay).

BMDA (Bear-Market Defensive Assets, 식 9)   글로벌 bear 이면서 자산 i 는 bull 인 자산 + RiskFree (항상)
BMGA (Bull-Market Growth Assets, 식 10)     글로벌 bull 이면서 자산 i 도 bull 인 자산 + LargeCap (항상, RiskFree 제외)

추가 평활 (식 11-12): 자산 i 의 bull 확률을 최근 τ_ewm 일 중 결합 국면(글로벌, 자산 i)이 오늘 예측과 같은 날들의
지수가중 평균 p̃ 로 바꾸고, p̃ > ``selection_threshold`` (0.7) 이고 자산 국면이 bull 일 때만 편입한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from regime_jm.rolling import switching_regimes

from .universe import RISK_FREE

BULL, BEAR = 0, 1


def threshold_regime(table: pd.DataFrame, threshold: Optional[float], n_states: int = 2) -> pd.Series:
    """국면표의 상태 확률(prob_k) → 전환 기준을 적용한 국면 (``rolling.switching_regimes``)."""
    proba = table[[f"prob_{k}" for k in range(n_states)]].to_numpy(dtype=float)
    return pd.Series(switching_regimes(proba, threshold), index=table.index, name="regime")


def joint_smoothed_prob(global_bull: pd.Series, asset_bull: pd.Series, prob: pd.Series,
                        window: int = 63) -> pd.Series:
    """식 11-12: 결합 국면 조건부 지수가중 평활 확률.

    H_t = {k ∈ [0, window) : (global_bull[t-k], asset_bull[t-k]) == (global_bull[t], asset_bull[t])}
    p̃_t = Σ_{k∈H_t} w_k · prob[t-k] / Σ_{k∈H_t} w_k,   w_k ∝ (1-α)^k,  α = 2 / (window + 1)

    t 행은 t 일 이전 행만 쓰므로 인과적이다. k = 0 (오늘) 은 항상 H 에 들어가며, 그래도 H 가 비면 (window = 0) prob 를 쓴다.
    """
    idx = prob.index
    g = global_bull.reindex(idx).to_numpy(dtype=bool)
    a = asset_bull.reindex(idx).to_numpy(dtype=bool)
    p = prob.to_numpy(dtype=float)
    if window <= 0:
        return pd.Series(p, index=idx, name=prob.name)
    alpha = 2.0 / (window + 1.0)
    n = len(p)
    num = np.zeros(n)
    den = np.zeros(n)
    for k in range(min(window, n)):
        w = (1.0 - alpha) ** k
        match = np.zeros(n, dtype=bool)
        match[k:] = (g[:n - k] == g[k:]) & (a[:n - k] == a[k:])
        pk = np.zeros(n)
        pk[k:] = p[:n - k]
        num += np.where(match, w * pk, 0.0)
        den += np.where(match, w, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, p)
    return pd.Series(out, index=idx, name=prob.name)


@dataclass
class AssetSets:
    """신호일별 자산 선택 결과 (bool 표, 열 = 위험자산 + RiskFree).

    global_bull   글로벌 bull 예측 (Series[bool])
    asset_bull    자산별 bull 예측 (전환 기준 적용) — 글로벌 자산 열은 global_bull
    smoothed      자산별 평활 bull 확률 p̃ (글로벌 자산 열은 글로벌 bull 확률)
    eligible      자산 국면 bull & p̃ > 기준 (글로벌 국면과 무관)
    bmda          글로벌 bear 일의 BMDA (bull 일은 전부 False)
    bmga          글로벌 bull 일의 BMGA (bear 일은 전부 False)
    """
    global_bull: pd.Series
    asset_bull: pd.DataFrame
    smoothed: pd.DataFrame
    eligible: pd.DataFrame
    bmda: pd.DataFrame
    bmga: pd.DataFrame

    def members(self, which: str) -> pd.Series:
        """날짜별 집합 구성 (예: 'Treasury,Gold,RiskFree'), 해당 글로벌 국면이 아닌 날은 빈 문자열."""
        table = self.bmda if which == "bmda" else self.bmga
        cols = np.asarray(table.columns)
        return pd.Series([",".join(cols[row]) for row in table.to_numpy(dtype=bool)], index=table.index, name=which)

    def frame(self) -> pd.DataFrame:
        """저장용 한 표: 글로벌 국면, 자산별 국면 · 평활 확률 · BMDA/BMGA 편입, 집합 구성."""
        parts = [self.global_bull.astype(int).rename("global_bull"),
                 self.asset_bull.astype(int).add_prefix("bull_"),
                 self.smoothed.add_prefix("p_smooth_"),
                 self.bmda.astype(int).add_prefix("bmda_"),
                 self.bmga.astype(int).add_prefix("bmga_"),
                 self.members("bmda"), self.members("bmga")]
        out = pd.concat(parts, axis=1)
        out.index.name = "date"
        return out


def build_asset_sets(global_table: pd.DataFrame, asset_tables: Dict[str, pd.DataFrame], *, global_asset: str,
                     threshold: float = 0.7, window: int = 63,
                     switch_threshold: Optional[float] = None) -> AssetSets:
    """자산별 국면표 → BMDA · BMGA (모듈 docstring).

    Args:
        global_table: 글로벌 자산의 국면표 (``regime`` = 전환 기준 적용 국면, ``prob_0`` = bull 확률)
        asset_tables: 나머지 위험자산별 국면표 (같은 열)
        threshold: 평활 bull 확률 편입 기준 (논문 0.7)
        window: τ_ewm (논문 63)
        switch_threshold: 주면 ``regime`` 대신 prob_k 로 이 기준의 국면을 다시 만든다
    """
    def regime_of(t: pd.DataFrame) -> pd.Series:
        return threshold_regime(t, switch_threshold) if switch_threshold is not None else t["regime"].astype(int)

    idx = global_table.index
    for t in asset_tables.values():
        idx = idx.intersection(t.index)
    g_bull = (regime_of(global_table).reindex(idx) == BULL).rename("global_bull")
    assets = list(asset_tables)
    bull = pd.DataFrame({a: regime_of(asset_tables[a]).reindex(idx) == BULL for a in assets}, index=idx)
    smooth = pd.DataFrame({a: joint_smoothed_prob(g_bull, bull[a], asset_tables[a]["prob_0"].reindex(idx), window)
                           for a in assets}, index=idx)
    eligible = bull & (smooth > threshold)

    cols = [global_asset] + assets + [RISK_FREE]
    gb = g_bull.to_numpy()[:, None]
    bmda = pd.DataFrame(False, index=idx, columns=cols)
    bmga = pd.DataFrame(False, index=idx, columns=cols)
    bmda[assets] = eligible.to_numpy() & ~gb
    bmda[RISK_FREE] = ~g_bull.to_numpy()          # RiskFree: BMDA 의 기본 방어 자산
    bmga[assets] = eligible.to_numpy() & gb
    bmga[global_asset] = g_bull.to_numpy()        # LargeCap: BMGA 의 기본 성장 자산
    asset_bull = pd.concat([g_bull.rename(global_asset), bull], axis=1)
    smoothed = pd.concat([global_table["prob_0"].reindex(idx).rename(global_asset), smooth], axis=1)
    return AssetSets(global_bull=g_bull, asset_bull=asset_bull, smoothed=smoothed,
                     eligible=pd.concat([g_bull.rename(global_asset), eligible], axis=1),
                     bmda=bmda, bmga=bmga)


def selection_frequency(sets: AssetSets, split: Optional[str] = None) -> pd.DataFrame:
    """Exhibit 15 오른쪽: 글로벌 bear 일 중 BMDA 편입 비율, 글로벌 bull 일 중 BMGA 편입 비율 (전체 · split 전후)."""
    periods = {"all": slice(None)}
    if split is not None:
        cut = pd.Timestamp(split)
        idx = sets.global_bull.index
        if idx[0] < cut <= idx[-1]:
            periods[f"{idx[0].year}-{cut.year - 1}"] = idx < cut
            periods[f"{cut.year}-{idx[-1].year}"] = idx >= cut
    rows = []
    for which, table, regime_days in (("BMDA", sets.bmda, ~sets.global_bull), ("BMGA", sets.bmga, sets.global_bull)):
        for name, sel in periods.items():
            mask = regime_days.to_numpy() if name == "all" else (regime_days.to_numpy() & sel)
            n = int(mask.sum())
            row = {"set": which, "period": name, "n_days": n}
            row.update({a: float(table.to_numpy()[mask, j].mean()) if n else np.nan
                        for j, a in enumerate(table.columns)})
            row["avg_size"] = float(table.to_numpy()[mask].sum(axis=1).mean()) if n else np.nan
            rows.append(row)
    return pd.DataFrame(rows)
