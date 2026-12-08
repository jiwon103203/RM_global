"""성과 · 국면 평가 지표 (논문 Exhibit 9-13, 16, 18, 20, 23).

절대 성과 (Exhibit 16)    Excess Ret. = RiskFree 대비 초과수익률 연율 평균, Excess Vol. = 그 연율 표준편차,
                          Sharpe = Excess Ret. / Excess Vol., AvgDD · MDD = 평균 · 최대 낙폭, Calmar = CAGR / |MDD|,
                          Turnover = 일평균 Σ|w - w̃|
국면별 성과 (Exhibit 18)  적용일의 글로벌 국면(bull / bear)에 해당하는 날의 수익률만 이어 붙여 같은 지표
액티브 성과 (Exhibit 20)  기준(75/25) 대비 Active Return (연율 평균 초과수익), Information Ratio = AR / Tracking Error,
                          UCR · DCR = 기준 월수익률 > 0 (< 0) 인 달의 포트폴리오 평균 / 기준 평균 (월수익률은 해당 국면 날만 복리)
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

PERIODS = 252


def drawdown(ret: pd.Series) -> pd.Series:
    """일별 낙폭 W_t / max(1, max_{s≤t} W_s) - 1 (시작 자산 1 을 고점에 포함)."""
    wealth = (1.0 + ret.fillna(0.0)).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    return wealth / peak - 1.0


def absolute_metrics(ret: pd.Series, rf: pd.Series, turnover: Optional[pd.Series] = None,
                     periods: int = PERIODS) -> Dict[str, float]:
    """Exhibit 16 의 지표 (+ CAGR · 총수익률 · Sortino)."""
    ret = ret.dropna()
    n = len(ret)
    if n == 0:
        return {}
    ex = ret - rf.reindex(ret.index).fillna(0.0)
    ex_ret = float(ex.mean() * periods)
    ex_vol = float(ex.std() * np.sqrt(periods)) if n > 1 else np.nan
    downside = float(np.sqrt(np.mean(np.minimum(ex.to_numpy(), 0.0) ** 2)) * np.sqrt(periods))
    total = float((1.0 + ret).prod() - 1.0)
    cagr = (1.0 + total) ** (periods / n) - 1.0 if total > -1 else -1.0
    dd = drawdown(ret)
    mdd = float(dd.min())
    m = {
        "start": ret.index[0].date().isoformat(),
        "end": ret.index[-1].date().isoformat(),
        "n_days": n,
        "excess_return": ex_ret,
        "excess_vol": ex_vol,
        "sharpe": ex_ret / ex_vol if ex_vol and ex_vol > 0 else np.nan,
        "sortino": ex_ret / downside if downside > 0 else np.nan,
        "avg_drawdown": float(dd.mean()),
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "cagr": cagr,
        "total_return": total,
    }
    if turnover is not None:
        m["turnover"] = float(turnover.reindex(ret.index).mean())
    return m


def performance_table(results: Mapping[str, pd.DataFrame], mask: Optional[pd.Series] = None) -> pd.DataFrame:
    """전략별 절대 성과. mask (적용일 bool) 를 주면 그 날의 수익률만 이어 붙여 계산한다."""
    rows = {}
    for name, r in results.items():
        sel = r if mask is None else r.loc[mask.reindex(r.index).fillna(False).astype(bool).to_numpy()]
        rows[name] = absolute_metrics(sel["ret"], sel["rf"], sel.get("turnover"))
    table = pd.DataFrame(rows).T
    table.index.name = "strategy"
    return table


def regime_performance(results: Mapping[str, pd.DataFrame], applied_bull: pd.Series) -> pd.DataFrame:
    """Exhibit 18: 글로벌 bull / bear 적용일별 성과 (긴 표: strategy × regime)."""
    parts = []
    for label, mask in (("bull", applied_bull == True), ("bear", applied_bull == False)):  # noqa: E712
        t = performance_table(results, mask.fillna(False))
        t.insert(0, "regime", label)
        parts.append(t)
    return pd.concat(parts).reset_index().set_index(["strategy", "regime"]).sort_index(level=0, sort_remaining=False)


def _monthly(ret: pd.Series) -> pd.Series:
    return (1.0 + ret).groupby(ret.index.to_period("M")).prod() - 1.0


def capture_ratios(port: pd.Series, bench: pd.Series) -> Dict[str, float]:
    """월수익률 기준 상승 · 하락 포착 비율 (UCR, DCR)."""
    p, b = _monthly(port), _monthly(bench)
    up, down = b > 0, b < 0
    ucr = float(p[up].mean() / b[up].mean()) if up.any() else np.nan
    dcr = float(p[down].mean() / b[down].mean()) if down.any() else np.nan
    return {"ucr": ucr, "dcr": dcr}


def active_metrics(port: pd.Series, bench: pd.Series, periods: int = PERIODS) -> Dict[str, float]:
    idx = port.index.intersection(bench.index)
    p, b = port.loc[idx], bench.loc[idx]
    a = p - b
    ar = float(a.mean() * periods)
    te = float(a.std() * np.sqrt(periods)) if len(a) > 1 else np.nan
    return {"n_days": len(a), "active_return": ar, "tracking_error": te,
            "information_ratio": ar / te if te and te > 0 else np.nan, **capture_ratios(p, b)}


def active_table(results: Mapping[str, pd.DataFrame], benchmark: pd.DataFrame, applied_bull: pd.Series,
                 strategies=None) -> pd.DataFrame:
    """Exhibit 20: 전략별 기준 대비 액티브 성과 (overall · global bull · global bear)."""
    rows = []
    for name in strategies or results:
        r = results[name]
        for label, mask in (("overall", None), ("bull", applied_bull == True), ("bear", applied_bull == False)):  # noqa: E712
            sel = r.index if mask is None else r.index[mask.reindex(r.index).fillna(False).astype(bool).to_numpy()]
            if len(sel) < 2:
                continue
            rows.append({"strategy": name, "regime": label,
                         **active_metrics(r.loc[sel, "ret"], benchmark.loc[sel, "ret"])})
    return pd.DataFrame(rows).set_index(["strategy", "regime"])


# ---------------------------------------------------------------------------
# 국면 자체의 평가
# ---------------------------------------------------------------------------

def transition_summary(applied_bull: pd.Series, periods: int = PERIODS) -> pd.DataFrame:
    """Exhibit 9: 예측 글로벌 국면의 전이 행렬 · 전환 횟수 · bull/bear 비율 (긴 표)."""
    s = applied_bull.dropna().astype(bool)
    prev, cur = s.to_numpy()[:-1], s.to_numpy()[1:]
    rows = []
    for name, f in (("bull", True), ("bear", False)):
        from_mask = prev == f
        n = int(from_mask.sum())
        rows.append({"item": f"from_{name}_to_bull", "value": float(np.mean(cur[from_mask])) if n else np.nan})
        rows.append({"item": f"from_{name}_to_bear", "value": float(np.mean(~cur[from_mask])) if n else np.nan})
    n_tr = int((prev != cur).sum())
    years = len(s) / periods
    rows += [{"item": "n_transitions", "value": n_tr},
             {"item": "transitions_per_year", "value": n_tr / years if years > 0 else np.nan},
             {"item": "pct_bull", "value": float(s.mean())},
             {"item": "pct_bear", "value": float(1.0 - s.mean())}]
    return pd.DataFrame(rows).set_index("item")


def conditional_returns(returns: pd.DataFrame, regimes: Mapping[str, pd.Series],
                        periods: int = PERIODS) -> pd.DataFrame:
    """Exhibit 10 · 12: 자산별 연율 평균 수익률 · 변동성 (regimes[자산] 이 bull / bear 인 적용일).

    regimes 는 {자산: 적용일 bull 여부}. 글로벌 국면 조건부면 모든 자산에 같은 Series 를 준다.
    """
    rows = {}
    for a, bull in regimes.items():
        r = returns[a]
        b = bull.reindex(r.index)
        row = {}
        for label, mask in (("bull", b == True), ("bear", b == False)):  # noqa: E712
            x = r[mask.fillna(False).astype(bool).to_numpy()]
            row[f"avg_{label}"] = float(x.mean() * periods) if len(x) else np.nan
            row[f"vol_{label}"] = float(x.std() * np.sqrt(periods)) if len(x) > 1 else np.nan
            row[f"n_{label}"] = len(x)
        rows[a] = row
    return pd.DataFrame(rows).T


def forecast_accuracy(table: pd.DataFrame, delay: int = 1) -> Dict[str, float]:
    """Exhibit 11: 예측 국면 vs 사후 기준 국면 (ref_regime). bear(=1) 를 양성으로 본다.

    t 일 신호의 예측(``regime``, bear 확률 ``prob_1``) 을 t+delay 일의 기준 국면과 비교한다.
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    if "ref_regime" not in table.columns:
        return {}
    pred = table["regime"].shift(delay)
    score = table["prob_1"].shift(delay)
    ok = pred.notna() & table["ref_regime"].notna()
    y = table.loc[ok, "ref_regime"].astype(int).to_numpy()
    yp = pred[ok].astype(int).to_numpy()
    out = {"n": int(ok.sum()), "accuracy": float(accuracy_score(y, yp)),
           "precision": float(precision_score(y, yp, zero_division=np.nan)),
           "recall": float(recall_score(y, yp, zero_division=np.nan)),
           "f1": float(f1_score(y, yp, zero_division=np.nan)),
           "roc_auc": float(roc_auc_score(y, score[ok].to_numpy())) if len(np.unique(y)) == 2 else np.nan,
           "pct_bear_pred": float(np.mean(yp == 1)), "pct_bear_ref": float(np.mean(y == 1))}
    return out
