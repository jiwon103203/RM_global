"""dual-regime 그림 (``regime_jm.plotting`` 의 스타일 · 색 순서를 그대로 쓴다)."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from regime_jm.plotting import BEAR_WASH, INK, LW, MUTED, SERIES, _save, _shade_state, plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .portfolio import BENCHMARK, BUY_HOLD
from .universe import RISK_FREE, UNIVERSE

def _bear_series(applied_bull: pd.Series) -> pd.Series:
    """적용일 bull 여부 → _shade_state 용 상태 (1 = bear)."""
    return (~applied_bull.fillna(True).astype(bool)).astype(int)


def plot_wealth(results: Mapping[str, pd.DataFrame], applied_bull: pd.Series, path: str,
                title: str = "Wealth of benchmark and dual-regime strategies (log scale)") -> str:
    """Exhibit 17: 전략별 자산 곡선 (로그) + 글로벌 bear 적용일 음영. Buy-and-Hold · 75/25 는 회색 계열."""
    fig, ax = plt.subplots(figsize=(11, 5.6))
    any_r = next(iter(results.values()))
    _shade_state(ax, _bear_series(applied_bull.reindex(any_r.index)), 1)
    k = 0
    for name, r in results.items():
        wealth = (1.0 + r["ret"]).cumprod()
        if name in (BUY_HOLD, BENCHMARK):
            color, lw, ls = (MUTED, LW, "-") if name == BUY_HOLD else (INK, LW, "--")
        else:
            color, lw, ls = SERIES[k % len(SERIES)], LW + (0.6 if k == 0 else 0.0), "-"
            k += 1
        ax.plot(wealth.index, wealth, color=color, lw=lw, ls=ls, label=name)
        ax.annotate(f"{wealth.iloc[-1]:.1f}x", (wealth.index[-1], wealth.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", color=color, fontsize=7, va="center")
    ax.set_yscale("log")
    ax.set_ylabel("Wealth (log scale)")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color=BEAR_WASH, label="Global bear (forecast)"))
    ax.legend(handles=handles, loc="upper left", ncol=2)
    ax.set_title(title)
    return _save(fig, path)


def plot_asset_sets(bmda: pd.DataFrame, bmga: pd.DataFrame, global_bull: pd.Series, freq: pd.DataFrame,
                    path: str) -> str:
    """Exhibit 15: 글로벌 bear 일의 BMDA (위) · bull 일의 BMGA (아래) 구성 heatmap, 오른쪽에 편입 비율."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.2), sharex=True)
    idx = global_bull.index
    for ax, table, which, regime_days, color in ((axes[0], bmda, "BMDA", ~global_bull, "#e34948"),
                                                 (axes[1], bmga, "BMGA", global_bull, "#1baf7a")):
        cols = list(table.columns)
        Z = table.to_numpy(dtype=float).T
        Z = np.where(regime_days.to_numpy()[None, :], Z, np.nan)
        ax.imshow(np.where(regime_days.to_numpy()[None, :], 0.08, np.nan).repeat(len(cols), axis=0), aspect="auto",
                  interpolation="nearest", cmap=ListedColormap([color]), vmin=0, vmax=1, alpha=0.4,
                  extent=(-0.5, len(idx) - 0.5, len(cols) - 0.5, -0.5))
        ax.imshow(np.where(Z > 0, 1.0, np.nan), aspect="auto", interpolation="nearest",
                  cmap=ListedColormap([color]), vmin=0, vmax=1,
                  extent=(-0.5, len(idx) - 0.5, len(cols) - 0.5, -0.5))
        ax.set_yticks(range(len(cols)), cols)
        ax.grid(False)
        sub = freq[freq["set"] == which].set_index("period")
        periods = list(sub.index)
        for j, p in enumerate(periods):
            ax.text(1.005 + 0.06 * j, 1.01, p.replace("-", "\n"), transform=ax.transAxes, fontsize=7, ha="left",
                    va="bottom", color=INK)
            for i, c in enumerate(cols):
                v = sub.at[p, c] if c in sub.columns else np.nan
                ax.text(1.005 + 0.06 * j, 1 - (i + 0.5) / len(cols), "-" if pd.isna(v) else f"{v:.0%}",
                        transform=ax.transAxes, fontsize=7, va="center", ha="left", color=INK)
        label = "global bear" if which == "BMDA" else "global bull"
        ax.set_title(f"{which} set on {label} days (darker = selected)")
    ticks = np.linspace(0, len(idx) - 1, min(12, len(idx))).astype(int)
    axes[1].set_xticks(ticks, [idx[i].strftime("%Y-%m") for i in ticks], rotation=0)
    fig.subplots_adjust(right=0.82)
    return _save(fig, path)


def plot_global_regimes(returns: pd.DataFrame, applied_bull: pd.Series, assets: Sequence[str], path: str) -> str:
    """Exhibit 8: 역할(growth · income · inflation-hedge · safe-haven)별 자산 자산곡선 + 글로벌 bear 음영."""
    roles = {}
    for a in list(assets) + [RISK_FREE]:
        role = "safe-haven" if a == RISK_FREE else UNIVERSE[a].role if a in UNIVERSE else "other"
        roles.setdefault(role, []).append(a)
    order = [r for r in ("growth", "income", "inflation-hedge", "safe-haven", "other") if r in roles]
    idx = applied_bull.dropna().index
    bear = _bear_series(applied_bull.loc[idx])
    pct = 1.0 - applied_bull.loc[idx].astype(bool).mean()
    n_shift = int((bear.diff().fillna(0) != 0).sum())
    fig, axes = plt.subplots(len(order), 1, figsize=(11, 3.0 * len(order)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, role in zip(axes, order):
        _shade_state(ax, bear, 1)
        for j, a in enumerate(roles[role]):
            w = (1.0 + returns.loc[idx, a]).cumprod()
            ax.plot(w.index, w, color=SERIES[j % len(SERIES)], lw=LW, label=a)
        ax.set_yscale("log")
        ax.set_ylabel("Wealth (log)")
        ax.legend(loc="upper left", ncol=5)
        ax.set_title(f"{role.capitalize()} assets (global bear {pct:.0%} of days, {n_shift} regime shifts)")
    return _save(fig, path)


def plot_jump_penalties(lambdas: pd.DataFrame, path: str, assets: Optional[Sequence[str]] = None) -> str:
    """Exhibit 22: 재추정별 검증으로 고른 jump penalty λ* (자산별 small multiples, 시드 평균)."""
    assets = list(assets or lambdas.columns)
    n = len(assets)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 1.9 * nrow + 0.6), sharex=True, sharey=True, squeeze=False)
    for ax, a in zip(axes.ravel(), assets):
        s = lambdas[a].dropna()
        ax.plot(s.index, s, color=SERIES[0], lw=1.0, marker="o", ms=2.5)
        ax.set_title(a, fontsize=9)
        ax.set_ylabel("λ*")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle("Jump penalty selected on the validation window (0/1 RiskFree-Asset Sharpe)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    return _save(fig, path)


def plot_asset_regimes(returns: pd.DataFrame, asset_bull: pd.DataFrame, path: str) -> str:
    """Exhibit 14 류: 자산별 Buy-and-Hold 자산곡선 + 자산별 bear 예측 음영 (small multiples)."""
    assets = list(asset_bull.columns)
    n = len(assets)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.1 * nrow + 0.4), sharex=True, squeeze=False)
    for ax, a in zip(axes.ravel(), assets):
        bull = asset_bull[a].reindex(returns.index).dropna()
        w = (1.0 + returns.loc[bull.index, a]).cumprod()
        _shade_state(ax, _bear_series(bull), 1)
        ax.plot(w.index, w, color=SERIES[0], lw=1.0)
        ax.set_yscale("log")
        ax.set_title(f"{a} (asset-specific bear {1 - bull.astype(bool).mean():.0%})", fontsize=9)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return _save(fig, path)


def plot_tc_sensitivity(table: pd.DataFrame, path: str) -> str:
    """Exhibit 23: 거래비용별 Sharpe (전략별 선)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, (name, grp) in enumerate(table.groupby("strategy", sort=False)):
        ax.plot(grp["cost_bps"], grp["sharpe"], color=SERIES[j % len(SERIES)], lw=LW, marker="o", ms=3, label=name)
    ax.set_xlabel("One-way transaction cost (bps)")
    ax.set_ylabel("Sharpe")
    ax.legend(loc="lower left")
    ax.set_title("Transaction cost sensitivity")
    return _save(fig, path)
