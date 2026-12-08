"""--dynamic: 재추정마다 테스트 구간 직전 검증 구간의 성과로 jump penalty · Mamba learning rate 를 고른다.

``rolling.run_rolling_jm`` 의 ``tuner`` 로 호출되며, 테스트 구간 [d, 다음 재추정) 을 맡을 재추정 시점 d 마다
  1. 검증 구간 V = [d - ``dynamic_valid_months`` 개월, d) 의 거래일 (기본 6개월 = 1·7월 재추정이면 직전 반기).
     검증용 학습창은 V 시작 직전 최대 ``dynamic_train_window`` (기본 ``train_window``) 행이며, ``min_train`` 행보다
     적거나 V 가 너무 짧은 재추정 시점은 건너뛴다 (그래서 첫 테스트 구간이 일반 실행보다 늦게 시작한다).
     dual-regime 논문(Algorithm 2)이면 검증용 학습창 8년 · V 2년 · 본 학습창 10년(= 8년 + V)이다.
  2. 후보 (learning rate × jump penalty) 마다 검증용 학습창으로 학습하고 V 를 온라인 추론해, 같은 설정
     (delay · 거래비용 · 현금 비중 · backtest_ret) 의 0/1 전략을 V 에서 백테스트한 뒤 ``dynamic_metric`` 을 잰다.
     V 의 국면은 ``switch_threshold`` 가 있으면 그 전환 기준(``rolling.switching_regimes``), 없으면 argmax 이다.
     Mamba 는 learning rate 후보마다 한 번만 학습하고, jump penalty 후보는 그 hidden 벡터로 Jump Model 만 다시 적합한다.
  3. 지표가 가장 큰 후보(같으면 후보 목록 앞쪽, lr → jump penalty 순)를 골라 d 직전 학습창 전체(V 포함)로 다시
     학습하고 테스트 구간을 추론한다. 고른 learning rate 는 본 학습 인코더에 설정한다.
고른 후보의 V 상태 확률은 ``valid_regimes_frame()`` 으로 남겨 --separate 의 섞는 비중을 고를 때 쓴다
(``run_pipeline.dynamic_blend``: 타깃별 V 확률을 비중 후보마다 섞어 같은 지표로 고른다).
검증 · 선택은 d 이전 피처 · 수익률만 쓰므로 인과적이다.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .backtest import performance_metrics, run_0_1_strategy
from .rolling import switching_regimes

logger = logging.getLogger(__name__)

MIN_VALID_ROWS = 20  # 검증 구간 최소 거래일
RECORD_METRICS = ("cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "avg_weight", "n_trades",
                  "information_ratio")

# fit(X_fit, y_fit, X_new, jump_penalty) → X_fit 으로 적합한 Jump Model 의 X_new 온라인 상태 확률
FitFn = Callable[[pd.DataFrame, pd.Series, pd.DataFrame, float], pd.DataFrame]


def score_regimes(cfg, data: pd.DataFrame, regime: pd.Series) -> Tuple[float, Dict[str, Any]]:
    """검증 구간 국면으로 0/1 전략(cfg 의 delay · 비용 · 현금 비중 · backtest_ret)을 백테스트해
    (``cfg.dynamic_metric`` 값, 성과 지표) 를 돌려준다. 지표를 계산할 수 없으면 (예: 내내 현금이라 초과수익 변동성 0)
    0 으로 본다.
    """
    strat = run_0_1_strategy(regime, data, delay=cfg.delay, bear_state=cfg.n_states - 1, min_cash=cfg.min_cash,
                             max_cash=cfg.max_cash, cost_buy=cfg.cost_buy, cost_sell=cfg.cost_sell,
                             mode=cfg.backtest_ret)
    bench = strat["bench_ret"] if cfg.backtest_ret == "relative" else None
    metrics = performance_metrics(strat["strat_ret"], strat["rf_ret"], bench, strat["weight"])
    value = metrics.get(cfg.dynamic_metric, np.nan)
    return (float(value) if value is not None and np.isfinite(value) else 0.0), metrics


def metric_columns(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """검증 기록에 남길 성과 지표."""
    return {k: metrics[k] for k in RECORD_METRICS if k in metrics}


class DynamicTuner:
    """``tuner(X, y, pos, fit)`` → 재추정 pos (테스트 구간 시작 행) 에 쓸 {"jump_penalty": .., "mamba_lr": ..}.

    ``cfg`` 는 ``PipelineConfig`` (``dynamic_*``, 백테스트 설정을 읽는다), ``data`` 는 ``prepare_inputs`` 결과
    (검증 구간 백테스트용), ``encoder`` 는 본 학습 ``MambaEncoder`` (없으면 jump penalty 만 고른다).
    후보별 검증 성과는 ``history_frame()``, 검증용 Mamba 학습 기록은 ``mamba_log_frame()``, 고른 후보의 검증 구간
    국면 · 상태 확률은 ``valid_regimes_frame()`` 으로 볼 수 있다.
    """

    def __init__(self, cfg, data: pd.DataFrame, encoder=None):
        self.cfg = cfg
        self.data = data
        self.encoder = encoder
        self.jump_penalties = tuple(float(v) for v in cfg.dynamic_jp_grid)
        self.lrs: Tuple[Optional[float], ...] = (tuple(float(v) for v in cfg.dynamic_lr_grid)
                                                 if encoder is not None else (None,))
        self.records: List[Dict[str, Any]] = []
        self.mamba_logs: List[pd.DataFrame] = []
        self.valid_regimes: List[pd.DataFrame] = []

    @property
    def min_valid_rows(self) -> int:
        return max(MIN_VALID_ROWS, self.cfg.delay + 2)

    @property
    def requirement(self) -> str:
        """재추정 시점을 쓰기 위한 조건 (오류 메시지용)."""
        return (f"--dynamic 은 검증 구간({self.cfg.dynamic_valid_months}개월) 이전에 최소 {self.cfg.min_train}행, "
                f"검증 구간에 최소 {self.min_valid_rows}행이 필요합니다")

    def valid_start(self, index: pd.DatetimeIndex, pos: int) -> int:
        """테스트 구간 시작 행 pos 직전 ``dynamic_valid_months`` 개월 검증 구간의 첫 행."""
        return int(index.searchsorted(index[pos] - pd.DateOffset(months=self.cfg.dynamic_valid_months)))

    def feasible(self, index: pd.DatetimeIndex, pos: int) -> bool:
        """검증용 학습창(≥ min_train 행)과 검증 구간을 둘 수 있는 재추정 시점인가."""
        v = self.valid_start(index, pos)
        return v >= self.cfg.min_train and pos - v >= self.min_valid_rows

    def score(self, regime: pd.Series) -> Tuple[float, Dict[str, Any]]:
        """검증 구간 국면의 (``dynamic_metric`` 값, 성과 지표) (``score_regimes``)."""
        return score_regimes(self.cfg, self.data, regime)

    def __call__(self, X: pd.DataFrame, y: pd.Series, pos: int, fit: FitFn) -> Dict[str, float]:
        c = self.cfg
        d = X.index[pos]
        v = self.valid_start(X.index, pos)
        vlo = max(0, v - (c.dynamic_train_window or c.train_window))
        y_fit = y.iloc[vlo:v]
        base = {"refit_date": d, "valid_start": X.index[v], "valid_end": X.index[pos - 1], "n_valid": pos - v,
                "n_valid_train": v - vlo}
        rows: List[Dict[str, Any]] = []
        probas: List[pd.DataFrame] = []
        for lr in self.lrs:
            if lr is None:
                H_fit, H_val = X.iloc[vlo:v], X.iloc[v:pos]
            else:  # 본 학습과 같은 시드로 lr 만 바꿔 검증용 학습창에서 학습 → [검증 학습창 + V] hidden 벡터
                enc = self.encoder.clone(mamba_lr=lr, seed=self.encoder.cfg.seed + len(self.encoder.history))
                H = enc(X, y, vlo, v, pos)
                H_fit, H_val = H.iloc[:v - vlo], H.iloc[v - vlo:]
                log = enc.history_frame()
                log["refit_date"] = d
                log.insert(1, "valid_start", X.index[v])
                self.mamba_logs.append(log)
            for jp in self.jump_penalties:
                proba = fit(H_fit, y_fit, H_val, jp)
                regime = pd.Series(switching_regimes(proba.to_numpy(), getattr(c, "switch_threshold", None)),
                                   index=proba.index)
                value, metrics = self.score(regime)
                row = dict(base)
                if lr is not None:
                    row["mamba_lr"] = lr
                row.update(jump_penalty=jp, score=value, selected=False)
                row.update(metric_columns(metrics))
                rows.append(row)
                probas.append(proba)

        i_best = int(np.argmax([r["score"] for r in rows]))  # 같은 점수면 앞쪽 후보
        best = rows[i_best]
        best["selected"] = True
        self.records.extend(rows)
        proba = probas[i_best]
        valid = pd.DataFrame({"refit_date": d,
                              "regime": switching_regimes(proba.to_numpy(), getattr(c, "switch_threshold", None))},
                             index=proba.index)
        for k in proba.columns:
            valid[f"prob_{k}"] = proba[k].to_numpy()
        self.valid_regimes.append(valid)
        choice = {"jump_penalty": best["jump_penalty"]}
        if self.encoder is not None:
            choice["mamba_lr"] = best["mamba_lr"]
            self.encoder.cfg = dataclasses.replace(self.encoder.cfg, mamba_lr=best["mamba_lr"])
        logger.info("dynamic %s: valid %s~%s (%d days, %d candidates) → jump penalty %g%s (%s %.3f)", d.date(),
                    base["valid_start"].date(), base["valid_end"].date(), base["n_valid"], len(rows),
                    best["jump_penalty"], f", lr {best['mamba_lr']:g}" if "mamba_lr" in best else "",
                    c.dynamic_metric, best["score"])
        return choice

    def history_frame(self) -> pd.DataFrame:
        """재추정 × 후보별 검증 성과 (selected = 고른 후보)."""
        return pd.DataFrame(self.records)

    def mamba_log_frame(self) -> Optional[pd.DataFrame]:
        """검증용 Mamba 학습 기록 (재추정 × learning rate 후보). 인코더가 없으면 None."""
        return pd.concat(self.mamba_logs, ignore_index=True) if self.mamba_logs else None

    def valid_regimes_frame(self) -> Optional[pd.DataFrame]:
        """재추정마다 고른 후보의 검증 구간 온라인 국면 · 상태 확률 (index: 날짜, refit_date 로 재추정 구분)."""
        if not self.valid_regimes:
            return None
        out = pd.concat(self.valid_regimes)
        out.index.name = "date"
        return out
