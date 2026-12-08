"""Step 1-2: 자산별 국면 식별 · 다음 날 예측 (RegimeMamba).

논문은 SJM(식별) + XGBoost(다음 날 예측) 이지만 여기서는 모델을 RegimeMamba 로 바꾼다. 자산마다 (글로벌 = LargeCap,
자산별 = 나머지 9개) 단일 자산 파이프라인 ``regime_jm`` 을 그대로 쓴다:

  1. 피처: 자산 수익률(기본 rf 초과수익률)의 minimalist 12개 (ret · DD-log · sortino × half-life 1·5·10·21)
  2. 재추정 d (분기 첫 거래일, 2000-01 부터) 마다 (Algorithm 2)
       - 검증: d 직전 2년 V 앞의 8년 학습창으로 Mamba 를 학습하고 hidden 벡터로 jump penalty 후보(10..100)마다 Jump Model
         적합 → V 온라인 추론 → 0/1 RiskFree-Asset 전략(10bp)의 Sharpe 가 가장 큰 λ 선택 (``regime_jm.dynamic``)
       - 본 학습: d 직전 10년(8년 + V)으로 Mamba → Jump Model(λ*) 을 다시 학습 (``regime_jm.rolling``)
       - 테스트: [d, 다음 분기) 를 온라인 추론. t 일 상태 확률은 t 일까지의 데이터만 쓰며 t+1 일 국면 예측으로 쓴다
  3. 상태 0 = bull (평균 수익률이 높은 상태, sort_by="cumret"), 1 = bear. 전환 기준 0.7 을 적용한 국면이 ``regime``.
시드가 여러 개면 시드별 상태 확률을 평균한 뒤 전환 기준을 적용한다.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from regime_jm import mamba_encoder
from regime_jm.dynamic import DynamicTuner
from regime_jm.features import build_features, expand_feature_names
from regime_jm.rolling import run_rolling_jm, state_label, switching_regimes

from .config import DualRegimeConfig
from .universe import Universe

logger = logging.getLogger(__name__)
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


@dataclass
class AssetForecast:
    """자산 하나의 Step 1-2 결과.

    regimes   신호일별: regime (전환 기준 적용) · label · prob_0 (bull) · prob_1 (bear) · raw_regime (argmax) ·
              refit_date · ref_regime (사후 기준) [· 시드별 regime_seed<s> · agreement]
    params    재추정 × 상태별 파라미터 (seed 열), tuning: 재추정 × λ 후보 검증 성과 (seed 열, selected = λ*)
    """
    asset: str
    regimes: pd.DataFrame
    features: Optional[pd.DataFrame] = None
    params: Optional[pd.DataFrame] = None
    tuning: Optional[pd.DataFrame] = None
    valid_regimes: Optional[pd.DataFrame] = None
    mamba_log: Optional[pd.DataFrame] = None
    tuning_mamba_log: Optional[pd.DataFrame] = None
    seeds: List[int] = field(default_factory=list)


def forecast_asset(cfg: DualRegimeConfig, asset: str, data: pd.DataFrame, seed: int, device: Optional[str] = None,
                   extra: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """자산 하나 · 시드 하나의 롤링 RegimeMamba (모듈 docstring 2). data = ``Universe.asset_frame(asset)``."""
    acfg = cfg.asset_config(asset, seed, device)
    signal = (data["ret"] if cfg.feature_return == "excess" else data["asset_ret"]).rename(asset)
    X, context = build_features(signal, acfg.feature_set, extra=extra, remove=acfg.remove_series, warmup=acfg.warmup,
                                return_context=True, keep=acfg.use_features or None)
    encoder = None
    if acfg.encoder == "mamba":
        dev = mamba_encoder.resolve_device(acfg.device)
        encoder = mamba_encoder.MambaEncoder(acfg, dev, context=context if acfg.mamba_warmup_context else None)
    tuner = DynamicTuner(acfg, data, encoder) if acfg.dynamic else None
    pinned = expand_feature_names(X.columns, acfg.pin_features)
    logger.info("%s (seed %d): %d features, %d rows (%s ~ %s)%s", asset, seed, X.shape[1], len(X),
                X.index[0].date(), X.index[-1].date(), f", mamba on {encoder.device}" if encoder else "")
    res = run_rolling_jm(X, signal, model=acfg.model, cont=acfg.cont, n_states=acfg.n_states,
                         jump_penalty=acfg.jump_penalty, max_feats=acfg.max_feats, pinned=pinned or None,
                         train_window=acfg.train_window, min_train=acfg.min_train, refit_months=acfg.refit_months,
                         start=acfg.oos_start, clip_mul=acfg.clip_mul, grid_size=acfg.grid_size, n_init=acfg.n_init,
                         random_state=acfg.seed, encoder=encoder, tuner=tuner,
                         reference_labels=cfg.reference_labels)
    tag = {"asset": asset, "seed": seed}
    return {
        **tag,
        "features": X,
        "regimes": res.regimes,
        "params": res.params.assign(**tag),
        "tuning": None if tuner is None else tuner.history_frame().assign(**tag),
        "valid_regimes": None if tuner is None else tuner.valid_regimes_frame(),
        "mamba_log": None if encoder is None else encoder.history_frame().assign(**tag),
        "tuning_mamba_log": None if tuner is None or tuner.mamba_log_frame() is None
        else tuner.mamba_log_frame().assign(**tag),
    }


def combine_seeds(tables: Dict[int, pd.DataFrame], threshold: Optional[float], n_states: int = 2) -> pd.DataFrame:
    """시드별 국면표 → 상태 확률 평균 + 전환 기준 국면 (시드가 하나면 그 시드의 확률에 전환 기준만 적용)."""
    seeds = list(tables)
    idx = tables[seeds[0]].index
    for t in tables.values():
        idx = idx.intersection(t.index)
    prob_cols = [f"prob_{k}" for k in range(n_states)]
    P = np.mean([tables[s].loc[idx, prob_cols].to_numpy(dtype=float) for s in seeds], axis=0)
    regime = switching_regimes(P, threshold)
    out = pd.DataFrame({"regime": regime, "label": [state_label(k, n_states) for k in regime]}, index=idx)
    for k, c in enumerate(prob_cols):
        out[c] = P[:, k]
    out["raw_regime"] = P.argmax(axis=1)
    out["refit_date"] = tables[seeds[0]].loc[idx, "refit_date"]
    if all("ref_regime" in t.columns for t in tables.values()):
        refs = np.column_stack([tables[s].loc[idx, "ref_regime"].to_numpy(dtype=int) for s in seeds])
        out["ref_regime"] = np.array([np.bincount(r, minlength=n_states).argmax() for r in refs])  # 다수결
    if len(seeds) > 1:
        by_seed = np.column_stack([switching_regimes(tables[s].loc[idx, prob_cols].to_numpy(dtype=float), threshold)
                                   for s in seeds])
        for j, s in enumerate(seeds):
            out[f"regime_seed{s}"] = by_seed[:, j]
        out["agreement"] = (by_seed == regime[:, None]).mean(axis=1)
    out.index.name = "date"
    return out


def _concat(parts: Sequence[Optional[pd.DataFrame]]) -> Optional[pd.DataFrame]:
    parts = [p for p in parts if p is not None and len(p)]
    return pd.concat(parts, ignore_index=True) if parts else None


def assemble(cfg: DualRegimeConfig, asset: str, runs: Dict[int, Dict[str, Any]]) -> AssetForecast:
    seeds = list(runs)
    valid = [r["valid_regimes"].assign(seed=s) for s, r in runs.items() if r.get("valid_regimes") is not None]
    return AssetForecast(
        asset=asset,
        regimes=combine_seeds({s: r["regimes"] for s, r in runs.items()}, cfg.switch_threshold, cfg.n_states),
        features=runs[seeds[0]]["features"],
        params=_concat([r["params"] for r in runs.values()]),
        tuning=_concat([r["tuning"] for r in runs.values()]),
        valid_regimes=pd.concat(valid) if valid else None,
        mamba_log=_concat([r["mamba_log"] for r in runs.values()]),
        tuning_mamba_log=_concat([r["tuning_mamba_log"] for r in runs.values()]),
        seeds=seeds,
    )


# ---------------------------------------------------------------------------
# 실행 (순차 또는 프로세스 병렬)
# ---------------------------------------------------------------------------

class _JobTag(logging.Filter):
    def __init__(self, tag: str):
        super().__init__()
        self.tag = f"[{tag}] "

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = f"{self.tag}{record.msg}"
        return True


def _init_worker(level: Optional[int]) -> None:
    if level is not None:
        logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")
        logging.getLogger("matplotlib").setLevel(logging.WARNING)


def _worker(tag: str, fn: Callable, args: tuple):
    for handler in logging.getLogger().handlers:
        for f in [f for f in handler.filters if isinstance(f, _JobTag)]:
            handler.removeFilter(f)
        handler.addFilter(_JobTag(tag))
    return fn(*args)


_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@contextlib.contextmanager
def _worker_threads(workers: int):
    """작업 프로세스마다 BLAS/OpenMP 스레드를 CPU 코어 / workers 개로 제한한다 (이미 지정돼 있으면 그대로)."""
    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    n = str(max(1, (os.cpu_count() or 1) // workers))
    for k in _THREAD_VARS:
        os.environ.setdefault(k, n)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_jobs(jobs: Dict[Tuple[str, int], Tuple[Callable, tuple]], workers: int = 1) -> Dict[Tuple[str, int], Any]:
    """{(자산, 시드): (함수, 인자)} → {(자산, 시드): 결과}. workers > 1 이면 spawn 프로세스 풀에서 동시에 실행한다."""
    keys = list(jobs)
    workers = min(workers, len(keys))
    if workers <= 1:
        out = {}
        for i, key in enumerate(keys, start=1):
            logger.info("forecast %s seed %d (%d/%d)", key[0], key[1], i, len(keys))
            fn, args = jobs[key]
            out[key] = fn(*args)
        return out
    logger.info("running %d forecast jobs on %d worker processes", len(keys), workers)
    level = logger.getEffectiveLevel() if logging.getLogger().handlers else None
    with _worker_threads(workers), ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                                       initializer=_init_worker, initargs=(level,)) as pool:
        futures = {pool.submit(_worker, f"{a} seed {s}", *jobs[(a, s)]): (a, s) for a, s in keys}
        pending, n_done = set(futures), 0
        while pending:
            done, pending = wait(pending, return_when=FIRST_EXCEPTION)
            for f in done:
                if f.exception() is not None:
                    for p in pending:
                        p.cancel()
                    raise f.exception()
                n_done += 1
                logger.info("forecast %s seed %d done (%d/%d)", *futures[f], n_done, len(keys))
        return {futures[f]: f.result() for f in futures}


def run_forecasts(cfg: DualRegimeConfig, universe: Universe,
                  extra: Optional[pd.DataFrame] = None) -> Dict[str, AssetForecast]:
    """모든 위험자산 (글로벌 자산 포함) × 시드의 Step 1-2 를 돌려 자산별 ``AssetForecast`` 로 합친다."""
    if cfg.encoder == "mamba":  # GPU 가 없으면 학습 전에 실패
        for dev in cfg.asset_devices or (cfg.device,):
            mamba_encoder.resolve_device(dev)
    seeds = cfg.seed_list
    jobs: Dict[Tuple[str, int], Tuple[Callable, tuple]] = {}
    for i, (asset, seed) in enumerate((a, s) for a in cfg.assets for s in seeds):
        device = cfg.asset_devices[i % len(cfg.asset_devices)] if cfg.asset_devices else None
        jobs[(asset, seed)] = (forecast_asset, (cfg, asset, universe.asset_frame(asset), seed, device, extra))
    results = run_jobs(jobs, cfg.asset_workers)
    return {a: assemble(cfg, a, {s: results[(a, s)] for s in seeds}) for a in cfg.assets}


# ---------------------------------------------------------------------------
# 저장 · 불러오기
# ---------------------------------------------------------------------------

def save_forecast(fc: AssetForecast, out_dir: str) -> None:
    folder = os.path.join(out_dir, "assets", fc.asset)
    os.makedirs(folder, exist_ok=True)
    for name, df, index in (("regimes.csv", fc.regimes, True), ("features.csv", fc.features, True),
                            ("refit_params.csv", fc.params, False), ("dynamic_tuning.csv", fc.tuning, False),
                            ("dynamic_valid_regimes.csv", fc.valid_regimes, True),
                            ("mamba_train_log.csv", fc.mamba_log, False),
                            ("dynamic_mamba_train_log.csv", fc.tuning_mamba_log, False)):
        if df is not None:
            df.to_csv(os.path.join(folder, name), index=index, encoding="utf-8-sig")


def load_forecasts(folder: str, assets: Sequence[str], threshold: Optional[float],
                   n_states: int = 2) -> Dict[str, AssetForecast]:
    """이전 실행(``out_dir``)의 assets/<자산>/regimes.csv 를 읽는다. 국면은 지금 설정의 전환 기준으로 확률에서 다시 만든다."""
    out = {}
    for a in assets:
        path = os.path.join(folder, "assets", a, "regimes.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} 가 없습니다 (--regimes-from 폴더에 자산 {a} 의 국면이 필요합니다)")
        reg = pd.read_csv(path, index_col=0, parse_dates=[0], encoding="utf-8-sig")
        reg.index.name = "date"
        reg["refit_date"] = pd.to_datetime(reg["refit_date"])
        prob_cols = [f"prob_{k}" for k in range(n_states)]
        reg["regime"] = switching_regimes(reg[prob_cols].to_numpy(dtype=float), threshold)
        reg["label"] = [state_label(k, n_states) for k in reg["regime"]]
        tuning = None
        tpath = os.path.join(folder, "assets", a, "dynamic_tuning.csv")
        if os.path.exists(tpath):
            tuning = pd.read_csv(tpath, parse_dates=["refit_date"], encoding="utf-8-sig")
        out[a] = AssetForecast(asset=a, regimes=reg, tuning=tuning)
        logger.info("loaded %s regimes: %d days (%s ~ %s)", a, len(reg), reg.index[0].date(), reg.index[-1].date())
    return out
