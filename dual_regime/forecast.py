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
시드가 여러 개면 시드별 상태 확률을 평균한 뒤 전환 기준을 적용한다. ``seed_mode="best"`` (``--seed-mode best``) 면
재추정마다 검증 점수가 가장 좋은 ``best_k`` 개 시드만 골라 그 시드들의 확률을 평균한다 (``select_seeds``):
  - 검증(기본, ``--no-dynamic`` 이 아님): 각 시드가 고른 λ(· lr) 후보의 직전 검증 구간 0/1 전략 성과 (dynamic_tuning 의
    selected 행 score, ``--dynamic-metric``, 클수록 좋음)
  - ``--no-dynamic --encoder mamba``: 학습창 뒤쪽 Mamba early stopping 검증 손실 (작을수록 좋음)
점수는 재추정일 이전 데이터로만 잰 값이라 고르는 데 테스트 구간 데이터를 쓰지 않는다 (``run_pipeline --seed-mode best
--best-k`` 와 같은 규칙: 같은 점수면 앞 시드, NaN 은 맨 뒤).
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
              refit_date · ref_regime (사후 기준) [· 시드별 regime_seed<s> · agreement] [· selected_seeds (best)]
    params    재추정 × 상태별 파라미터 (seed 열), tuning: 재추정 × λ 후보 검증 성과 (seed 열, selected = λ*)
    seed_regimes  (시드 2개 이상) 시드별 국면표를 세로로 이은 표 (seed 열) — --regimes-from 에서 시드를 다시 고를 때 쓴다
    selection     (seed_mode best) 재추정일 × 순위별 고른 시드와 검증 점수 (``select_seeds``)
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
    seed_regimes: Optional[pd.DataFrame] = None
    selection: Optional[pd.DataFrame] = None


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
                         random_state=acfg.seed, encoder=encoder, center_distance=acfg.center_distance,
                         tuner=tuner, reference_labels=cfg.reference_labels)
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


def combine_seeds(tables: Dict[int, pd.DataFrame], threshold: Optional[float], n_states: int = 2,
                  chosen: Optional[Dict[pd.Timestamp, Sequence[int]]] = None) -> pd.DataFrame:
    """시드별 국면표 → 상태 확률 평균 + 전환 기준 국면 (시드가 하나면 그 시드의 확률에 전환 기준만 적용).

    chosen ({재추정일: 시드 목록}, ``select_seeds``) 을 주면 날짜마다 그 날을 맡은 재추정에서 고른 시드의 확률만 평균하고
    (``--seed-mode best``), agreement · ref_regime 다수결도 고른 시드 안에서 계산하며 selected_seeds 열을 더한다.
    전환 기준은 이어 붙인 평균 확률 전체에 한 번 적용한다 (재추정 경계에서도 직전 국면을 이어 받음).
    """
    seeds = list(tables)
    idx = tables[seeds[0]].index
    for t in tables.values():
        idx = idx.intersection(t.index)
    prob_cols = [f"prob_{k}" for k in range(n_states)]
    probs = np.stack([tables[s].loc[idx, prob_cols].to_numpy(dtype=float) for s in seeds], axis=1)  # 날짜 × 시드 × 상태
    refit = pd.DatetimeIndex(tables[seeds[0]].loc[idx, "refit_date"])
    if chosen is None:
        W = np.full((len(idx), len(seeds)), 1.0 / len(seeds))
        picked = None
    else:
        for s in seeds[1:]:
            if not pd.DatetimeIndex(tables[s].loc[idx, "refit_date"]).equals(refit):
                raise ValueError(f"시드 {s} 의 재추정일이 시드 {seeds[0]} 와 다릅니다")
        W = np.zeros((len(idx), len(seeds)))
        picked = np.full(len(idx), "", dtype=object)
        for d, members in chosen.items():
            mask = np.asarray(refit == pd.Timestamp(d))
            for s in members:
                W[mask, seeds.index(s)] = 1.0 / len(members)
            picked[mask] = ",".join(str(s) for s in members)
        absent = pd.DatetimeIndex(pd.unique(refit[W.sum(axis=1) == 0]))
        if len(absent):
            raise ValueError(f"재추정일 {[d.date().isoformat() for d in absent]} 에 고른 시드가 없습니다")
    P = np.einsum("ns,nsk->nk", W, probs)
    regime = switching_regimes(P, threshold)
    out = pd.DataFrame({"regime": regime, "label": [state_label(k, n_states) for k in regime]}, index=idx)
    for k, c in enumerate(prob_cols):
        out[c] = P[:, k]
    out["raw_regime"] = P.argmax(axis=1)
    out["refit_date"] = tables[seeds[0]].loc[idx, "refit_date"]
    dist_cols = [c for c in tables[seeds[0]].columns if c.startswith("dist_")]
    for c in dist_cols:  # --centroid-distance: (고른) 시드의 중심점 거리 · 백분위 평균 (시드 하나면 그대로)
        if all(c in t.columns for t in tables.values()):
            out[c] = (W * np.column_stack([tables[s].loc[idx, c].to_numpy(dtype=float) for s in seeds])).sum(axis=1)
    if picked is not None:
        out["selected_seeds"] = picked
    if all("ref_regime" in t.columns for t in tables.values()):
        refs = np.column_stack([tables[s].loc[idx, "ref_regime"].to_numpy(dtype=int) for s in seeds])
        votes = np.stack([((refs == k) * W).sum(axis=1) for k in range(n_states)], axis=1)
        out["ref_regime"] = votes.argmax(axis=1)  # (고른) 시드 다수결, 동률이면 bull
    if len(seeds) > 1:
        by_seed = np.column_stack([switching_regimes(tables[s].loc[idx, prob_cols].to_numpy(dtype=float), threshold)
                                   for s in seeds])
        for j, s in enumerate(seeds):
            out[f"regime_seed{s}"] = by_seed[:, j]
        out["agreement"] = ((by_seed == regime[:, None]) * W).sum(axis=1)
    out.index.name = "date"
    return out


def seed_scores(tuning: Optional[pd.DataFrame], mamba_log: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, str, bool]:
    """시드를 고를 재추정별 검증 점수: (seed · refit_date · 점수 열 · 고른 시드의 정보 열 표, 점수 열 이름, 클수록 좋은가).

    검증 (dynamic_tuning 이 있음)  각 시드가 고른 후보의 검증 구간 score → valid_score (클수록 좋음), 그 후보의
                                    jump_penalty · mamba_lr · valid_start · valid_end 도 함께
    그 밖 (--encoder mamba)         Mamba early stopping 검증 손실 valid_loss (작을수록 좋음)
    """
    if tuning is not None and len(tuning) and {"selected", "score"} <= set(tuning.columns):
        sel = tuning.loc[tuning["selected"].astype(bool)]
        cols = ["seed", "refit_date", "score", "valid_start", "valid_end", "jump_penalty", "mamba_lr"]
        return sel[[c for c in cols if c in sel.columns]].rename(columns={"score": "valid_score"}), "valid_score", True
    if mamba_log is not None and len(mamba_log) and "valid_loss" in mamba_log.columns:
        cols = ["seed", "refit_date", "valid_loss", "mamba_lr"]
        return mamba_log[[c for c in cols if c in mamba_log.columns]], "valid_loss", False
    raise ValueError("시드를 고를 검증 점수가 없습니다: --seed-mode best 에는 검증 (--no-dynamic 이 아님) 또는 "
                     "--encoder mamba (Mamba 검증 손실) 가 필요합니다")


def select_seeds(scores: pd.DataFrame, column: str, maximize: bool, k: int, seeds: Sequence[int],
                 dates: Sequence) -> Tuple[Dict[pd.Timestamp, List[int]], pd.DataFrame]:
    """재추정일마다 검증 점수 상위 k 개 시드 (같은 점수면 앞 시드, NaN 은 맨 뒤).

    Returns: ({재추정일: 순위 순 시드 목록}, 선택표). 선택표는 재추정일 × 순위(rank 1..k) 마다 selected_seed · <column> ·
    고른 시드의 다른 점수 열 (jump_penalty 등) · 모든 시드의 점수 <column>_seed<s> 이다.
    """
    seeds = list(seeds)
    if not 1 <= k <= len(seeds):
        raise ValueError(f"--best-k ({k}) 는 1 이상 시드 수({len(seeds)}) 이하여야 합니다")
    dates = pd.DatetimeIndex(pd.to_datetime(pd.Index(dates))).unique()
    tables = {}
    for s in seeds:
        tab = scores.loc[scores["seed"] == s]
        tab = tab.set_index(pd.DatetimeIndex(pd.to_datetime(tab["refit_date"]))).drop(columns=["refit_date", "seed"])
        tab = tab[~tab.index.duplicated(keep="last")]
        absent = dates.difference(tab.index)
        if len(absent):
            raise ValueError(f"시드 {s} 에 재추정일 {[d.date().isoformat() for d in absent]} 의 검증 점수({column})가 "
                             "없습니다")
        tables[s] = tab.loc[dates]
    vals = np.column_stack([tables[s][column].to_numpy(dtype=float) for s in seeds])
    vals = np.where(np.isnan(vals), -np.inf if maximize else np.inf, vals)
    order = np.argsort(-vals if maximize else vals, axis=1, kind="stable")[:, :k]  # 같은 점수면 앞 시드
    chosen = {d: [seeds[j] for j in order[i]] for i, d in enumerate(dates)}
    rows = []
    for d, members in chosen.items():
        for r, s in enumerate(members, start=1):
            row = tables[s].loc[[d]].copy()
            row.insert(0, "selected_seed", s)
            row.insert(0, "rank", r)
            rows.append(row)
    selection = pd.concat(rows)
    for s in seeds:
        selection[f"{column}_seed{s}"] = tables[s].loc[selection.index, column].to_numpy()
    selection.index.name = "refit_date"
    return chosen, selection


def pick_seeds(tables: Dict[int, pd.DataFrame], tuning: Optional[pd.DataFrame], mamba_log: Optional[pd.DataFrame],
               k: int) -> Tuple[Dict[pd.Timestamp, List[int]], pd.DataFrame]:
    """시드별 국면표 · 검증 기록 → 재추정마다 고른 상위 k 개 시드와 선택표 (``seed_scores`` → ``select_seeds``)."""
    scores, column, maximize = seed_scores(tuning, mamba_log)
    seeds = list(tables)
    dates = pd.unique(pd.DatetimeIndex(tables[seeds[0]]["refit_date"]))
    return select_seeds(scores, column, maximize, k, seeds, dates)


def stack_seed_regimes(tables: Dict[int, pd.DataFrame], n_states: int = 2) -> pd.DataFrame:
    """시드별 국면표 → 세로로 이은 표 (seed · prob_k · refit_date [· ref_regime]), seed_regimes.csv 로 저장한다."""
    cols = [f"prob_{k}" for k in range(n_states)] + ["refit_date", "ref_regime"]
    parts = [t[[c for c in cols if c in t.columns]].assign(seed=s) for s, t in tables.items()]
    out = pd.concat(parts)
    out = out[["seed"] + [c for c in out.columns if c != "seed"]]
    out.index.name = "date"
    return out


def unstack_seed_regimes(frame: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    out = {}
    for s, grp in frame.groupby("seed", sort=False):
        t = grp.drop(columns="seed").copy()
        t["refit_date"] = pd.to_datetime(t["refit_date"])
        out[int(s)] = t
    return out


def _concat(parts: Sequence[Optional[pd.DataFrame]]) -> Optional[pd.DataFrame]:
    parts = [p for p in parts if p is not None and len(p)]
    return pd.concat(parts, ignore_index=True) if parts else None


def combine_forecast(cfg: DualRegimeConfig, tables: Dict[int, pd.DataFrame], tuning: Optional[pd.DataFrame],
                     mamba_log: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """시드별 국면표 → (자산 국면표, 선택표). seed_mode best 면 재추정마다 검증 상위 best_k 개 시드만 평균한다."""
    chosen = selection = None
    if cfg.best_seeds:
        if len(tables) < 2:
            raise ValueError("--seed-mode best 에는 시드가 2개 이상 필요합니다")
        if cfg.best_k >= len(tables):
            raise ValueError(f"--best-k ({cfg.best_k}) 는 시드 수({len(tables)})보다 작아야 합니다 "
                             "(시드를 모두 고르면 ensemble 과 같습니다)")
        chosen, selection = pick_seeds(tables, tuning, mamba_log, cfg.best_k)
    return combine_seeds(tables, cfg.switch_threshold, cfg.n_states, chosen), selection


def assemble(cfg: DualRegimeConfig, asset: str, runs: Dict[int, Dict[str, Any]]) -> AssetForecast:
    seeds = list(runs)
    valid = [r["valid_regimes"].assign(seed=s) for s, r in runs.items() if r.get("valid_regimes") is not None]
    tables = {s: r["regimes"] for s, r in runs.items()}
    tuning = _concat([r["tuning"] for r in runs.values()])
    mamba_log = _concat([r["mamba_log"] for r in runs.values()])
    regimes, selection = combine_forecast(cfg, tables, tuning, mamba_log)
    if selection is not None:
        n = selection.groupby(level=0)["selected_seed"].apply(list)
        logger.info("%s: top %d of %d seeds per refit, last refit %s -> seeds %s", asset, cfg.best_k, len(seeds),
                    n.index[-1].date(), n.iloc[-1])
    return AssetForecast(
        asset=asset,
        regimes=regimes,
        features=runs[seeds[0]]["features"],
        params=_concat([r["params"] for r in runs.values()]),
        tuning=tuning,
        valid_regimes=pd.concat(valid) if valid else None,
        mamba_log=mamba_log,
        tuning_mamba_log=_concat([r["tuning_mamba_log"] for r in runs.values()]),
        seeds=seeds,
        seed_regimes=stack_seed_regimes(tables, cfg.n_states) if len(seeds) > 1 else None,
        selection=selection,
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
        asset_extra = extra if not cfg.macro_assets or asset in cfg.macro_assets else None  # --macro-assets
        jobs[(asset, seed)] = (forecast_asset, (cfg, asset, universe.asset_frame(asset), seed, device, asset_extra))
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
                            ("dynamic_mamba_train_log.csv", fc.tuning_mamba_log, False),
                            ("seed_regimes.csv", fc.seed_regimes, True), ("seed_selection.csv", fc.selection, True)):
        if df is not None:
            df.to_csv(os.path.join(folder, name), index=index, encoding="utf-8-sig")


def _read_csv(path: str, dates: Sequence[str] = (), index_col=None) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=index_col, parse_dates=[0] if index_col is not None else False,
                     encoding="utf-8-sig")
    for c in dates:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def load_forecasts(folder: str, assets: Sequence[str], cfg: DualRegimeConfig) -> Dict[str, AssetForecast]:
    """이전 실행(``out_dir``)의 assets/<자산>/ 국면을 읽는다 (--regimes-from).

    시드가 여러 개였던 실행은 seed_regimes.csv (시드별 확률) 와 검증 기록 (dynamic_tuning.csv · mamba_train_log.csv) 으로
    지금 설정 (--seed-mode · --best-k · 전환 기준) 대로 시드를 다시 합친다. 시드가 하나였으면 regimes.csv 확률에 지금
    설정의 전환 기준만 다시 적용한다.
    """
    out = {}
    n_states = cfg.n_states
    prob_cols = [f"prob_{k}" for k in range(n_states)]
    for a in assets:
        base = os.path.join(folder, "assets", a)
        path = os.path.join(base, "regimes.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} 가 없습니다 (--regimes-from 폴더에 자산 {a} 의 국면이 필요합니다)")
        tuning = _read_csv(os.path.join(base, "dynamic_tuning.csv"), ("refit_date", "valid_start", "valid_end"))
        mamba_log = _read_csv(os.path.join(base, "mamba_train_log.csv"), ("refit_date",))
        stacked = _read_csv(os.path.join(base, "seed_regimes.csv"), ("refit_date",), index_col=0)
        selection = seed_regimes = None
        seeds: List[int] = []
        if stacked is not None:
            stacked.index.name = "date"
            tables = unstack_seed_regimes(stacked)
            seeds = list(tables)
            reg, selection = combine_forecast(cfg, tables, tuning, mamba_log)
            seed_regimes = stacked
        else:
            if cfg.best_seeds:
                raise ValueError(f"{base} 에 seed_regimes.csv 가 없어 시드를 다시 고를 수 없습니다 (시드가 하나였거나 "
                                 "이 기능 이전 실행). --seed-mode best 없이 쓰거나 여러 시드로 다시 학습하세요")
            reg = pd.read_csv(path, index_col=0, parse_dates=[0], encoding="utf-8-sig")
            reg.index.name = "date"
            reg["refit_date"] = pd.to_datetime(reg["refit_date"])
            reg["regime"] = switching_regimes(reg[prob_cols].to_numpy(dtype=float), cfg.switch_threshold)
            reg["label"] = [state_label(k, n_states) for k in reg["regime"]]
        out[a] = AssetForecast(asset=a, regimes=reg, tuning=tuning, mamba_log=mamba_log, seeds=seeds,
                               seed_regimes=seed_regimes, selection=selection)
        logger.info("loaded %s regimes: %d days (%s ~ %s)%s", a, len(reg), reg.index[0].date(), reg.index[-1].date(),
                    f", {len(seeds)} seeds" + (f" (top {cfg.best_k} per refit)" if selection is not None else "")
                    if seeds else "")
    return out
