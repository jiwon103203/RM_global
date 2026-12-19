"""3) 6개월마다 재추정 + 재추정 사이 구간은 온라인 추론 (파이프라인의 핵심).

재추정 시점 d (1·7월 첫 영업일) 마다:
  1. d 이전 최대 ``train_window`` 행(최소 ``min_train``)만으로 DataClipperStd(3σ)·StandardScaler 를 fit
  2. ``init_model`` 로 모델을 만들고 ``fit(..., sort_by="cumret")`` → 상태 0 = bull, 마지막 상태 = bear
  3. [학습창 + 다음 재추정 전까지 구간] 을 이어 ``predict_proba_online`` 을 돌린 뒤 학습창 행을 잘라낸다.
     온라인 추론의 t 행 결과는 t 행까지의 피처만 쓰므로 해당 반기 구간이 인과적으로 추론된다.
  4. 재추정 파라미터(중심점, 연율 수익률·변동성, stay_prob)와 sjm 피처 가중치를 기록한다.

``encoder`` (예: ``mamba_encoder.MambaEncoder``) 를 주면 1 이전에 [학습창 + 구간] 피처를 그 창에서 학습한
표현(hidden 벡터)으로 바꾼 뒤 같은 절차로 Jump Model 을 적합한다.
``tuner`` (예: ``dynamic.DynamicTuner``, --dynamic) 를 주면 재추정마다 그 이전 데이터로 jump penalty (와 인코더의
learning rate) 를 먼저 고른 뒤 같은 절차로 학습한다.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from jumpmodels.jump import JumpModel
from jumpmodels.preprocess import DataClipperStd, StandardScalerPD
from scipy.spatial.distance import cdist

from .sparse_pin import PinnedSparseJumpModel

logger = logging.getLogger(__name__)

PERIODS_PER_YEAR = 252
MODELS = ("jm", "sjm")


@dataclass
class RollingJMResult:
    """롤링 재추정 결과.

    regimes        날짜별 온라인 추론 결과: regime, prob_0.., refit_date
    params         재추정 × 상태별 파라미터: ann_ret, ann_vol, stay_prob, freq, center_<피처>
    feat_weights   (sjm) 재추정 × 피처 가중치 (jumpmodels 의 feat_weights = sqrt(w))
    insample_last  마지막 학습창의 in-sample 적합 결과: label, prob_.., signal_ret
    """
    regimes: pd.DataFrame
    params: pd.DataFrame
    feat_weights: Optional[pd.DataFrame]
    insample_last: pd.DataFrame
    n_states: int = 2
    refit_dates: List[pd.Timestamp] = field(default_factory=list)
    last_model: Any = None
    tuning: Optional[pd.DataFrame] = None           # (--dynamic) 재추정 × 후보별 검증 성과
    tuning_mamba_log: Optional[pd.DataFrame] = None  # (--dynamic, mamba) 검증용 Mamba 학습 기록
    tuning_valid_regimes: Optional[pd.DataFrame] = None  # (--dynamic) 고른 후보의 검증 구간 국면 · 상태 확률

    @property
    def bear_state(self) -> int:
        return self.n_states - 1


def state_label(state: int, n_states: int) -> str:
    if state == 0:
        return "bull"
    if state == n_states - 1:
        return "bear"
    return f"state{state}"


def refit_schedule(index: pd.DatetimeIndex, months: Sequence[int] = (1, 7), min_train: int = 500,
                   start=None, end=None) -> List[pd.Timestamp]:
    """각 ``months`` 의 첫 거래일 중, 이전 행이 ``min_train`` 개 이상인 날짜."""
    idx = pd.DatetimeIndex(index)
    first_days = pd.Series(idx, index=idx).groupby(idx.to_period("M")).min()
    out = []
    for period, day in first_days.items():
        if period.month not in months:
            continue
        pos = idx.get_loc(day)
        if pos < min_train:  # 데이터 첫 달(월 중간 시작일 수 있음)도 여기서 걸러진다
            continue
        if start is not None and day < pd.Timestamp(start):
            continue
        if end is not None and day > pd.Timestamp(end):
            continue
        out.append(day)
    return out


def resolve_max_feats(max_feats: Optional[float], n_features: int, n_pinned: int = 0) -> float:
    """sjm 의 유효 피처 수 (kappa^2). jump-models-application 의 ``resolve_max_feats`` 와 같은 규칙.

    주지 않으면 피처 수의 절반 (최소 2, 고정 피처 수 이상). 고정 피처 수보다 작으면 그 수로 늘리고 (고정 피처는 어차피
    모두 남는다), 피처 수보다 크면 피처 수로 줄인다 (모든 피처가 같은 가중 = 원래 JM).
    """
    if max_feats is None:
        return max(2.0, n_features / 2.0, float(n_pinned))
    max_feats = float(max_feats)
    if max_feats < 1.0:
        raise ValueError(f"max_feats 는 1 이상이어야 합니다 (got {max_feats})")
    if max_feats < n_pinned:
        warnings.warn(f"max_feats({max_feats:g})가 고정 피처 수({n_pinned})보다 작아 {n_pinned}로 늘립니다")
        max_feats = float(n_pinned)
    if max_feats > n_features:
        warnings.warn(f"max_feats({max_feats:g})가 피처 수({n_features})보다 커서 {n_features}로 줄입니다")
        return float(n_features)
    return max_feats


def init_model(model: str = "jm", *, n_states: int = 2, jump_penalty: float = 50.0, cont: bool = True,
               n_features: Optional[int] = None, max_feats: Optional[float] = None,
               pinned: Optional[Iterable[str]] = None, grid_size: float = 0.05, n_init: int = 10,
               random_state: int = 0):
    """jm (cont=True 이면 CJM) 또는 sjm (Pinned SJM) 인스턴스."""
    if model == "jm":
        if pinned:
            raise ValueError("--pin-features 는 --model sjm 에서만 쓸 수 있습니다")
        return JumpModel(n_components=n_states, jump_penalty=jump_penalty, cont=cont, grid_size=grid_size,
                         n_init=n_init, random_state=random_state)
    if model == "sjm":
        if n_features is None:
            raise ValueError("sjm 의 max_feats 계산에 n_features 가 필요합니다")
        max_feats = resolve_max_feats(max_feats, n_features, len(list(pinned)) if pinned else 0)
        return PinnedSparseJumpModel(n_components=n_states, max_feats=max_feats, jump_penalty=jump_penalty,
                                     cont=cont, grid_size=grid_size, n_init_jm=n_init, random_state=random_state,
                                     pinned=list(pinned) if pinned else None)
    raise ValueError(f"model must be one of {MODELS}, got {model!r}")


class WindowPreprocessor:
    """학습창에만 fit 하는 3σ 클리핑 + 표준화."""

    def __init__(self, clip_mul: float = 3.0):
        self.clip_mul = clip_mul

    def fit(self, X: pd.DataFrame) -> "WindowPreprocessor":
        self.clipper = DataClipperStd(mul=self.clip_mul).fit(X)
        self.scaler = StandardScalerPD().fit(self.clipper.transform(X))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.scaler.transform(self.clipper.transform(X))


def switching_regimes(proba, threshold: Optional[float] = None) -> np.ndarray:
    """상태 확률 → 국면. threshold 가 없으면 argmax, 있으면 지금 국면이 아닌 상태의 확률이 threshold 를 넘을 때만 전환한다.

    dual-regime 논문의 switching threshold (0.7): bull → bear, bear → bull 전환은 다른 상태의 예측 확률이 0.7 을
    넘을 때만 일어나 잦은 전환을 줄인다. 첫 행은 argmax 로 시작하고, t 행의 국면은 t 행까지의 확률만 쓴다 (인과적).
    """
    P = np.asarray(proba, dtype=float)
    if P.ndim != 2:
        raise ValueError("proba 는 (날짜, 상태) 2차원이어야 합니다")
    best = P.argmax(axis=1)
    if threshold is None or len(P) == 0:
        return best
    out = np.empty(len(P), dtype=int)
    cur = int(best[0])
    for t in range(len(P)):
        k = int(best[t])
        if k != cur and P[t, k] > threshold:
            cur = k
        out[t] = cur
    return out


def _inner_jm(model) -> JumpModel:
    return getattr(model, "jm_ins", model)


def _stay_probs(labels: np.ndarray, n_states: int) -> np.ndarray:
    labels = np.asarray(labels)
    out = np.full(n_states, np.nan)
    for k in range(n_states):
        cur = labels[:-1] == k
        if cur.any():
            out[k] = float(np.mean(labels[1:][cur] == k))
    return out


def fit_window(X_train: pd.DataFrame, y_train: pd.Series, *, model: str = "jm", clip_mul: float = 3.0,
               **model_kwargs) -> Tuple[Any, WindowPreprocessor]:
    """학습창 하나에 전처리 + 모델을 적합한다."""
    prep = WindowPreprocessor(clip_mul).fit(X_train)
    m = init_model(model, n_features=X_train.shape[1], **model_kwargs)
    m.fit(prep.transform(X_train), ret_ser=y_train, sort_by="cumret")
    return m, prep


def infer_online(model, prep: WindowPreprocessor, X_train: pd.DataFrame, X_seg: pd.DataFrame) -> pd.DataFrame:
    """[학습창 + 구간] 에 온라인 추론을 돌리고 구간 행만 돌려준다."""
    X_all = pd.concat([X_train, X_seg])
    proba = model.predict_proba_online(prep.transform(X_all))
    proba = pd.DataFrame(np.asarray(proba), index=X_all.index)
    return proba.iloc[len(X_train):]


def state_losses(model, prep: WindowPreprocessor, X: pd.DataFrame) -> np.ndarray:
    """각 행의 상태별 Jump Model 손실 ``0.5 * ||x ⊙ w - μ_k||^2`` (jump-models-application ``state_losses``).

    학습창 기준 클리핑·표준화를 적용한 공간이며, sjm 이면 피처에 feat_weights 를 곱한 공간 (중심점도 가중 공간).
    t 행의 손실은 t 행 피처와 재추정 모델만 쓰므로 인과적이다.
    """
    jm = _inner_jm(model)
    Z = jm.check_X_predict_func(prep.transform(X))  # sjm 이면 feat_weights 를 곱한다
    return 0.5 * cdist(Z, np.asarray(jm.centers_, dtype=float), "sqeuclidean")


def centroid_distances(model, prep: WindowPreprocessor, X_train: pd.DataFrame, X: pd.DataFrame,
                       n_states: int) -> pd.DataFrame:
    """X 각 행과 상태별 중심점의 유클리드 거리 ``dist_<상태>`` 와 그 학습창 백분위 ``dist_<상태>_pct``.

    jump-models-application ``--centroid-distance`` 와 같은 값이다.
      dist_bull, dist_bear   sqrt(2 · 손실) (``state_losses``): 모델이 군집하는 표준화(sjm 이면 가중) 공간의 거리
      dist_bull_pct, ..      같은 재추정의 학습창 행들의 같은 중심점 거리 중 이 거리 이하인 비율 (0~100).
                             재추정마다 중심점 · 표준화가 달라 원래 거리는 비교하기 어렵지만 백분위는 비교할 수 있다
                             (예: dist_bear_pct = 5 → 학습창에서 이만큼 bear 중심에 가까웠던 날이 5%).
    상태 이름은 ``state_label`` (0 = bull, 마지막 = bear, 사이 = state<k>).
    """
    losses = state_losses(model, prep, X)
    train = np.sort(state_losses(model, prep, X_train), axis=0)
    out = pd.DataFrame(index=X.index)
    names = [state_label(k, n_states) for k in range(n_states)]
    for k, name in enumerate(names):
        out[f"dist_{name}"] = np.sqrt(2.0 * np.clip(losses[:, k], 0.0, None))
    for k, name in enumerate(names):
        out[f"dist_{name}_pct"] = 100.0 * np.searchsorted(train[:, k], losses[:, k], side="right") / len(train)
    return out


def window_params(model, prep: WindowPreprocessor, X_train: pd.DataFrame, n_states: int) -> pd.DataFrame:
    """상태별 파라미터: 연율 수익률·변동성, stay_prob, 비중, 표준화 공간의 중심점."""
    jm = _inner_jm(model)
    labels = np.asarray(jm.labels_)
    ret_ = np.asarray(getattr(model, "ret_", np.full(n_states, np.nan)), dtype=float)
    vol_ = np.asarray(getattr(model, "vol_", np.full(n_states, np.nan)), dtype=float)
    centers = np.asarray(model.centers_, dtype=float)
    fw = getattr(model, "feat_weights", None)
    if fw is not None:  # sjm 의 centers_ 는 가중치가 곱해져 있다
        fw = np.asarray(fw, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            centers = np.where(fw > 0, centers / fw, np.nan)
    stay = _stay_probs(labels, n_states)
    rows = []
    for k in range(n_states):
        row = {
            "state": k,
            "label": state_label(k, n_states),
            "ann_ret": ret_[k] * PERIODS_PER_YEAR,
            "ann_vol": vol_[k] * np.sqrt(PERIODS_PER_YEAR),
            "stay_prob": stay[k],
            "freq": float(np.mean(labels == k)),
        }
        row.update({f"center_{c}": centers[k, j] for j, c in enumerate(X_train.columns)})
        rows.append(row)
    return pd.DataFrame(rows)


def run_rolling_jm(features: pd.DataFrame, signal_ret: pd.Series, *, model: str = "jm", cont: bool = True,
                   n_states: int = 2, jump_penalty: float = 50.0, max_feats: Optional[float] = None,
                   pinned: Optional[Iterable[str]] = None, train_window: int = 3000, min_train: int = 500,
                   refit_months: Sequence[int] = (1, 7), start=None, end=None, clip_mul: float = 3.0,
                   grid_size: float = 0.05, n_init: int = 10, random_state: int = 0,
                   encoder: Optional[Callable[..., pd.DataFrame]] = None,
                   center_distance: bool = False, tuner: Optional[Callable[..., dict]] = None,
                   reference_labels: bool = False) -> RollingJMResult:
    """6개월 재추정 + 온라인 추론으로 날짜별 국면을 만든다 (모듈 docstring 참고).

    Args:
        features: build_features 결과
        signal_ret: 모델이 학습할 수익률 (상태 정렬 sort_by='cumret' 에 사용)
        start: 이 날짜 이후의 재추정만 수행 (학습에는 그 이전 데이터도 사용)
        end: 이 날짜까지의 피처만 사용
        encoder: ``encoder(X, y, lo, pos, seg_end)`` → X.iloc[lo:seg_end] 행의 새 피처.
            pos 이전 행으로만 학습해야 한다 (인과성)
        center_distance: True 면 regimes 에 상태별 중심점과의 거리 ``dist_bull`` · ``dist_bear`` 와 그 학습창
            백분위 ``dist_bull_pct`` · ``dist_bear_pct`` 를 붙인다 (``centroid_distances``)
        tuner: ``tuner(X, y, pos, fit)`` → 재추정 pos 에 쓸 {"jump_penalty": .., ..} (``dynamic.DynamicTuner``).
            pos 이전 행으로만 골라야 한다. ``fit(X_fit, y_fit, X_new, jump_penalty)`` 는 X_fit 으로 적합한 모델
            (같은 model · 전처리 설정) 의 X_new 온라인 상태 확률이다. 인코더 설정(learning rate)은 tuner 가 직접 바꾸고,
            돌려준 값은 refit_params 에 열로 남는다. ``tuner.feasible(index, pos)`` 가 False 인 재추정 시점은 건너뛴다.
        reference_labels: True 면 regimes 에 사후(ex-post) 기준 국면 ``ref_regime`` 을 붙인다: 재추정마다
            [학습창 + 구간] 전체(인코더가 있으면 그 hidden 벡터)에 같은 설정 · jump penalty 의 모델을 in-sample 로
            적합한 구간 행의 label. 구간 이후 데이터까지 보는 비인과적 값이라 온라인 국면의 정확도 평가에만 쓴다
            (dual-regime 논문 Exhibit 11 의 "SJM-implied labels" 에 해당).
    """
    if train_window < min_train:
        raise ValueError("train_window 는 min_train 이상이어야 합니다")
    X = features if end is None else features.loc[:pd.Timestamp(end)]
    y = signal_ret.reindex(X.index)
    if y.isna().any():
        raise ValueError("signal_ret 에 피처 날짜의 결측값이 있습니다")

    dates = refit_schedule(X.index, refit_months, min_train, start=start)
    if tuner is not None:
        n_all = len(dates)
        dates = [d for d in dates if tuner.feasible(X.index, X.index.get_loc(d))]
        if dates and len(dates) < n_all:
            logger.info("tuner: 검증할 데이터가 모자란 재추정 %d개를 건너뜀 (첫 재추정 %s)", n_all - len(dates),
                        dates[0].date())
        if not dates:
            raise ValueError(f"재추정할 수 있는 날짜가 없습니다: {tuner.requirement} (피처 {len(X)}행)")
    if not dates:
        raise ValueError(f"재추정할 수 있는 날짜가 없습니다: 첫 {'/'.join(map(str, refit_months))}월 첫 영업일 이전에 "
                         f"최소 {min_train}행이 필요합니다 (피처 {len(X)}행)")

    model_kwargs = dict(model=model, n_states=n_states, jump_penalty=jump_penalty, cont=cont,
                        max_feats=max_feats, pinned=pinned, grid_size=grid_size, n_init=n_init,
                        random_state=random_state)

    def fit_segment(X_fit: pd.DataFrame, y_fit: pd.Series, X_new: pd.DataFrame, jp: float) -> pd.DataFrame:
        fm, fp = fit_window(X_fit, y_fit, clip_mul=clip_mul, **{**model_kwargs, "jump_penalty": jp})
        return infer_online(fm, fp, X_fit, X_new)

    regime_parts, param_parts, weight_rows = [], [], []
    m = prep = X_tr = y_tr = None
    for i, d in enumerate(dates):
        pos = X.index.get_loc(d)
        lo = max(0, pos - train_window)
        chosen = dict(tuner(X, y, pos, fit_segment)) if tuner is not None else {}  # 인코더 학습 전에 고른다
        X_tr, y_tr = X.iloc[lo:pos], y.iloc[lo:pos]
        seg_end = X.index.get_loc(dates[i + 1]) if i + 1 < len(dates) else len(X)
        X_seg = X.iloc[pos:seg_end]
        if encoder is not None:
            H = encoder(X, y, lo, pos, seg_end)
            X_tr, X_seg = H.iloc[:pos - lo], H.iloc[pos - lo:]

        m, prep = fit_window(X_tr, y_tr, clip_mul=clip_mul,
                             **{**model_kwargs, "jump_penalty": chosen.get("jump_penalty", jump_penalty)})
        proba = infer_online(m, prep, X_tr, X_seg)
        seg = pd.DataFrame({"regime": proba.to_numpy().argmax(axis=1)}, index=proba.index)
        for k in range(n_states):
            seg[f"prob_{k}"] = proba[k].to_numpy()
        seg["refit_date"] = d
        if center_distance:
            seg = seg.join(centroid_distances(m, prep, X_tr, X_seg, n_states))
        if reference_labels:
            ref, _ = fit_window(pd.concat([X_tr, X_seg]), y.iloc[lo:seg_end], clip_mul=clip_mul,
                                **{**model_kwargs, "jump_penalty": chosen.get("jump_penalty", jump_penalty)})
            seg["ref_regime"] = np.asarray(_inner_jm(ref).labels_)[len(X_tr):].astype(int)
        regime_parts.append(seg)

        params = window_params(m, prep, X_tr, n_states)
        params.insert(0, "refit_date", d)
        params.insert(1, "train_start", X_tr.index[0])
        params.insert(2, "train_end", X_tr.index[-1])
        params.insert(3, "n_train", len(X_tr))
        for j, (key, value) in enumerate(chosen.items()):
            params.insert(4 + j, key, value)
        param_parts.append(params)

        if model == "sjm":
            weight_rows.append(pd.Series(np.asarray(m.feat_weights, dtype=float), index=X_tr.columns, name=d))
        logger.info("refit %s: train %s~%s (%d), infer %d days", d.date(), X_tr.index[0].date(),
                    X_tr.index[-1].date(), len(X_tr), len(X_seg))

    regimes = pd.concat(regime_parts)
    regimes.index.name = "date"
    feat_weights = None
    if weight_rows:
        feat_weights = pd.DataFrame(weight_rows)
        feat_weights.index.name = "refit_date"

    jm = _inner_jm(m)
    proba_in = np.asarray(jm.proba_)
    insample = pd.DataFrame({"label": np.asarray(jm.labels_)}, index=X_tr.index)
    for k in range(n_states):
        insample[f"prob_{k}"] = proba_in[:, k]
    insample["signal_ret"] = y_tr

    return RollingJMResult(regimes=regimes, params=pd.concat(param_parts, ignore_index=True),
                           feat_weights=feat_weights, insample_last=insample, n_states=n_states,
                           refit_dates=list(dates), last_model=m)
