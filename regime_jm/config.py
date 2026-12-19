"""파이프라인 설정. ``run_pipeline.main()`` 이 CLI 인자를 이 dataclass 로 옮긴다."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

SEED_MODES = ("ensemble", "individual", "both", "best")
DYNAMIC_METRICS = ("sharpe", "sortino", "calmar", "cagr", "information_ratio")  # --dynamic 검증 지표 (클수록 좋음)


@dataclass
class PipelineConfig:
    # 입력
    input: str = ""
    out_dir: str = "out"
    date_col: Optional[str] = None
    close_col: Optional[str] = None
    rf_col: Optional[str] = None
    rf_unit: str = "annual_pct"            # annual_pct | annual | daily_pct | daily
    rf_const: Optional[float] = None       # 파일 대신 쓸 상수 무위험금리 (rf_unit 단위)
    rf_lag: int = 1                        # t일 초과수익률에서 뺄 금리: 1 = t-1일 금리, 0 = t일 금리 (jump-models-application)
    relative_benchmark: Optional[str] = None
    bench_date_col: Optional[str] = None
    bench_close_col: Optional[str] = None
    start: Optional[str] = None            # 데이터 사용 시작일
    end: Optional[str] = None              # 데이터 사용 종료일
    signal_ret: str = "auto"               # auto | absolute | relative (모델이 학습할 수익률)
    backtest_ret: str = "absolute"         # absolute | relative (백테스트 평가 기준)

    # 피처
    feature_set: str = "paper"             # paper | example | extra | none
    extra_features: List[str] = field(default_factory=list)   # 파일:열:변환
    remove_series: List[str] = field(default_factory=list)
    use_features: Tuple[str, ...] = ()     # 이 피처/계열만 남김 (기본: 전부). --separate 에선 --separate-features 가 우선
    macro: Tuple[str, ...] = ()            # 카탈로그 매크로 변수 NAME[=열][:변환] (regime_jm.macro, 예: DXY VIX PCR)
    macro_file: Optional[str] = None       # --macro 를 읽을 파일 (기본: 입력 파일)
    warmup: int = 252

    # 모델
    model: str = "jm"                      # jm | sjm
    cont: bool = True                      # True: 연속형 (CJM / 연속형 SJM)
    n_states: int = 2
    jump_penalty: float = 50.0
    max_feats: Optional[float] = None      # sjm 유효 피처 수 (기본: 피처 수의 절반, 최소 2 · 고정 피처 수)
    pin_features: List[str] = field(default_factory=list)     # sjm 에서 꼭 남길 피처/계열
    grid_size: float = 0.05
    n_init: int = 10
    clip_mul: float = 3.0
    center_distance: bool = False          # regimes 에 중심점 거리 dist_bull · dist_bear 와 학습창 백분위 *_pct 출력
    seed: int = 0
    # 여러 시드: seeds 를 주면 그 목록, 아니면 seed, seed+1, ... (n_seeds 개)
    seeds: Tuple[int, ...] = ()
    n_seeds: int = 1
    seed_mode: str = "both"                # ensemble | individual | both | best (콤마로 여러 개, 예: "ensemble,best")
    best_k: int = 1                        # best: 재추정마다 고를 검증 상위 시드 수 (2 이상이면 그 시드들의 확률 평균)
    ensemble_bear_vote: Optional[float] = None   # 앙상블: bear 표 비율이 이 값 이상이면 bear (기본: 확률 평균 argmax)
    seed_workers: int = 1                  # 동시에 실행할 시드 수 (시드마다 별도 프로세스)
    seed_devices: Tuple[str, ...] = ()     # (mamba) 시드를 돌아가며 배정할 GPU 목록, 예: ("cuda:0", "cuda:1")

    # 인코더: none 이면 피처 → JM, mamba 면 피처 → Mamba hidden 벡터 → JM (GPU 필요)
    encoder: str = "none"                  # none | mamba
    device: str = "auto"                   # auto | cuda | cuda:N (mamba-ssm 은 CUDA 전용)
    mamba_seq_len: int = 60
    mamba_warmup_context: bool = False     # 시퀀스 앞부분을 0 대신 warmup 으로 버린 피처 행으로 채움
    mamba_d_model: int = 8                 # hidden 벡터 차원 = Jump Model 입력 차원
    mamba_d_state: int = 32
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_layers: int = 4
    mamba_dropout: float = 0.1
    mamba_epochs: int = 100
    mamba_patience: int = 10
    mamba_batch_size: int = 1024
    mamba_lr: float = 5e-4
    mamba_valid_frac: float = 0.2
    mamba_horizons: Tuple[int, ...] = (1,)  # 동시에 예측할 미래 기간 (거래일), 예: (1, 5, 20)
    mamba_targets: Tuple[str, ...] = ("return",)  # 예측할 값: return | vol | mdd (여러 개면 타깃 × horizon 출력)
    mamba_loss_weights: Tuple[float, ...] = ()  # 출력별 MSE 가중치 (horizon 수 또는 타깃 × horizon 수). 기본: 단순 평균
    separate: bool = False                 # mamba_targets 를 타깃마다 따로 학습하고 국면 확률을 비중대로 섞음
    separate_weights: Tuple[Tuple[float, ...], ...] = ()  # 섞을 타깃별 비중 목록 (여러 개면 비중마다 결과). 기본: 균등
    separate_features: Dict[str, Tuple[str, ...]] = field(default_factory=dict)  # 타깃 → 입력 피처/계열 (없으면 전부)
    separate_jump_penalty: Dict[str, float] = field(default_factory=dict)  # 타깃 → jump penalty (없으면 jump_penalty)
    separate_loss_weights: Dict[str, Tuple[float, ...]] = field(default_factory=dict)  # 타깃 → horizon 별 손실 가중치

    # 동적 학습 (--dynamic): 재추정마다 테스트 구간 직전 dynamic_valid_months 개월 검증 구간의 0/1 전략 성과로
    # jump penalty · Mamba learning rate 를 골라 학습 (regime_jm/dynamic.py)
    dynamic: bool = False
    dynamic_jump_penalty: Tuple[float, ...] = ()  # jump penalty 후보 (없으면 jump_penalty 고정)
    dynamic_lr: Tuple[float, ...] = ()            # (mamba) learning rate 후보 (없으면 mamba_lr 고정)
    dynamic_valid_months: int = 6                 # 검증 구간 길이 (개월)
    dynamic_metric: str = "sharpe"                # 검증 구간에서 최대화할 지표 (DYNAMIC_METRICS)
    dynamic_train_window: Optional[int] = None    # 검증용 학습창 (행, 검증 구간 직전). 기본: train_window
    # 국면 전환 기준: 지금 국면이 아닌 상태의 확률이 이 값을 넘을 때만 전환 (기본 None = argmax).
    # --dynamic 의 검증 구간 0/1 전략에 적용된다 (dual-regime 논문의 0.7 switching threshold)
    switch_threshold: Optional[float] = None
    # (내부) --dynamic --separate 의 타깃 실행으로 섞는 비중을 고를 검증 구간 국면이 필요함: 후보가 1개여도 검증한다
    dynamic_blend_target: bool = False

    # 롤링 재추정
    train_window: int = 3000
    min_train: int = 500
    refit_months: Tuple[int, ...] = (1, 7)
    oos_start: Optional[str] = None        # 이 날짜 이후 재추정부터 백테스트

    # 백테스트
    delay: int = 1
    delays: Tuple[int, ...] = (1, 2, 3, 5, 10)
    min_cash: float = 0.0
    max_cash: float = 1.0
    cost_bps: float = 10.0
    cost_buy_bps: Optional[float] = None
    cost_sell_bps: Optional[float] = None

    # HMM 벤치마크
    hmm: bool = False
    hmm_states: int = 2
    hmm_refit: int = 21
    hmm_median: int = 5
    hmm_n_init: int = 3

    # 해석
    top_k: int = 5

    # 실행 모드
    inference: bool = False
    plots: bool = True

    @property
    def seed_list(self) -> Tuple[int, ...]:
        if self.seeds:
            return tuple(int(s) for s in self.seeds)
        return tuple(range(self.seed, self.seed + self.n_seeds))

    @property
    def seed_modes(self) -> Tuple[str, ...]:
        """seed_mode (콤마로 여러 개) → 실행할 individual / ensemble / best (both = individual + ensemble)."""
        modes = set()
        for part in str(self.seed_mode or "").replace(" ", "").lower().split(","):
            if part:
                modes.update(("individual", "ensemble") if part == "both" else (part,))
        return tuple(m for m in ("individual", "ensemble", "best") if m in modes)

    @property
    def seed_vote(self) -> bool:
        """시드 여러 개의 국면 확률을 평균하는 모드가 있는가 (ensemble, 또는 best 의 상위 best_k >= 2 개 시드):
        --ensemble-bear-vote 를 이 평균에 쓴다."""
        modes = self.seed_modes
        return "ensemble" in modes or ("best" in modes and self.best_k > 1)

    @property
    def separate_blends(self) -> Tuple[Tuple[float, ...], ...]:
        """--separate 에서 섞을 타깃별 비중 목록 (각각 합 1 로 정규화, 중복 제거). 기본: 균등 비중 하나.

        각 비중은 타깃 수만큼 주고 (mamba_targets 순서), 타깃이 2개면 한 값 w 를 (w, 1-w) 로 본다.
        """
        n = len(self.mamba_targets)
        if not self.separate_weights:
            return ((1.0 / n,) * n,)
        blends: List[Tuple[float, ...]] = []
        for raw in self.separate_weights:
            w = tuple(float(v) for v in raw)
            if len(w) == 1 and n == 2:
                w = (w[0], 1.0 - w[0])
            if len(w) != n:
                raise ValueError(f"--separate-weights 는 비중마다 타깃 수({n})만큼 줘야 합니다 "
                                 f"(타깃 2개면 첫 타깃 비중 하나도 가능, got {list(raw)})")
            if not all(math.isfinite(v) and v >= 0 for v in w) or sum(w) <= 0:
                raise ValueError(f"--separate-weights 는 0 이상이고 합이 0 보다 커야 합니다 (got {list(raw)})")
            w = tuple(v / sum(w) for v in w)
            if w not in blends:
                blends.append(w)
        return tuple(blends)

    @property
    def dynamic_jp_grid(self) -> Tuple[float, ...]:
        """--dynamic 의 jump penalty 후보 (없으면 jump_penalty 하나)."""
        return tuple(float(v) for v in self.dynamic_jump_penalty) or (float(self.jump_penalty),)

    @property
    def dynamic_lr_grid(self) -> Tuple[float, ...]:
        """--dynamic 의 Mamba learning rate 후보 (없으면 mamba_lr 하나)."""
        return tuple(float(v) for v in self.dynamic_lr) or (float(self.mamba_lr),)

    @property
    def dynamic_blend(self) -> bool:
        """--dynamic --separate 에서 섞는 비중 후보(separate_blends)가 2개 이상이면 비중도 검증 구간으로 고른다."""
        return self.dynamic and self.separate and len(self.separate_blends) > 1

    @property
    def cost_buy(self) -> float:
        return (self.cost_bps if self.cost_buy_bps is None else self.cost_buy_bps) / 1e4

    @property
    def cost_sell(self) -> float:
        return (self.cost_bps if self.cost_sell_bps is None else self.cost_sell_bps) / 1e4

    def validate(self) -> "PipelineConfig":
        if not self.input:
            raise ValueError("입력 파일(input)이 필요합니다")
        if self.rf_lag not in (0, 1):
            raise ValueError("--rf-lag 는 0 또는 1 이어야 합니다")
        if self.backtest_ret not in ("absolute", "relative"):
            raise ValueError("backtest_ret must be absolute or relative")
        if self.macro:
            from .macro import parse_macro_specs
            parse_macro_specs(self.macro)
        elif self.macro_file:
            raise ValueError("--macro-file 은 --macro 와 함께 써야 합니다")
        if self.backtest_ret == "relative" and not self.relative_benchmark:
            raise ValueError("--backtest-ret relative 에는 --relative-benchmark 가 필요합니다")
        if self.model not in ("jm", "sjm"):
            raise ValueError("model must be jm or sjm")
        if self.pin_features and self.model != "sjm":
            raise ValueError("--pin-features 는 --model sjm 에서만 쓸 수 있습니다")
        if not 0.0 <= self.min_cash <= self.max_cash <= 1.0:
            raise ValueError("0 <= min_cash <= max_cash <= 1 이어야 합니다")
        if self.n_states < 2:
            raise ValueError("n_states >= 2")
        if self.min_train < 2 or self.train_window < self.min_train:
            raise ValueError("train_window >= min_train >= 2 이어야 합니다")
        if self.encoder not in ("none", "mamba"):
            raise ValueError("encoder must be none or mamba")
        if self.mamba_warmup_context and self.encoder != "mamba":
            raise ValueError("--mamba-warmup-context 는 --encoder mamba 에서만 쓸 수 있습니다")
        if self.encoder == "mamba":
            from .mamba_encoder import DEVICE_RE
            if not DEVICE_RE.match(str(self.device).strip().lower()):
                raise ValueError(f"--device 는 auto, cuda, cuda:N 중 하나여야 합니다 (got {self.device!r})")
            if self.pin_features:
                raise ValueError("--encoder mamba 에서는 Jump Model 입력이 hidden 벡터라 --pin-features 를 쓸 수 없습니다")
            if min(self.mamba_seq_len, self.mamba_d_model, self.mamba_d_state, self.mamba_layers, self.mamba_epochs,
                   self.mamba_patience, self.mamba_batch_size) < 1:
                raise ValueError("--mamba-* 크기 옵션은 1 이상이어야 합니다")
            if not 0.0 < self.mamba_valid_frac < 1.0:
                raise ValueError("--mamba-valid-frac 은 0 과 1 사이여야 합니다")
            if not self.mamba_horizons or min(self.mamba_horizons) < 1:
                raise ValueError("--mamba-horizons 는 1 이상의 거래일 수여야 합니다")
            if len(set(self.mamba_horizons)) != len(self.mamba_horizons):
                raise ValueError("--mamba-horizons 에 중복된 값이 있습니다")
            from .mamba_encoder import TARGETS
            if not self.mamba_targets or any(t not in TARGETS for t in self.mamba_targets):
                raise ValueError(f"--mamba-targets 는 {', '.join(TARGETS)} 중에서 골라야 합니다 (got {self.mamba_targets})")
            if len(set(self.mamba_targets)) != len(self.mamba_targets):
                raise ValueError("--mamba-targets 에 중복된 값이 있습니다")
            if max(self.mamba_horizons) >= self.min_train // 2:
                raise ValueError("--mamba-horizons 의 최댓값은 --min-train 의 절반보다 작아야 합니다")
            from .mamba_encoder import loss_weights
            loss_weights(self)
        elif self.mamba_loss_weights:
            raise ValueError("--mamba-loss-weights 는 --encoder mamba 에서만 쓸 수 있습니다")
        if self.separate:
            if self.encoder != "mamba" or len(self.mamba_targets) < 2:
                raise ValueError("--separate 는 --encoder mamba 와 --mamba-targets 2개 이상(예: return,mdd)에서만 "
                                 "쓸 수 있습니다")
            self.separate_blends
            bad = [t for t in self.separate_features if t not in self.mamba_targets]
            if bad:
                raise ValueError(f"--separate-features 의 타깃 {bad} 이 --mamba-targets {list(self.mamba_targets)} "
                                 "에 없습니다")
            empty = [t for t, names in self.separate_features.items() if not names]
            if empty:
                raise ValueError(f"--separate-features 에서 타깃 {empty} 의 피처가 비어 있습니다")
            bad = [t for t in self.separate_jump_penalty if t not in self.mamba_targets]
            if bad:
                raise ValueError(f"--separate-jump-penalty 의 타깃 {bad} 이 --mamba-targets {list(self.mamba_targets)} "
                                 "에 없습니다")
            bad = {t: v for t, v in self.separate_jump_penalty.items() if not (math.isfinite(v) and v >= 0)}
            if bad:
                raise ValueError(f"--separate-jump-penalty 는 0 이상이어야 합니다 (got {bad})")
            bad = [t for t in self.separate_loss_weights if t not in self.mamba_targets]
            if bad:
                raise ValueError(f"--separate-loss-weights 의 타깃 {bad} 이 --mamba-targets {list(self.mamba_targets)} "
                                 "에 없습니다")
            n_h = len(self.mamba_horizons)
            for t, w in self.separate_loss_weights.items():
                if len(w) != n_h:
                    raise ValueError(f"--separate-loss-weights 는 타깃마다 horizon 수({n_h})만큼 줘야 합니다 "
                                     f"(got {t}={','.join(f'{v:g}' for v in w)})")
                if not all(math.isfinite(v) and v >= 0 for v in w) or sum(w) <= 0:
                    raise ValueError(f"--separate-loss-weights 는 0 이상이고 합이 0 보다 커야 합니다 "
                                     f"(got {t}={','.join(f'{v:g}' for v in w)})")
        elif self.separate_weights:
            raise ValueError("--separate-weights 는 --separate 에서만 쓸 수 있습니다")
        elif self.separate_features:
            raise ValueError("--separate-features 는 --separate 에서만 쓸 수 있습니다")
        elif self.separate_jump_penalty:
            raise ValueError("--separate-jump-penalty 는 --separate 에서만 쓸 수 있습니다")
        elif self.separate_loss_weights:
            raise ValueError("--separate-loss-weights 는 --separate 에서만 쓸 수 있습니다")
        if self.dynamic:
            jp, lr = tuple(self.dynamic_jump_penalty), tuple(self.dynamic_lr)
            if self.dynamic_metric not in DYNAMIC_METRICS:
                raise ValueError(f"--dynamic-metric 은 {', '.join(DYNAMIC_METRICS)} 중 하나여야 합니다 "
                                 f"(got {self.dynamic_metric!r})")
            if self.dynamic_metric == "information_ratio" and self.backtest_ret != "relative":
                raise ValueError("--dynamic-metric information_ratio 는 --backtest-ret relative 에서만 쓸 수 있습니다")
            if self.dynamic_valid_months < 1:
                raise ValueError("--dynamic-valid-months 는 1 이상이어야 합니다")
            if lr and self.encoder != "mamba":
                raise ValueError("--dynamic-lr 는 --encoder mamba 에서만 쓸 수 있습니다")
            if not all(math.isfinite(v) and v >= 0 for v in jp):
                raise ValueError(f"--dynamic-jump-penalty 후보는 0 이상이어야 합니다 (got {list(jp)})")
            if not all(math.isfinite(v) and v > 0 for v in lr):
                raise ValueError(f"--dynamic-lr 후보는 0 보다 커야 합니다 (got {list(lr)})")
            if len(set(jp)) != len(jp) or len(set(lr)) != len(lr):
                raise ValueError("--dynamic-jump-penalty / --dynamic-lr 에 중복된 후보가 있습니다")
            # --seed-mode best 면 시드가 후보라 (시드 실행 각자는) jump penalty · lr 후보가 1개여도 검증한다
            if (len(self.dynamic_jp_grid) < 2 and len(self.dynamic_lr_grid) < 2 and not self.dynamic_blend
                    and not self.dynamic_blend_target and "best" not in self.seed_modes):
                raise ValueError("--dynamic 에는 --dynamic-jump-penalty 나 --dynamic-lr (--encoder mamba) 후보, "
                                 "--separate 의 --separate-weights 비중이 2개 이상, 또는 --seed-mode best 와 여러 시드가 "
                                 "필요합니다 (예: --dynamic-jump-penalty 10,30,50,100 --dynamic-lr 1e-4,5e-4,1e-3)")
            if self.dynamic_blend_target and self.separate:
                raise ValueError("dynamic_blend_target 은 --separate 의 타깃 실행 설정입니다")
            if jp and self.separate_jump_penalty:
                raise ValueError("--separate-jump-penalty 와 --dynamic-jump-penalty 는 함께 쓸 수 없습니다 (타깃별 jump "
                                 "penalty 를 고정하려면 --separate-jump-penalty, 검증으로 고르려면 --dynamic-jump-penalty)")
        elif self.dynamic_jump_penalty or self.dynamic_lr or self.dynamic_blend_target:
            raise ValueError("--dynamic-jump-penalty / --dynamic-lr 는 --dynamic 에서만 쓸 수 있습니다")
        if self.n_seeds < 1:
            raise ValueError("--n-seeds 는 1 이상이어야 합니다")
        if len(set(self.seed_list)) != len(self.seed_list):
            raise ValueError("--seeds 에 중복된 시드가 있습니다")
        if self.seed_workers < 1:
            raise ValueError("--seed-workers 는 1 이상이어야 합니다")
        if self.seed_devices:
            from .mamba_encoder import DEVICE_RE
            specs = [str(d).strip().lower() for d in self.seed_devices]
            bad = [d for d in specs if not DEVICE_RE.match(d) or d == "cpu"]
            if bad:
                raise ValueError(f"--seed-devices 는 auto, cuda, cuda:N 목록이어야 합니다 (got {bad})")
            if self.encoder != "mamba":
                raise ValueError("--seed-devices 는 --encoder mamba 에서만 쓸 수 있습니다")
        parts = [m for m in str(self.seed_mode or "").replace(" ", "").lower().split(",") if m]
        if not parts or any(m not in SEED_MODES for m in parts):
            raise ValueError(f"--seed-mode 는 {', '.join(SEED_MODES)} 중에서 골라야 합니다 "
                             f"(콤마로 여러 개 가능, 예: ensemble,best; got {self.seed_mode!r})")
        if "best" in self.seed_modes and not (self.dynamic or self.encoder == "mamba"):
            raise ValueError("--seed-mode best 는 시드를 검증 성과로 고르므로 --dynamic (직전 검증 구간의 "
                             "--dynamic-metric) 또는 --encoder mamba (Mamba 검증 손실) 가 필요합니다")
        if self.best_k < 1:
            raise ValueError("--best-k 는 1 이상이어야 합니다")
        if self.best_k > 1:
            if "best" not in self.seed_modes:
                raise ValueError("--best-k 는 --seed-mode best 에서만 쓸 수 있습니다")
            if self.best_k >= len(self.seed_list):
                raise ValueError(f"--best-k ({self.best_k}) 는 시드 수({len(self.seed_list)})보다 작아야 합니다 "
                                 "(시드를 모두 고르면 ensemble 과 같습니다)")
        if self.ensemble_bear_vote is not None:
            if not 0.0 < self.ensemble_bear_vote <= 1.0:
                raise ValueError("--ensemble-bear-vote 는 0 초과 1 이하의 비율이어야 합니다 (예: 0.4 = 40%)")
            if not self.separate and (len(self.seed_list) < 2 or not self.seed_vote):
                raise ValueError("--ensemble-bear-vote 는 시드 2개 이상의 ensemble/both 실행, --seed-mode best "
                                 "--best-k 2 이상, 또는 --separate 에서만 쓸 수 있습니다")
        if self.dynamic_train_window is not None and self.dynamic_train_window < self.min_train:
            raise ValueError("dynamic_train_window 는 min_train 이상이어야 합니다")
        if self.switch_threshold is not None and not 0.0 <= self.switch_threshold < 1.0:
            raise ValueError("switch_threshold 는 0 이상 1 미만이어야 합니다 (예: 0.7)")
        if self.delay < 0 or any(d < 0 for d in self.delays):
            raise ValueError("delay 는 0 이상이어야 합니다")
        return self

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cost_buy"], d["cost_sell"] = self.cost_buy, self.cost_sell
        return d
