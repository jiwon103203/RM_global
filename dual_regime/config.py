"""dual-regime 파이프라인 설정.

``PipelineConfig`` (단일 자산 RegimeMamba 설정: Mamba 인코더 · Jump Model · 롤링 재추정 · --dynamic) 를 그대로 물려받고
기본값을 논문(Luo & Mulvey, 2026)에 맞춘 뒤, 다중 자산 · BMDA/BMGA · 포트폴리오 설정을 더한다.

논문과 같은 기본값
    피처         minimalist 12개 (ret · DD-log · sortino × half-life 1·5·10·21)
    롤링 학습    본 학습창 10년(2520행) = 검증용 학습창 8년(2016행) + 검증 구간 2년, 테스트 3개월 (1·4·7·10월 재추정),
                 첫 테스트 2000-01
    jump penalty 10, 20, ..., 100 중 검증 구간 0/1 RiskFree-Asset 전략의 (거래비용 반영) Sharpe 최대값 (자산마다)
    국면 전환    다른 국면의 예측 확률이 0.7 을 넘을 때만 전환
    자산 선택    BMDA/BMGA: 최근 63일 같은 결합 국면의 지수가중 bull 확률 > 0.7
    거래비용     편도 10bp, 매일 리밸런싱
모델은 논문의 SJM + XGBoost 대신 RegimeMamba (Mamba 인코더 → Jump Model, ``encoder="mamba"``) 이다.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from regime_jm.config import PipelineConfig

from .universe import ASSETS, GLOBAL_ASSET, RISK_FREE

TRADING_DAYS = 252
DEFAULT_JP_GRID = tuple(float(v) for v in range(10, 101, 10))
GROWTH_BASKET = ("LargeCap", "MidCap", "SmallCap", "EAFE", "REIT")
DEFENSIVE_BASKET = ("Treasury", "Gold", "Corporate", RISK_FREE)
# CalPERS 75/25 (Exhibit 19): 주식 75% 를 MSCI ACWI IMI 시가총액 비중으로, Treasury 25%
BENCHMARK_7525 = (("LargeCap", 0.4125), ("MidCap", 0.075), ("SmallCap", 0.0375), ("EAFE", 0.225), ("Treasury", 0.25))


@dataclass
class DualRegimeConfig(PipelineConfig):
    # --- PipelineConfig 기본값을 논문에 맞춤 ---
    out_dir: str = "out_dual"
    feature_set: str = "minimalist"
    warmup: int = 63
    encoder: str = "mamba"
    train_window: int = 10 * TRADING_DAYS
    min_train: int = 500
    refit_months: Tuple[int, ...] = (1, 4, 7, 10)
    oos_start: Optional[str] = "2000-01-01"
    dynamic: bool = True
    dynamic_jump_penalty: Tuple[float, ...] = DEFAULT_JP_GRID
    dynamic_valid_months: int = 24
    dynamic_train_window: Optional[int] = 8 * TRADING_DAYS
    switch_threshold: Optional[float] = 0.7
    seed_mode: str = "ensemble"
    cost_bps: float = 10.0
    delay: int = 1

    # --- 유니버스 ---
    assets: Tuple[str, ...] = ASSETS               # 위험자산 (글로벌 자산 포함)
    global_asset: str = GLOBAL_ASSET               # 글로벌 국면 대리 자산 (S&P 500)
    asset_columns: Dict[str, str] = field(default_factory=dict)  # 자산 → 입력 열 이름
    asset_values: str = "level"                    # level | return
    feature_return: str = "excess"                 # 피처 · 모델 학습 수익률: excess (rf 차감) | total
    macro_assets: Tuple[str, ...] = ()             # --macro · --extra-features 를 더할 자산 (기본: 모든 자산)

    # --- 국면 → 자산 선택 ---
    reference_labels: bool = True                  # 사후 기준 국면 (Exhibit 11 정확도) 계산
    selection_threshold: float = 0.7               # 평활 bull 확률 기준 (BMDA/BMGA 편입)
    smoothing_window: int = 63                     # τ_ewm: 결합 국면 평활 창 (거래일, 0 이면 평활 안 함)

    # --- 포트폴리오 ---
    growth_basket: Tuple[str, ...] = GROWTH_BASKET
    defensive_basket: Tuple[str, ...] = DEFENSIVE_BASKET
    benchmark_weights: Tuple[Tuple[str, float], ...] = BENCHMARK_7525
    tc_grid: Tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 50.0)   # 거래비용 민감도 (bp, Exhibit 23)
    split_date: Optional[str] = "2013-01-01"       # 자산 선택 빈도를 나눠 볼 날짜 (Exhibit 15)

    # --- 실행 ---
    asset_workers: int = 1                         # 동시에 돌릴 (자산 × 시드) 작업 수 (작업마다 별도 프로세스)
    asset_devices: Tuple[str, ...] = ()            # (mamba) 작업에 돌아가며 배정할 GPU
    regimes_from: Optional[str] = None             # 이전 실행 폴더의 자산별 국면을 읽어 Step 1-2 를 건너뜀

    @property
    def risky_assets(self) -> Tuple[str, ...]:
        """자산별 국면을 추정할 위험자산 (글로벌 자산 제외, 논문 N = 9)."""
        return tuple(a for a in self.assets if a != self.global_asset)

    @property
    def tradables(self) -> Tuple[str, ...]:
        return tuple(self.assets) + (RISK_FREE,)

    @property
    def best_seeds(self) -> bool:
        """--seed-mode best: 재추정마다 검증 상위 best_k 개 시드만 평균 (아니면 ensemble: 모든 시드 평균)."""
        return str(self.seed_mode or "").strip().lower() == "best"

    def asset_config(self, asset: str, seed: Optional[int] = None, device: Optional[str] = None) -> PipelineConfig:
        """자산 하나 · 시드 하나의 단일 자산 RegimeMamba 설정 (``rolling`` · ``dynamic`` · ``mamba_encoder`` 가 읽는다)."""
        values = {f.name: getattr(self, f.name) for f in dataclasses.fields(PipelineConfig)}
        # seed_mode best 면 시드가 후보라 jump penalty · lr 후보가 하나여도 검증 점수를 남긴다 (아래 elif)
        values.update(seed=self.seed_list[0] if seed is None else int(seed), seeds=(), n_seeds=1,
                      seed_mode="best" if self.best_seeds else "ensemble", best_k=1, ensemble_bear_vote=None,
                      seed_workers=1, seed_devices=(),
                      relative_benchmark=None, signal_ret="absolute", backtest_ret="absolute", min_cash=0.0,
                      max_cash=1.0, hmm=False, inference=False, plots=False, separate=False, separate_weights=(),
                      separate_features={}, separate_jump_penalty={}, separate_loss_weights={},
                      dynamic_blend_target=False, out_dir=f"{self.out_dir}/assets/{asset}")
        if device:
            values["device"] = device
        grid = tuple(float(v) for v in self.dynamic_jump_penalty)
        if not self.dynamic:  # jump penalty 고정 (--jump-penalty)
            values.update(dynamic_jump_penalty=(), dynamic_lr=())
        elif len(set(grid)) < 2 and len(set(self.dynamic_lr)) < 2 and not self.best_seeds:
            # 후보가 하나뿐이면 검증 없이 그 jump penalty 로 고정
            values.update(dynamic=False, dynamic_jump_penalty=(), dynamic_lr=(),
                          jump_penalty=grid[0] if grid else self.jump_penalty)
        return PipelineConfig(**values).validate()

    def validate(self) -> "DualRegimeConfig":
        mode = str(self.seed_mode or "").strip().lower()
        if mode not in ("ensemble", "best"):
            raise ValueError(f"seed_mode 는 ensemble 또는 best 여야 합니다 (got {self.seed_mode!r})")
        if self.best_k < 1:
            raise ValueError("--best-k 는 1 이상이어야 합니다")
        if self.best_k > 1 and not self.best_seeds:
            raise ValueError("--best-k 는 --seed-mode best 에서만 쓸 수 있습니다")
        if self.best_seeds and not self.regimes_from:  # --regimes-from 은 저장된 시드 수로 불러올 때 검사
            if len(self.seed_list) < 2:
                raise ValueError("--seed-mode best 에는 시드가 2개 이상 필요합니다 (--n-seeds / --seeds)")
            if self.best_k >= len(self.seed_list):
                raise ValueError(f"--best-k ({self.best_k}) 는 시드 수({len(self.seed_list)})보다 작아야 합니다 "
                                 "(시드를 모두 고르면 ensemble 과 같습니다)")
            if not (self.dynamic or self.encoder == "mamba"):
                raise ValueError("--seed-mode best 는 시드를 검증 성과로 고르므로 검증 (--no-dynamic 이 아님) 또는 "
                                 "--encoder mamba (Mamba 검증 손실) 가 필요합니다")
        if not self.regimes_from:
            self.asset_config(self.global_asset)  # 단일 자산 설정 (Mamba · Jump Model · 롤링 · --dynamic) 검사
        if not self.input:
            raise ValueError("입력 파일(input)이 필요합니다")
        if len(set(self.assets)) != len(self.assets) or RISK_FREE in self.assets:
            raise ValueError(f"assets 에 중복이나 {RISK_FREE} 가 있습니다: {list(self.assets)}")
        if self.global_asset not in self.assets:
            raise ValueError(f"global_asset {self.global_asset} 이 assets 에 없습니다")
        if self.n_states != 2:
            raise ValueError("dual-regime 은 bull/bear 2-상태 (n_states=2) 만 지원합니다")
        if self.asset_values not in ("level", "return"):
            raise ValueError("asset_values 는 level 또는 return 이어야 합니다")
        if self.feature_return not in ("excess", "total"):
            raise ValueError("feature_return 은 excess 또는 total 이어야 합니다")
        if not 0.0 <= self.selection_threshold < 1.0:
            raise ValueError("selection_threshold 는 0 이상 1 미만이어야 합니다")
        if self.smoothing_window < 0:
            raise ValueError("smoothing_window 는 0 이상이어야 합니다")
        if self.delay < 1:
            raise ValueError("delay 는 1 이상이어야 합니다 (t 일 국면은 t+1 일부터 적용)")
        tradables = set(self.tradables)
        for name, basket in (("growth_basket", self.growth_basket), ("defensive_basket", self.defensive_basket)):
            if not basket or not set(basket) <= tradables:
                raise ValueError(f"{name} 은 {sorted(tradables)} 중에서 골라야 합니다 (got {list(basket)})")
        names = [a for a, _ in self.benchmark_weights]
        weights = [w for _, w in self.benchmark_weights]
        if (not names or not set(names) <= tradables or len(set(names)) != len(names)
                or not all(math.isfinite(w) and w >= 0 for w in weights) or abs(sum(weights) - 1.0) > 1e-6):
            raise ValueError(f"benchmark_weights 는 유니버스 자산의 합 1 비중이어야 합니다 (got {self.benchmark_weights})")
        if any(not math.isfinite(c) or c < 0 for c in self.tc_grid):
            raise ValueError("tc_grid 는 0 이상이어야 합니다")
        if self.asset_workers < 1:
            raise ValueError("asset_workers 는 1 이상이어야 합니다")
        if self.n_seeds < 1 or len(set(self.seed_list)) != len(self.seed_list):
            raise ValueError("시드 목록이 비었거나 중복이 있습니다")
        unknown = set(self.macro_assets) - set(self.assets)
        if unknown:
            raise ValueError(f"--macro-assets 의 {sorted(unknown)} 이 assets 에 없습니다: {list(self.assets)}")
        if self.macro_assets and not (self.macro or self.extra_features):
            raise ValueError("--macro-assets 는 --macro 나 --extra-features 와 함께 써야 합니다")
        return self

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["benchmark_weights"] = dict(self.benchmark_weights)
        return d
