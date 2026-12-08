"""Dual-regime 자산배분 (Luo & Mulvey, 2026, "Regime-Aware Asset Allocation with Dual-Regime Signals and
Regime-Dependent Asset Selection") 을 RegimeMamba 로 구현한 패키지 (진입점: 저장소 루트의 ``run_dual_regime.py``).

논문의 SJM(식별) + XGBoost(다음 날 예측) 을 RegimeMamba (Mamba 인코더 → Jump Model 온라인 추론) 로 바꾸고, 나머지
(12개 minimalist 피처, 10개 위험자산 + RiskFree, 8년 학습 · 2년 검증 · 3개월 테스트 롤링, 0.7 전환 기준, 63일 결합 국면 평활,
BMDA/BMGA, Exhibit 7 전략, 10bp 거래비용, 75/25 기준 액티브 성과) 는 논문과 같다.

모듈 구성
    universe   자산 유니버스 (Exhibit 1 · 21) 와 입력 로드
    config     DualRegimeConfig (PipelineConfig + 논문 기본값 · 다중 자산 설정)
    forecast   Step 1-2: 자산별 RegimeMamba 롤링 국면 예측 (λ 는 검증 구간 Sharpe 로 선택)
    selection  Step 2: 전환 기준 · 결합 국면 평활 · BMDA/BMGA
    portfolio  Step 3: 다중 자산 백테스트 (매일 리밸런싱, 비중 표류, 거래비용) 와 전략
    metrics    절대 · 국면별 · 액티브 성과, 국면 평가
    pipeline   전체 실행 · 저장
    plotting   그림
"""

from .config import DualRegimeConfig

__all__ = ["DualRegimeConfig"]
