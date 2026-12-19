#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dual-regime 자산배분 (Luo & Mulvey, 2026) 진입점 — 국면 모델은 RegimeMamba.

유니버스 파일 (10개 위험자산 + RiskFree, 넓은 표)
  │  dual_regime/universe.py    입력 로드 · 거래일 정렬 · 일간 수익률
  │  dual_regime/forecast.py    Step 1-2) 자산별 RegimeMamba 국면 예측: minimalist 12개 피처 → Mamba → Jump Model,
  │                             분기마다 8년 학습 · 2년 검증(λ 선택) · 10년 재학습 · 3개월 테스트 (GPU)
  │  dual_regime/selection.py   Step 2) 0.7 전환 기준 · 63일 결합 국면 평활 · BMDA / BMGA
  │  dual_regime/portfolio.py   Step 3) Exhibit 7 전략 · 매일 리밸런싱 · 편도 10bp
  ▼  dual_regime/metrics.py     성과 (Exhibit 16 · 18 · 20 · 23) · 국면 평가 (9 · 10 · 11 · 12 · 13 · 22) → out_dual/

사용 예:
    python run_dual_regime.py universe.csv --device cuda:0
    python run_dual_regime.py universe.csv --asset-workers 4 --asset-devices cuda:0,cuda:1
    python run_dual_regime.py universe.csv --n-seeds 5 --asset-workers 10
    python run_dual_regime.py universe.csv --n-seeds 10 --seed-mode best --best-k 3  # 재추정마다 검증 상위 3개 시드만 평균
    python run_dual_regime.py universe.csv --macro DXY VIX CREDIT --macro-file macro.csv  # 글로벌 매크로 변수 추가
    python run_dual_regime.py universe.csv --encoder none                     # Mamba 없이 12개 피처 → Jump Model (CPU)
    python run_dual_regime.py universe.csv --regimes-from out_dual --out out_dual_tc --smoothing-window 21
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Dict, List, Optional, Sequence

import pandas as pd

from dual_regime.config import DualRegimeConfig
from dual_regime.pipeline import run_dual_regime
from regime_jm.config import DYNAMIC_METRICS
from regime_jm.data_io import RF_UNITS
from regime_jm.features import FEATURE_SETS
from regime_jm.macro import format_catalog

logger = logging.getLogger("dual_regime")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def _str_list(text: str) -> List[str]:
    return [t.strip() for t in str(text).split(",") if t.strip()]


def _int_list(text: str) -> List[int]:
    return [int(t) for t in _str_list(text)]


def _float_list(text: str) -> List[float]:
    return [float(t) for t in _str_list(text)]


def _optional_float(text: str) -> Optional[float]:
    return None if str(text).strip().lower() in ("none", "off", "argmax") else float(text)


def _pair(text: str):
    sep = "=" if "=" in text else ":"
    name, _, value = text.partition(sep)
    if not name or not value:
        raise argparse.ArgumentTypeError(f"이름=값 형식이어야 합니다 (got {text!r})")
    return name.strip(), value.strip()


def build_parser() -> argparse.ArgumentParser:
    d = DualRegimeConfig()
    p = argparse.ArgumentParser(description="Dual-regime 자산배분 (RegimeMamba 국면)",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", nargs="?", help="유니버스 파일 (date, 10개 위험자산 지수 수준, RiskFree; csv/xlsx)")
    p.add_argument("--input", dest="input_opt", help="유니버스 파일 (위치 인자 대신)")
    p.add_argument("--out", "--out-dir", "--outdir", dest="out_dir", default=d.out_dir, help="출력 폴더")

    g = p.add_argument_group("데이터")
    g.add_argument("--date-col", help="날짜 열 (기본: 자동 인식)")
    g.add_argument("--asset-col", type=_pair, nargs="+", action="extend", default=[], metavar="ASSET=COL",
                   help="자산 열 직접 지정 (기본: 자산 이름 · Bloomberg 티커 · ETF 티커로 자동 인식). 예: LargeCap=SPTR")
    g.add_argument("--rf-col", help="무위험금리 열 (기본: RiskFree · DTB3 · rf 등 자동 인식)")
    g.add_argument("--rf-unit", choices=RF_UNITS, default=d.rf_unit, help="무위험금리 단위 (DTB3 = annual_pct)")
    g.add_argument("--rf-const", type=float, help="파일 대신 쓸 상수 무위험금리 (rf-unit 단위)")
    g.add_argument("--asset-values", choices=("level", "return"), default=d.asset_values,
                   help="위험자산 열: level (총수익 지수 · 가격) | return (일간 단순수익률)")
    g.add_argument("--assets", type=_str_list, default=list(d.assets), help="위험자산 (콤마, 글로벌 자산 포함)")
    g.add_argument("--global-asset", default=d.global_asset, help="글로벌 국면 대리 자산")
    g.add_argument("--start", help="데이터 사용 시작일")
    g.add_argument("--end", help="데이터 사용 종료일")

    g = p.add_argument_group("피처")
    g.add_argument("--feature-set", choices=FEATURE_SETS, default=d.feature_set,
                   help="minimalist = 논문 12개 (ret · DD-log · sortino × half-life 1,5,10,21)")
    g.add_argument("--feature-return", choices=("excess", "total"), default=d.feature_return,
                   help="피처 · 학습 수익률: excess (rf 차감) | total")
    g.add_argument("--remove-series", nargs="+", action="extend", default=[], metavar="NAME",
                   help="제거할 피처 계열(예: var DD) 또는 피처 이름(예: ret_60). 여러 번 · 여러 개 가능")
    g.add_argument("--use-features", nargs="+", action="extend", default=[], metavar="NAME",
                   help="이 피처 / 계열만 입력으로 씀 (--remove-series 뒤, 기본: 전부)")
    g.add_argument("--warmup", type=int, default=d.warmup, help="피처 앞에서 버릴 행 수")
    g.add_argument("--extra-features", nargs="+", action="extend", default=[], metavar="FILE:COL:TRANSFORM",
                   help="(선택) 모든 자산 피처에 더할 사용자 변수 (예: macro.csv:VIX:logdiff). 기본: 없음 (12개만)")
    g.add_argument("--macro", nargs="+", action="extend", default=[], metavar="NAME[=COL][:TRANSFORM]",
                   help="(선택) 대표 글로벌 매크로 변수를 이름으로 추가 (예: DXY VIX PCR T10Y2Y CREDIT; 목록: --list-macro). "
                        "열은 카탈로그 이름 · 소스 코드로 자동 인식, 변환은 카탈로그 기본값 (NAME:변환 으로 변경)")
    g.add_argument("--macro-file", help="--macro 변수를 읽을 파일 (기본: 유니버스 파일). "
                                        "scripts/download_dual_regime_data.py --macro 로 만들 수 있음")
    g.add_argument("--macro-assets", type=_str_list, default=[], metavar="ASSETS",
                   help="--macro · --extra-features 를 더할 자산 (콤마, 예: LargeCap). 기본: 모든 자산")
    g.add_argument("--list-macro", action="store_true", help="--macro 카탈로그를 출력하고 끝냄")

    g = p.add_argument_group("국면 모델 (RegimeMamba)")
    g.add_argument("--encoder", choices=("mamba", "none"), default=d.encoder,
                   help="mamba: 피처 → Mamba hidden → Jump Model (GPU) / none: 피처 → Jump Model")
    g.add_argument("--model", choices=("jm", "sjm"), default=d.model)
    g.add_argument("--discrete", "--no-cont", dest="discrete", action="store_true",
                   help="이산형 Jump Model (기본: 연속형)")
    g.add_argument("--jump-penalty", type=float, default=None,
                   help=f"(--no-dynamic) 고정 jump penalty (기본 {d.jump_penalty:g}). 검증(기본)에서는 --jump-penalties 후보 중 고름")
    g.add_argument("--max-feats", type=float,
                   help="sjm 유효 피처 수 kappa^2 (기본: 피처 수의 절반, 최소 2). 고정 피처 수 ~ 피처 수 사이로 맞춤")
    g.add_argument("--pin-features", "--pin-feature", dest="pin_features", nargs="+", action="extend", default=[],
                   metavar="NAME", help="sjm 에서 재추정마다 꼭 남길 피처/계열 (--encoder none 에서만)")
    g.add_argument("--centroid-distance", "--center-distance", dest="center_distance", action="store_true",
                   help="assets/<자산>/regimes.csv 에 국면 중심점까지의 거리 dist_bull · dist_bear 와 학습창 백분위 "
                        "dist_bull_pct · dist_bear_pct 추가 (run_pipeline.py 와 같음)")
    g.add_argument("--n-init", type=int, default=d.n_init)
    g.add_argument("--clip-mul", type=float, default=d.clip_mul)
    g.add_argument("--seed", type=int, default=d.seed)
    g.add_argument("--n-seeds", type=int, default=d.n_seeds, help="시드 수 (상태 확률을 평균)")
    g.add_argument("--seeds", type=_int_list, help="시드 목록 (콤마, --n-seeds 대신)")
    g.add_argument("--seed-mode", choices=("ensemble", "best"), default=d.seed_mode,
                   help="ensemble: 모든 시드의 상태 확률 평균 / best: 재추정마다 검증 성과 상위 --best-k 개 시드만 평균")
    g.add_argument("--best-k", type=int, default=d.best_k, metavar="K",
                   help="(--seed-mode best) 재추정마다 고를 검증 상위 시드 수 (시드 수보다 작게)")
    g.add_argument("--device", default=d.device, help="auto | cuda | cuda:N")
    g.add_argument("--mamba-seq-len", type=int, default=d.mamba_seq_len)
    g.add_argument("--mamba-warmup-context", action="store_true")
    g.add_argument("--mamba-d-model", type=int, default=d.mamba_d_model)
    g.add_argument("--mamba-d-state", type=int, default=d.mamba_d_state)
    g.add_argument("--mamba-d-conv", type=int, default=d.mamba_d_conv)
    g.add_argument("--mamba-expand", type=int, default=d.mamba_expand)
    g.add_argument("--mamba-layers", type=int, default=d.mamba_layers)
    g.add_argument("--mamba-dropout", type=float, default=d.mamba_dropout)
    g.add_argument("--mamba-epochs", type=int, default=d.mamba_epochs)
    g.add_argument("--mamba-patience", type=int, default=d.mamba_patience)
    g.add_argument("--mamba-batch-size", type=int, default=d.mamba_batch_size)
    g.add_argument("--mamba-lr", type=float, default=d.mamba_lr)
    g.add_argument("--mamba-valid-frac", type=float, default=d.mamba_valid_frac)
    g.add_argument("--mamba-horizons", type=_int_list, default=list(d.mamba_horizons))
    g.add_argument("--mamba-targets", type=_str_list, default=list(d.mamba_targets))
    g.add_argument("--mamba-loss-weights", type=_float_list)

    g = p.add_argument_group("롤링 학습 · 검증 (Algorithm 2)")
    g.add_argument("--train-window", type=int, default=d.train_window,
                   help="본 학습창 (거래일) = 검증용 학습창 + 검증 구간 (10년)")
    g.add_argument("--valid-train-window", type=int, default=d.dynamic_train_window,
                   help="검증용 학습창 (거래일, 검증 구간 직전, 8년)")
    g.add_argument("--valid-months", type=int, default=d.dynamic_valid_months, help="검증 구간 (개월, 2년)")
    g.add_argument("--min-train", "--min-window", dest="min_train", type=int, default=d.min_train,
                   help="최소 학습창 (거래일)")
    g.add_argument("--refit-months", type=_int_list, default=list(d.refit_months), help="재추정 월 (분기)")
    g.add_argument("--oos-start", default=d.oos_start, help="첫 테스트 구간 시작")
    g.add_argument("--jump-penalties", type=_float_list, default=list(d.dynamic_jump_penalty),
                   help="jump penalty 후보 (콤마)")
    g.add_argument("--dynamic-lr", type=_float_list, help="(mamba) learning rate 후보도 검증으로 고름 (콤마)")
    g.add_argument("--dynamic-metric", choices=DYNAMIC_METRICS, default=d.dynamic_metric,
                   help="검증 구간 0/1 RiskFree-Asset 전략에서 최대화할 지표")
    g.add_argument("--no-dynamic", action="store_true", help="검증 없이 --jump-penalty 로 고정")

    g = p.add_argument_group("국면 → 자산 선택")
    g.add_argument("--switch-threshold", type=_optional_float, default=d.switch_threshold,
                   help="다른 국면 확률이 이 값을 넘을 때만 전환 (none = argmax)")
    g.add_argument("--selection-threshold", type=float, default=d.selection_threshold,
                   help="BMDA/BMGA 편입: 평활 bull 확률 기준")
    g.add_argument("--smoothing-window", type=int, default=d.smoothing_window,
                   help="τ_ewm: 결합 국면 평활 창 (거래일, 0 = 평활 안 함)")
    g.add_argument("--no-reference-labels", action="store_true", help="사후 기준 국면 · 예측 정확도 계산 생략")

    g = p.add_argument_group("포트폴리오")
    g.add_argument("--cost-bps", type=float, default=d.cost_bps, help="편도 거래비용 (bp)")
    g.add_argument("--delay", type=int, default=d.delay, help="신호 → 적용 지연 (거래일)")
    g.add_argument("--growth-basket", type=_str_list, default=list(d.growth_basket), help="0/1 Fixed Basket 성장")
    g.add_argument("--defensive-basket", type=_str_list, default=list(d.defensive_basket),
                   help="0/1 Fixed Basket 방어")
    g.add_argument("--benchmark-weights", type=_pair, nargs="+", default=None, metavar="ASSET=W",
                   help="액티브 성과 기준 비중 (기본: CalPERS 75/25, Exhibit 19)")
    g.add_argument("--tc-grid", type=_float_list, default=list(d.tc_grid), help="거래비용 민감도 (bp, 콤마)")
    g.add_argument("--split-date", default=d.split_date, help="자산 선택 빈도를 나눠 볼 날짜")

    g = p.add_argument_group("실행")
    g.add_argument("--asset-workers", type=int, default=d.asset_workers,
                   help="동시에 돌릴 (자산 × 시드) 작업 수 (작업마다 별도 프로세스)")
    g.add_argument("--asset-devices", type=_str_list, metavar="DEVS", help="(mamba) 작업에 돌아가며 배정할 GPU")
    g.add_argument("--regimes-from", metavar="DIR",
                   help="이전 실행 폴더의 assets/<자산>/regimes.csv 를 읽어 Step 1-2 (학습) 를 건너뜀")
    g.add_argument("--no-plots", action="store_true")
    g.add_argument("-v", "--verbose", action="store_true")
    g.add_argument("-q", "--quiet", action="store_true")
    return p


def config_from_args(args: argparse.Namespace) -> DualRegimeConfig:
    v = vars(args)
    assets = tuple(v["assets"])
    benchmark = (tuple((a, float(w)) for a, w in v["benchmark_weights"]) if v["benchmark_weights"]
                 else DualRegimeConfig().benchmark_weights)
    return DualRegimeConfig(
        input=v["input_opt"] or v["input"] or "", out_dir=v["out_dir"], date_col=v["date_col"],
        asset_columns=dict(v["asset_col"]), rf_col=v["rf_col"], rf_unit=v["rf_unit"], rf_const=v["rf_const"],
        asset_values=v["asset_values"], assets=assets, global_asset=v["global_asset"], start=v["start"],
        end=v["end"], feature_set=v["feature_set"], feature_return=v["feature_return"], warmup=v["warmup"],
        extra_features=list(v["extra_features"]), macro=tuple(v["macro"]), macro_file=v["macro_file"],
        macro_assets=tuple(v["macro_assets"]), remove_series=list(v["remove_series"]),
        use_features=tuple(v["use_features"]), encoder=v["encoder"], model=v["model"], cont=not v["discrete"],
        jump_penalty=DualRegimeConfig().jump_penalty if v["jump_penalty"] is None else v["jump_penalty"],
        max_feats=v["max_feats"], pin_features=list(v["pin_features"]), center_distance=v["center_distance"],
        n_init=v["n_init"], clip_mul=v["clip_mul"], seed=v["seed"],
        n_seeds=v["n_seeds"], seeds=tuple(v["seeds"] or ()), seed_mode=v["seed_mode"], best_k=v["best_k"],
        device=v["device"],
        mamba_seq_len=v["mamba_seq_len"], mamba_warmup_context=v["mamba_warmup_context"],
        mamba_d_model=v["mamba_d_model"], mamba_d_state=v["mamba_d_state"], mamba_d_conv=v["mamba_d_conv"],
        mamba_expand=v["mamba_expand"], mamba_layers=v["mamba_layers"], mamba_dropout=v["mamba_dropout"],
        mamba_epochs=v["mamba_epochs"], mamba_patience=v["mamba_patience"],
        mamba_batch_size=v["mamba_batch_size"], mamba_lr=v["mamba_lr"], mamba_valid_frac=v["mamba_valid_frac"],
        mamba_horizons=tuple(v["mamba_horizons"]), mamba_targets=tuple(v["mamba_targets"]),
        mamba_loss_weights=tuple(v["mamba_loss_weights"] or ()), train_window=v["train_window"],
        dynamic_train_window=v["valid_train_window"], dynamic_valid_months=v["valid_months"],
        min_train=v["min_train"], refit_months=tuple(v["refit_months"]), oos_start=v["oos_start"],
        dynamic=not v["no_dynamic"], dynamic_jump_penalty=tuple(v["jump_penalties"]),
        dynamic_lr=tuple(v["dynamic_lr"] or ()), dynamic_metric=v["dynamic_metric"],
        switch_threshold=v["switch_threshold"], selection_threshold=v["selection_threshold"],
        smoothing_window=v["smoothing_window"], reference_labels=not v["no_reference_labels"],
        cost_bps=v["cost_bps"], delay=v["delay"], growth_basket=tuple(v["growth_basket"]),
        defensive_basket=tuple(v["defensive_basket"]), benchmark_weights=benchmark, tc_grid=tuple(v["tc_grid"]),
        split_date=v["split_date"], asset_workers=v["asset_workers"],
        asset_devices=tuple(v["asset_devices"] or ()), regimes_from=v["regimes_from"], plots=not v["no_plots"])


def print_summary(result: Dict) -> None:
    perf = result["performance"]
    cols = ["excess_return", "excess_vol", "sharpe", "avg_drawdown", "max_drawdown", "calmar", "turnover"]
    table = perf[[c for c in cols if c in perf.columns]].apply(pd.to_numeric, errors="coerce")
    print()
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(table.to_string())
    s = result["current_state"]
    picked = result.get("selected_seeds")
    if picked is not None and len(picked):
        cfg = result["config"]
        n_seeds = len(result["forecasts"][cfg.global_asset].seeds) or len(cfg.seed_list)
        print(f"\n시드 선택 (재추정마다 검증 상위 {cfg.best_k}개 / {n_seeds}개, 마지막 재추정 "
              f"{picked.index[-1].date()}): " + ", ".join(f"{a} [{v}]" for a, v in picked.iloc[-1].dropna().items()))
    sets = s["BMDA"] if s["global_regime"] == "bear" else s["BMGA"]
    print(f"\n[{s['asof']}] 다음 거래일 글로벌 국면: {s['global_regime']} (bear 확률 {s['global_prob_bear']:.1%}, "
          f"{s['days_in_global_regime']}일째), {'BMDA' if s['global_regime'] == 'bear' else 'BMGA'} = "
          f"{', '.join(sets)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    level = logging.WARNING if args.quiet else logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    if args.list_macro:
        print(format_catalog())
        return 0
    if not (args.input or args.input_opt):
        parser.error("유니버스 파일이 필요합니다")
    try:
        cfg = config_from_args(args)
        if args.jump_penalty is not None and cfg.dynamic and not args.regimes_from:
            logger.warning("--jump-penalty %g 는 --no-dynamic 에서만 쓰입니다. 지금은 검증으로 --jump-penalties %s 중에서 "
                           "고릅니다 (고정하려면 --no-dynamic)", args.jump_penalty,
                           ",".join(f"{x:g}" for x in cfg.dynamic_jump_penalty))
        result = run_dual_regime(cfg)
    except (ValueError, KeyError, FileNotFoundError) as e:
        logger.error("%s", e)
        return 1
    print_summary(result)
    print(f"결과: {os.path.abspath(cfg.out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
