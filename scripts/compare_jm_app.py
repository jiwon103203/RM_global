#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""jump-models-application 과 RM_global(--encoder none) 의 결과가 같은지 확인한다.

같은 입력 · 같은 jump-models-application 명령 인자로 두 저장소의 run_pipeline.py 를 각각 실행하고
피처 · 국면 · 상태 확률 · 중심점 거리(백분위) · sjm 피처 가중치 · 재추정 파라미터 · 0/1 전략 수익률을 비교한다.

    python scripts/compare_jm_app.py --jm-app /content/jump-models-application --out cmp -- \\
        --input data.xlsx --jump-penalty 30 --feature-set extra --min-window 1500 --model sjm --max-feats 5 \\
        --cost-bps 0 --remove-series var --remove-series DD --pin-feature sortino_20 --centroid-distance --no-cont

``--`` 뒤는 jump-models-application 의 run_pipeline.py 인자 그대로다 (--outdir 는 이 스크립트가 정한다).
RM_global 쪽에는 같은 인자에 다음을 붙인다 (두 저장소의 규칙 차이를 맞추는 설정):
  --encoder none    Mamba 없이 피처 → Jump Model
  --rf-lag 0        초과수익률 · 현금 수익률에 t일 금리 사용 (jump-models-application 의 excess_ret = ret - rf)
  --delay d+1       jump-models-application 의 --delay d (t일 신호를 t+d+1 일 수익률부터 적용) 와 같은 체결 시점

부동소수점 끝자리(~1e-14)는 프로세스마다 달라질 수 있어 실수 비교는 --atol (기본 1e-9) 로 한다.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 결과에 영향이 없는 jump-models-application 출력 옵션 (RM_global 에 넘기지 않음): 이름 → 값 개수
_OUTPUT_ONLY = {"--save-features": 0, "--excel": 0, "--no-robustness": 0, "--no-episodes": 0, "--no-plot": 0,
                "--quiet": 0, "--plot-font": 1, "--weight-group": 1}


def _split_option(args: List[str], name: str) -> Tuple[List[str], List[str]]:
    """args 에서 ``name 값`` / ``name=값`` 을 빼고 (남은 인자, 값 목록) 을 돌려준다."""
    rest, values = [], []
    it = iter(args)
    for a in it:
        if a == name:
            values.append(next(it))
        elif a.startswith(name + "="):
            values.append(a.split("=", 1)[1])
        else:
            rest.append(a)
    return rest, values


def rm_arguments(jm_args: List[str]) -> List[str]:
    """jump-models-application 인자 → 같은 결과를 내는 RM_global 인자."""
    args = list(jm_args)
    for name, n_values in _OUTPUT_ONLY.items():
        out, it = [], iter(args)
        for a in it:
            if a == name:
                for _ in range(n_values):
                    next(it)
            elif not (n_values and a.startswith(name + "=")):
                out.append(a)
        args = out
    args, delay = _split_option(args, "--delay")
    args, delays = _split_option(args, "--delays")
    d = int(delay[-1]) if delay else 1
    args += ["--delay", str(d + 1)]
    if delays:
        args += ["--delays", ",".join(str(int(x) + 1) for x in delays[-1].split(",") if x.strip())]
    return args + ["--encoder", "none", "--rf-lag", "0", "--no-plots", "-q"]


def _run(cmd: List[str], log_path: str) -> None:
    print("$ " + " ".join(cmd), flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        with open(log_path, encoding="utf-8") as f:
            tail = f.read()[-3000:]
        raise SystemExit(f"실행 실패 (exit {rc}), 로그 {log_path}:\n{tail}")


def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
    try:
        df.index = pd.DatetimeIndex(pd.to_datetime(df.index))
    except (ValueError, TypeError):
        pass
    return df


class Report:
    def __init__(self, atol: float):
        self.atol, self.rows = atol, []

    def exact(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append((name, bool(ok), detail))

    def close(self, name: str, a, b) -> None:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != b.shape:
            self.rows.append((name, False, f"shape {a.shape} vs {b.shape}"))
            return
        both_nan = np.isnan(a) & np.isnan(b)
        diff = np.where(both_nan, 0.0, np.abs(a - b))
        worst = float(np.nanmax(diff)) if diff.size else 0.0
        ok = bool(np.isfinite(diff).all() and worst <= self.atol)
        self.rows.append((name, ok, f"max |diff| {worst:.2e}"))

    def print(self) -> bool:
        width = max(len(r[0]) for r in self.rows)
        for name, ok, detail in self.rows:
            print(f"  [{'OK' if ok else 'FAIL'}] {name:<{width}}  {detail}")
        return all(ok for _, ok, _ in self.rows)


def compare(jm_dir: str, rm_dir: str, atol: float = 1e-9) -> bool:
    rep = Report(atol)

    fa, fb = _read(os.path.join(jm_dir, "features.csv")), _read(os.path.join(rm_dir, "features.csv"))
    rep.exact("features: 열 이름 · 순서", list(fa.columns) == list(fb.columns),
              f"{len(fa.columns)}개: {', '.join(fa.columns)}" if list(fa.columns) == list(fb.columns)
              else f"jm-app {list(fa.columns)} / RM {list(fb.columns)}")
    rep.exact("features: 날짜", fa.index.equals(fb.index), f"{len(fa)} vs {len(fb)}행")
    if list(fa.columns) == list(fb.columns) and fa.index.equals(fb.index):
        rep.close("features: 값", fa.to_numpy(), fb.to_numpy())

    ra, rb = _read(os.path.join(jm_dir, "regimes.csv")), _read(os.path.join(rm_dir, "regimes.csv"))
    same_idx = ra.index.equals(rb.index)
    rep.exact("regimes: 날짜", same_idx, f"{len(ra)} vs {len(rb)}행 ({ra.index[0].date()} ~ {ra.index[-1].date()})")
    if same_idx:
        n_bad = int((ra["regime"].to_numpy() != rb["regime"].to_numpy()).sum())
        rep.exact("regimes: regime", n_bad == 0, f"다른 날 {n_bad}일 / bear {float((rb['regime'] == 1).mean()):.1%}")
        proba = sorted(c for c in ra.columns if c.startswith("proba_"))
        rep.close("regimes: 상태 확률 (proba_k = prob_k)", ra[proba], rb[[c.replace("proba_", "prob_") for c in proba]])
        rep.exact("regimes: refit_date", (pd.to_datetime(ra["refit_date"]).to_numpy()
                                          == pd.to_datetime(rb["refit_date"]).to_numpy()).all(),
                  f"재추정 {ra['refit_date'].nunique()}회")
        dist = [c for c in ra.columns if c.startswith("dist_")]
        if dist:
            missing = [c for c in dist if c not in rb.columns]
            rep.exact("regimes: 중심점 거리 열", not missing, ", ".join(dist) if not missing else f"없음: {missing}")
            for c in dist:
                if c in rb.columns:
                    rep.close(f"regimes: {c}", ra[c], rb[c])

    wa_path, wb_path = os.path.join(jm_dir, "feat_weights.csv"), os.path.join(rm_dir, "feat_weights.csv")
    if os.path.exists(wa_path):
        wa, wb = _read(wa_path), _read(wb_path)
        ok = list(wa.columns) == list(wb.columns) and wa.index.equals(wb.index)
        rep.exact("sjm feat_weights: 재추정 × 피처", ok, f"{wa.shape} vs {wb.shape}")
        if ok:
            rep.close("sjm feat_weights: 값", wa, wb)
            kept = (wb > 0).sum(axis=1)
            rep.exact("sjm feat_weights: 선택 피처 수", ((wa > 0).sum(axis=1) == kept).all(),
                      f"재추정 평균 {kept.mean():.1f}개 (최소 {kept.min()} · 최대 {kept.max()})")

    pa = pd.read_csv(os.path.join(jm_dir, "refit_params.csv"))
    pb = pd.read_csv(os.path.join(rm_dir, "refit_params.csv"))
    if len(pa) == len(pb):
        rep.close("refit_params: freq · 연율 수익률 · 연율 변동성",
                  pa[["freq", "ret_ann", "vol_ann"]], pb[["freq", "ann_ret", "ann_vol"]])
    else:
        rep.exact("refit_params: 행 수", False, f"{len(pa)} vs {len(pb)}")

    sa, sb = _read(os.path.join(jm_dir, "strategy.csv")), _read(os.path.join(rm_dir, "strategy.csv"))
    common = sa.index.intersection(sb.index)
    rep.close(f"strategy: 위험자산 비중 (공통 {len(common)}일)", sa.loc[common, "weight"], sb.loc[common, "weight"])
    rep.close("strategy: 무위험 수익률 (rf = rf_ret)", sa.loc[common, "rf"], sb.loc[common, "rf_ret"])
    # 첫 공통일은 jump-models-application 이 그 전날 비중을 bull 로 채워 거래비용이 다를 수 있어 뺀다
    rep.close("strategy: 전략 수익률 (jm = strat_ret)", sa.loc[common[1:], "jm"], sb.loc[common[1:], "strat_ret"])
    cagr = lambda r: float((1.0 + r).prod() ** (252.0 / len(r)) - 1.0)  # noqa: E731
    ca, cb = cagr(sa.loc[common[1:], "jm"]), cagr(sb.loc[common[1:], "strat_ret"])
    rep.exact("strategy: 공통 구간 CAGR", abs(ca - cb) <= 1e-9, f"jm-app {ca:.4%} / RM {cb:.4%}")
    return rep.print()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("사용법: compare_jm_app.py --jm-app 경로 [--out 폴더] [--atol 1e-9] -- <jump-models-application 인자>")
        return 2
    cut = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jm-app", required=True, help="jump-models-application 폴더 (run_pipeline.py 가 있는 곳)")
    p.add_argument("--out", default="compare_jm_app", help="두 실행의 결과 폴더 (jm_app/, rm_global/)")
    p.add_argument("--atol", type=float, default=1e-9, help="실수 비교 허용 오차")
    p.add_argument("--skip-run", action="store_true", help="실행하지 않고 --out 의 기존 결과만 비교")
    opts = p.parse_args(argv[:cut])
    jm_args, _ = _split_option(argv[cut + 1:], "--outdir")
    jm_dir, rm_dir = os.path.join(opts.out, "jm_app"), os.path.join(opts.out, "rm_global")

    if not opts.skip_run:
        os.makedirs(opts.out, exist_ok=True)
        jm_script = os.path.join(opts.jm_app, "run_pipeline.py")
        if not os.path.exists(jm_script):
            raise SystemExit(f"{jm_script} 가 없습니다 (--jm-app 확인)")
        _run([sys.executable, jm_script, *jm_args, "--outdir", jm_dir, "--save-features", "--no-plot"],
             os.path.join(opts.out, "jm_app.log"))
        _run([sys.executable, os.path.join(ROOT, "run_pipeline.py"), *rm_arguments(jm_args), "--outdir", rm_dir],
             os.path.join(opts.out, "rm_global.log"))

    print(f"\n비교: {jm_dir} (jump-models-application) vs {rm_dir} (RM_global --encoder none)")
    ok = compare(jm_dir, rm_dir, opts.atol)
    print("\n결과: " + ("모두 일치" if ok else "불일치가 있습니다"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
