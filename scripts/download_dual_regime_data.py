#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_dual_regime.py 용 유니버스 파일 (10개 위험자산 + RiskFree) 을 무료 데이터로 만든다.

논문(Exhibit 1 · 21)은 Bloomberg 총수익 지수(SPTR, SPTRMDCP, RU20INTR, NDDUEAFE, LUTLTRUU, IBOXHY, LUACTRUU,
DJUSRET, DBLCDBCE, GOLDLNPM)와 FRED DTB3 를 쓴다. Bloomberg 데이터가 있으면 그 파일을 바로 run_dual_regime.py 에
넣으면 된다 (열 이름이 자산 이름 · Bloomberg 티커 · ETF 티커면 자동 인식). 없을 때 이 스크립트로 대체 데이터를 받는다.

    --preset etf   논문 Exhibit 21 의 ETF (IVV, IJH, IWM, EFA, SPTL, HYG, SPBO, IYR, DBC, GLD). 모두 있는 날은
                   2011-04 (SPBO) 부터라 10년 학습창이면 표본 밖 구간이 2021 년 이후뿐이다
    --preset long  (기본) 2000 년 이전부터 있는 총수익 지수 · 인덱스 펀드 · ETF 대체 (아래 LONG). 금(GC=F 선물)이
                   2000-08 부터라 공통 시작일이 2000-08 이다. 1990 년부터 쓰려면 Bloomberg 데이터가 필요하다

논문의 수익률 기준: 8개 자산은 총수익(TR) 지수, Commodity 는 초과수익(ER, 담보 T-bill 이자 제외) 지수 DBLCDBCE,
Gold 는 LBMA 현물 가격(금은 현금흐름이 없어 가격 = 총수익) 이다. 여기서는 Yahoo Finance 수정주가(배당 · 분배금 재투자 =
총수익, 펀드 · ETF 는 보수만큼 낮음) 와 FRED DTB3 (3개월 T-bill, 연율 %) 로 같은 기준을 맞춘다. 가격 지수(^MID, ^RUT 등)는
배당이 빠져 연 1.5%p 가량 낮으므로 쓰지 않는다.

    python scripts/download_dual_regime_data.py --out universe.csv
    python scripts/download_dual_regime_data.py --preset etf --out universe_etf.csv
    python scripts/download_dual_regime_data.py --ticker Corporate=VFICX EAFE=VTMGX --out universe.csv
    python run_dual_regime.py universe.csv --device cuda:0

``--ticker ASSET=SPEC`` 의 SPEC:
    T                   티커 하나 (수정주가)
    T1*w1+T2*w2         일간 리밸런싱 혼합 (예: EAFE=VEURX*0.65+VPACX*0.35)
    SPEC-RF             그날의 무위험 수익률(전날 DTB3/100/252, run_dual_regime.py 의 RiskFree 와 같음)을 뺀 초과수익.
                        담보 이자를 버는 펀드 → ER 지수 (예: DBC-RF ≈ DBLCDBCE − 보수)
    SPEC1>SPEC2         이어 붙이기: SPEC2 가 있는 날부터 SPEC2, 그 전은 SPEC1 의 수익률 (셸에서는 따옴표로 감싼다)
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ASSETS = ("LargeCap", "MidCap", "SmallCap", "EAFE", "Treasury", "HighYield", "Corporate", "REIT", "Commodity", "Gold")

ETF = {  # Exhibit 21
    "LargeCap": "IVV", "MidCap": "IJH", "SmallCap": "IWM", "EAFE": "EFA", "Treasury": "SPTL",
    "HighYield": "HYG", "Corporate": "SPBO", "REIT": "IYR", "Commodity": "DBC", "Gold": "GLD",
}
LONG = {  # 긴 표본 대체 (괄호: Yahoo 시작, 논문 지수와의 차이). 모두 총수익 기준
    "LargeCap": "^SP500TR",               # 1988, S&P 500 총수익 지수 (= SPTR)
    "MidCap": "IJH",                      # 2000-05, S&P MidCap 400 ETF (≈ SPTRMDCP − 보수 0.05%/년)
    "SmallCap": "IWM",                    # 2000-05, Russell 2000 ETF (≈ RU20INTR − 보수 0.19%/년). ^RUTTR 은 1995 부터지만
                                          #          잘못된 값이 있다 (2015-10-20 −26%, 다음 날 +33%)
    "EAFE": "VEURX*0.65+VPACX*0.35",      # 1990, Vanguard 유럽 · 태평양 인덱스 펀드 혼합 (≈ MSCI EAFE 지역 비중)
    "Treasury": "VUSTX",                  # 1986, Vanguard 장기 국채 펀드
    "HighYield": "VWEHX",                 # 1980, Vanguard 하이일드 회사채 펀드 (NAV 가 1센트 단위라 수익률 0 인 날이 많음)
    "Corporate": "VWESX",                 # 1980, Vanguard 장기 투자등급 회사채 펀드 (듀레이션이 지수보다 김)
    "REIT": "FRESX",                      # 1986, Fidelity 부동산 펀드
    "Commodity": "^TRCCRB>DBC-RF",        # ER 지수. 2006-02 부터 DBC(DBLCDBCE 추종 + 담보 T-bill 이자) − T-bill,
                                          #          그 전은 TR/CC CRB 선물 지수 (1994, 2006~ 연수익률이 DBC − T-bill 과 비슷)
    "Gold": "GC=F",                       # 2000-08, 금 선물 근월물 (≈ LBMA 현물)
}
PRESETS = {"etf": ETF, "long": LONG}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


@dataclass(frozen=True)
class Segment:
    """SPEC 의 한 구간: 일간 리밸런싱 혼합 parts [(티커, 가중치)] 와 무위험 수익률 차감 여부 (``-RF``)."""
    parts: Tuple[Tuple[str, float], ...]
    excess: bool = False


def _parse_blend(text: str, spec: str) -> Tuple[Tuple[str, float], ...]:
    parts = []
    for term in text.split("+"):
        term = term.strip()
        if not term:
            raise ValueError(f"빈 항이 있습니다: {spec!r}")
        ticker, _, w = term.partition("*")
        parts.append((ticker.strip(), float(w) if w else 1.0))
    total = sum(w for _, w in parts)
    if total <= 0 or any(w < 0 for _, w in parts):
        raise ValueError(f"가중치는 0 이상이고 합이 0 보다 커야 합니다: {spec!r}")
    return tuple((t, w / total) for t, w in parts)


def parse_spec(spec: str) -> List[Segment]:
    """'T' · 'T1*0.6+T2*0.4' (가중치 합으로 정규화) · 'SPEC-RF' · 'SPEC1>SPEC2' → 구간 목록 (모듈 docstring)."""
    segments = []
    for text in spec.split(">"):
        text = text.strip()
        excess = text.upper().endswith("-RF")
        if excess:
            text = text[:-3]
        segments.append(Segment(_parse_blend(text, spec), excess))
    return segments


def download_prices(tickers: Sequence[str], start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as e:
        raise SystemExit("yfinance 가 필요합니다: pip install yfinance") from e
    data = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, threads=True)
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]].rename(
        columns={"Close": tickers[0]})
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    missing = [t for t in tickers if t not in close.columns or close[t].notna().sum() == 0]
    if missing:
        raise SystemExit(f"Yahoo Finance 에서 받지 못한 티커: {missing}")
    return close


def segment_returns(close: pd.DataFrame, seg: Segment, rf: pd.Series) -> Tuple[pd.Timestamp, pd.Series]:
    """구간 하나의 (기준일, 일간 수익률). 기준일은 모든 구성 종목이 있는 첫날이고 수익률은 그다음 날부터.

    rf 는 close 날짜에 맞춘 연율 % 금리. ``-RF`` 면 t 일 수익률에서 t-1 일 금리/100/252 를 뺀다.
    """
    px = close[[t for t, _ in seg.parts]].dropna()
    if len(px) < 2:
        raise SystemExit(f"데이터가 부족합니다: {[t for t, _ in seg.parts]}")
    ret = (px.pct_change().iloc[1:] * np.array([w for _, w in seg.parts])).sum(axis=1)
    if seg.excess:
        ret = ret - (rf.reindex(px.index).ffill() / 100.0 / 252).shift(1).iloc[1:].fillna(0.0)
    return px.index[0], ret


def asset_level(close: pd.DataFrame, segments: Sequence[Segment], rf: pd.Series) -> pd.Series:
    """구간들 → 수준값. 뒤 구간이 있는 날부터 뒤 구간을 쓰고, 그 전은 앞 구간의 수익률로 이어 100 에서 시작한다."""
    if len(segments) == 1 and len(segments[0].parts) == 1 and not segments[0].excess:
        return close[segments[0].parts[0][0]]
    base, ret = segment_returns(close, segments[-1], rf)
    for seg in reversed(segments[:-1]):
        b, r = segment_returns(close, seg, rf)
        earlier = r[r.index <= base]
        if len(earlier):
            ret, base = pd.concat([earlier, ret]), b
    return pd.concat([pd.Series([100.0], index=[base]), 100.0 * (1.0 + ret).cumprod()])


def download_fred(series: str = "DTB3") -> pd.Series:
    with urllib.request.urlopen(FRED_URL.format(series=series), timeout=60) as r:
        raw = r.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")  # 휴일은 '.'
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.rename(series)


def build_universe(specs: Dict[str, str], start: Optional[str], end: Optional[str],
                   rf_series: str = "DTB3") -> pd.DataFrame:
    parsed = {a: parse_spec(s) for a, s in specs.items()}
    tickers = sorted({t for segs in parsed.values() for seg in segs for t, _ in seg.parts})
    close = download_prices(tickers, start, end)
    rf = download_fred(rf_series)
    rf_close = rf.reindex(rf.index.union(close.index)).ffill().reindex(close.index)
    out = pd.DataFrame({a: asset_level(close, segs, rf_close) for a, segs in parsed.items()})
    out["RiskFree"] = rf.reindex(rf.index.union(out.index)).ffill().reindex(out.index)
    out = out.loc[out["LargeCap"].notna()]
    out.index.name = "date"
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--preset", choices=tuple(PRESETS), default="long")
    p.add_argument("--ticker", nargs="+", default=[], metavar="ASSET=SPEC",
                   help="자산별 티커 덮어쓰기 (티커 또는 T1*w1+T2*w2)")
    p.add_argument("--start", default="1989-01-01", help="받을 시작일 (warmup · 학습창 포함)")
    p.add_argument("--end", default=None)
    p.add_argument("--rf-series", default="DTB3", help="FRED 무위험금리 시리즈 (연율 %%)")
    p.add_argument("--out", default="universe.csv")
    args = p.parse_args(argv)

    specs = dict(PRESETS[args.preset])
    for item in args.ticker:
        asset, sep, spec = item.partition("=")
        if not sep or asset not in ASSETS or not spec:
            p.error(f"--ticker 는 ASSET=SPEC (ASSET: {', '.join(ASSETS)}) 이어야 합니다 (got {item!r})")
        specs[asset] = spec
    table = build_universe(specs, args.start, args.end, args.rf_series)
    table.to_csv(args.out, float_format="%.8g")

    first = {c: table[c].first_valid_index() for c in table.columns}
    print(f"{args.out}: {len(table)} rows, {table.index[0].date()} ~ {table.index[-1].date()}")
    for c in table.columns:
        print(f"  {c:10s} {specs.get(c, args.rf_series):24s} from {first[c].date()}")
    common = max(first.values())
    late = [c for c, d in first.items() if d == common]
    print(f"모든 열이 있는 날: {common.date()} ({', '.join(late)}) — run_dual_regime.py 는 이 날부터 쓴다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
