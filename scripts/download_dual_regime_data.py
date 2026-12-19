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

글로벌 매크로 변수 (``run_dual_regime.py --macro`` · ``run_pipeline.py --macro`` 의 카탈로그, ``--list-macro``) 는
``--macro`` 로 같은 이름의 열을 가진 별도 파일(``--macro-out``, 기본 macro.csv)에 받는다. 열마다 원래 관측일 그대로
(주간 NFCI 는 금요일) 저장하고, 빈 날은 비워 둔다::

    python scripts/download_dual_regime_data.py --macro DXY,VIX,PCR,T10Y2Y,CREDIT --out universe.csv
    python scripts/download_dual_regime_data.py --macro-only --macro all --macro-out macro.csv
    python run_dual_regime.py universe.csv --macro DXY VIX T10Y2Y CREDIT --macro-file macro.csv

무위험금리는 기본으로 FRED DTB3 를 받는다. FRED 가 막혀 있으면 (HTTP 403) 다음 중 하나를 ``--rf-series`` 로 준다::

    --rf-series DTB3.csv        브라우저로 https://fred.stlouisfed.org/series/DTB3 의 Download → CSV 로 받아 올린 파일
                                (첫 열 날짜, 마지막 열 금리 연율 %, 휴일 '.' 또는 빈 칸)
    --rf-series 'yahoo:^IRX'    Yahoo Finance 13주 T-bill 할인율 (연율 %, DTB3 와 거의 같은 값)

소스: FRED (fredgraph.csv), Yahoo Finance (yfinance), Cboe 풋/콜 비율 아카이브 (1995-09 ~ 2019-10-04 까지만 무료로
제공되므로 그 뒤까지 쓰려면 다른 데이터의 열을 PCR 이름으로 넣거나 ``--macro PCR=열`` 로 지정한다).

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
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from regime_jm.macro import CATALOG, MacroVar, lookup  # noqa: E402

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
CBOE_URL = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{name}.csv"
# Cboe 풋/콜 비율 무료 아카이브: 앞 파일부터 이어 붙이고 겹치는 날은 뒤 파일 값 (1995-09 ~ 2003, 2003-10 ~ 2012-06,
# 2006-11 ~ 2019-10-04). 2019-10 이후는 CSV 로 제공되지 않는다
CBOE_FILES = {
    "total": ("pcratioarchive", "totalpcarchive", "totalpc"),
    "equity": ("pcratioarchive", "equitypcarchive", "equitypc"),
    "index": ("pcratioarchive", "indexpcarchive", "indexpc"),
}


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


class FredError(RuntimeError):
    """FRED 에서 시리즈를 받지 못함 (예: HTTP 403 — FRED 가 이 환경의 요청을 거부)."""


def _fred_table(df: pd.DataFrame, name: str) -> pd.Series:
    """FRED CSV 표 (첫 열 날짜, 마지막 열 값, 휴일은 '.' 또는 빈 칸) → 날짜별 값."""
    s = pd.to_numeric(df.iloc[:, -1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.rename(name)


def download_fred(series: str = "DTB3") -> pd.Series:
    url = FRED_URL.format(series=series)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            raw = r.read().decode("utf-8")
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        raise FredError(f"FRED 에서 {series} 를 받지 못했습니다 ({e}; {url})") from e
    return _fred_table(pd.read_csv(io.StringIO(raw)), series)


def load_rf(spec: str, start: Optional[str] = None, end: Optional[str] = None,
            fetch: Optional[Dict[str, object]] = None) -> pd.Series:
    """--rf-series → 날짜별 무위험금리 (연율 %).

    파일 경로 (csv · xlsx)        첫 열 날짜, 마지막 열 금리 (FRED 웹에서 받은 DTB3.csv 그대로)
    yahoo:TICKER (예: yahoo:^IRX) Yahoo Finance 종가 (^IRX = 13주 T-bill 할인율, 연율 %)
    그 밖                         FRED 시리즈 이름 (기본 DTB3)
    """
    fetch = {"fred": download_fred, "yahoo": download_prices, **(fetch or {})}
    spec = str(spec).strip()
    if os.path.isfile(spec):
        df = pd.read_excel(spec) if spec.lower().endswith((".xlsx", ".xls")) else pd.read_csv(spec)
        return _fred_table(df, os.path.splitext(os.path.basename(spec))[0]).dropna().sort_index()
    if spec.lower().startswith("yahoo:"):
        ticker = spec.split(":", 1)[1]
        return fetch["yahoo"]([ticker], start, end)[ticker].dropna().rename(ticker)
    try:
        return fetch["fred"](spec)
    except FredError as e:
        raise SystemExit(f"{e}\n무위험금리를 다른 곳에서 받으려면 --rf-series 로 다음 중 하나를 주세요:\n"
                         f"  --rf-series DTB3.csv      브라우저로 https://fred.stlouisfed.org/series/{spec} 에서 "
                         "Download → CSV 로 받아 올린 파일\n"
                         "  --rf-series 'yahoo:^IRX'  Yahoo Finance 13주 T-bill 할인율 (연율 %, DTB3 와 거의 같음)") from e


def _fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def parse_cboe_csv(text: str, kind: str) -> pd.Series:
    """Cboe 풋/콜 CSV (머리말 몇 줄 + DATE · ... · P/C Ratio 표) → 날짜별 비율. kind: total | equity | index.

    통합 아카이브(pcratioarchive)는 TOTAL · INDEX · EQUITY 비율 열이 함께 있어 kind 로 고른다.
    """
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if line.split(",", 1)[0].strip().strip('"').lower() in ("date", "trade_date")), None)
    if start is None:
        raise ValueError("Cboe CSV 에서 DATE 머리줄을 찾지 못했습니다")
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    ratio = [c for c in df.columns[1:] if "ratio" in c.lower() and len(c) < 60]
    if len(ratio) > 1:
        ratio = [c for c in ratio if kind.lower() in c.lower()]
    if len(ratio) != 1:
        raise ValueError(f"Cboe CSV 에서 {kind} 풋/콜 비율 열을 고르지 못했습니다: {list(df.columns)}")
    dates = pd.to_datetime(df.iloc[:, 0].str.strip(), format="%m/%d/%Y", errors="coerce")
    values = pd.to_numeric(df[ratio[0]].str.strip(), errors="coerce")
    s = pd.Series(values.to_numpy(), index=dates).dropna()
    s = s[s.index.notna() & (s > 0)]
    return s[~s.index.duplicated(keep="last")].sort_index()


def download_cboe(kind: str) -> pd.Series:
    """Cboe 무료 아카이브 파일들을 이어 붙인 풋/콜 비율 (겹치는 날은 뒤 파일 우선)."""
    out: Optional[pd.Series] = None
    for name in CBOE_FILES[kind]:
        s = parse_cboe_csv(_fetch_text(CBOE_URL.format(name=name)), kind)
        out = s if out is None else s.combine_first(out)
    return out


def download_macro(names: Sequence[str], start: Optional[str], end: Optional[str],
                   fetch: Optional[Dict[str, object]] = None) -> pd.DataFrame:
    """카탈로그 매크로 변수 → 넓은 표 (열 = 카탈로그 이름, 각자의 관측일, 빈 날은 NaN).

    fetch 로 소스별 함수를 바꿀 수 있다 (테스트용): {"fred": f(series), "yahoo": f(tickers, start, end), "cboe": f(kind)}.
    """
    fetch = {"fred": download_fred, "yahoo": download_prices, "cboe": download_cboe, **(fetch or {})}
    vars_: List[MacroVar] = [lookup(n) for n in names]
    yahoo = [v for v in vars_ if v.source.startswith("yahoo:")]
    cols: Dict[str, pd.Series] = {}
    if yahoo:
        close = fetch["yahoo"]([v.source_code for v in yahoo], start, end)
        for v in yahoo:
            cols[v.name] = close[v.source_code].dropna()
    for v in vars_:
        kind, code = v.source.split(":", 1)
        if kind == "fred":
            cols[v.name] = fetch["fred"](code).dropna()
        elif kind == "cboe":
            cols[v.name] = fetch["cboe"](code).dropna()
        elif kind != "yahoo":
            raise ValueError(f"알 수 없는 소스 {v.source}")
    out = pd.DataFrame({n: cols[n] for n in [v.name for v in vars_]})
    out.index = pd.DatetimeIndex(out.index).tz_localize(None).normalize()
    if start is not None:
        out = out[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out[out.index <= pd.Timestamp(end)]
    out = out.dropna(how="all").sort_index()
    out.index.name = "date"
    return out


def parse_macro_names(items: Sequence[str]) -> List[str]:
    names: List[str] = []
    for item in items:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            for n in (CATALOG if part.lower() == "all" else [lookup(part).name]):
                if n not in names:
                    names.append(n)
    return names


def build_universe(specs: Dict[str, str], start: Optional[str], end: Optional[str],
                   rf_series: str = "DTB3") -> pd.DataFrame:
    parsed = {a: parse_spec(s) for a, s in specs.items()}
    tickers = sorted({t for segs in parsed.values() for seg in segs for t, _ in seg.parts})
    rf = load_rf(rf_series, start, end)  # 금리 먼저 (FRED 가 막혔으면 가격을 받기 전에 멈춤)
    close = download_prices(tickers, start, end)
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
    p.add_argument("--rf-series", default="DTB3",
                   help="무위험금리 (연율 %%): FRED 시리즈 이름, 파일 경로 (FRED 웹에서 받은 DTB3.csv), "
                        "또는 yahoo:티커 (예: 'yahoo:^IRX')")
    p.add_argument("--out", default="universe.csv")
    p.add_argument("--macro", nargs="+", default=[], metavar="NAMES",
                   help="함께 받을 글로벌 매크로 변수 (콤마 · 공백, all = 카탈로그 전부; run_dual_regime.py --list-macro)")
    p.add_argument("--macro-out", default="macro.csv", help="매크로 변수 파일")
    p.add_argument("--macro-only", action="store_true", help="유니버스는 받지 않고 매크로 변수만")
    args = p.parse_args(argv)

    try:
        macro_names = parse_macro_names(args.macro)
    except ValueError as e:
        p.error(str(e))
    if args.macro_only and not macro_names:
        p.error("--macro-only 에는 --macro 가 필요합니다")
    if macro_names:
        macro = download_macro(macro_names, args.start, args.end)
        macro.to_csv(args.macro_out, float_format="%.8g")
        print(f"{args.macro_out}: {len(macro)} rows, {macro.index[0].date()} ~ {macro.index[-1].date()}")
        for c in macro.columns:
            v = CATALOG[c]
            s = macro[c].dropna()
            print(f"  {c:13s} {v.source:22s} {s.index[0].date()} ~ {s.index[-1].date()} ({len(s)} obs, "
                  f"기본 변환 {v.transform})" + (f"  ※ {v.note}" if v.note else ""))
        print(f"사용: python run_dual_regime.py universe.csv --macro {' '.join(macro.columns)} "
              f"--macro-file {args.macro_out}")
    if args.macro_only:
        return 0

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
    rf = table["RiskFree"].dropna()
    print(f"RiskFree (연율 %): 최소 {rf.min():.2f} · 중앙값 {rf.median():.2f} · 최대 {rf.max():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
