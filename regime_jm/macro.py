"""대표 글로벌 매크로 변수 카탈로그 (``--macro``).

``--extra-features 파일:열:변환`` 은 어떤 열이든 받지만 변수마다 열 이름 · 변환을 직접 정해야 한다. ``--macro DXY VIX PCR`` 은
자주 쓰는 매크로 변수를 이름으로 고르면 아래 카탈로그의 열 이름 후보로 입력 파일에서 열을 찾고 기본 변환을 적용한다.
파일은 ``--macro-file`` (기본: 입력 파일) 이고, ``scripts/download_dual_regime_data.py --macro ...`` 가 무료 소스
(FRED · Yahoo Finance · Cboe) 에서 같은 열 이름으로 만들어 준다. Bloomberg 등 다른 데이터는 열 이름을 카탈로그 이름(예: DXY)으로
두거나 ``DXY=열이름`` 으로 지정한다.

지정 형식 (공백으로 여러 개):  NAME | NAME:변환 | NAME=열 | NAME=열:변환
    DXY                 카탈로그 기본 변환 (DXY 는 logdiff_21 = 1개월 로그 변화율) → 피처 이름 DXY[logdiff_21]
    VIX:log+zscore_252  변환 직접 지정 (변환 규칙은 ``features.apply_transform``) → VIX[log+zscore_252]
    PCR=PCR_BBG         입력 파일의 열 PCR_BBG 를 PCR 로 사용
    VIX:none            변환 없이 수준 → VIX
같은 변수를 변환을 달리해 여러 번 줄 수 있다 (예: VIX:log VIX:diff_5).

변환은 원래 관측 주기에서 과거 값만 써서 적용한 뒤 거래일에 forward-fill 로 맞춘다 (``data_io.align_to_index``).
발표 시차가 있는 변수(주간 NFCI 등)는 기본 변환에 lag 를 넣었다. 마지막 관측이 데이터 끝보다 31일 넘게 이르면 (예: Cboe 무료
풋/콜 비율은 2019-10 까지) 그 뒤를 같은 값으로 채우게 되므로 오류로 멈춘다 (``--end`` 로 표본을 줄이거나 최신 파일을 쓴다).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import pandas as pd

from .data_io import _norm, align_to_index, load_series, read_table
from .features import apply_transform, is_valid_transform

logger = logging.getLogger(__name__)

STALE_DAYS = 31  # 마지막 관측이 데이터 끝보다 이만큼(일) 넘게 이르면 오류


@dataclass(frozen=True)
class MacroVar:
    name: str             # --macro 이름 = 기본 열 이름
    description: str
    category: str
    source: str           # 무료 소스: fred:SERIES | yahoo:TICKER | cboe:total|equity|index
    transform: str        # 기본 변환
    aliases: tuple = ()   # 입력 파일 열 이름 후보 (이름 · 소스 코드 외 추가, 대소문자 · 기호 무시하고 정확히 일치)
    note: str = ""

    @property
    def source_code(self) -> str:
        return self.source.split(":", 1)[1]

    @property
    def column_aliases(self) -> tuple:
        names = (self.name, self.source_code) + tuple(self.aliases)
        out = []
        for n in names:
            k = _norm(n)
            if k and k not in out:
                out.append(k)
        return tuple(out)


CATALOG: Dict[str, MacroVar] = {v.name: v for v in (
    # 달러
    MacroVar("DXY", "ICE 미국 달러 인덱스 (6개 선진국 통화 대비)", "dollar", "yahoo:DX-Y.NYB", "logdiff_21",
             ("USDX", "DollarIndex", "DXY Index", "DXY Curncy")),
    MacroVar("USD_BROAD", "Fed 명목 광의 달러 지수 (26개 교역국 통화 대비)", "dollar", "fred:DTWEXBGS", "logdiff_21",
             ("BroadDollar",), "2006-01 부터"),
    # 변동성 · 심리
    MacroVar("VIX", "Cboe VIX (S&P 500 30일 내재변동성)", "volatility", "fred:VIXCLS", "log",
             ("^VIX", "VIX Index")),
    MacroVar("MOVE", "ICE BofA MOVE (미 국채 내재변동성)", "volatility", "yahoo:^MOVE", "log", ("MOVE Index",)),
    MacroVar("SKEW", "Cboe SKEW (S&P 500 꼬리위험)", "volatility", "yahoo:^SKEW", "none", ("SKEW Index",)),
    MacroVar("PCR", "Cboe 전체 풋/콜 거래량 비율 (5일 반감기 평활)", "sentiment", "cboe:total", "ewm_5",
             ("PutCall", "PCRatio", "PCR_TOTAL", "TotalPC", "P/C Ratio"),
             "Cboe 무료 아카이브는 1995-09 ~ 2019-10-04. 이후 구간은 다른 데이터가 필요"),
    MacroVar("PCR_EQUITY", "Cboe 주식옵션 풋/콜 비율 (5일 반감기 평활)", "sentiment", "cboe:equity", "ewm_5",
             ("EquityPC", "PCUSEQTR"), "Cboe 무료 아카이브는 2003-10 ~ 2019-10-04"),
    MacroVar("PCR_INDEX", "Cboe 지수옵션 풋/콜 비율 (5일 반감기 평활)", "sentiment", "cboe:index", "ewm_5",
             ("IndexPC",), "Cboe 무료 아카이브는 2003-10 ~ 2019-10-04"),
    # 금리 · 신용
    MacroVar("US10Y", "미 국채 10년 금리 (%, 1개월 변화)", "rates", "fred:DGS10", "diff_21", ("UST10Y", "USGG10YR")),
    MacroVar("US2Y", "미 국채 2년 금리 (%, 1개월 변화)", "rates", "fred:DGS2", "diff_21", ("UST2Y", "USGG2YR")),
    MacroVar("T10Y2Y", "미 국채 10년 − 2년 금리차 (%p, 장단기 기울기)", "rates", "fred:T10Y2Y", "none",
             ("Term10Y2Y", "Slope10Y2Y")),
    MacroVar("T10Y3M", "미 국채 10년 − 3개월 금리차 (%p)", "rates", "fred:T10Y3M", "none", ("Term10Y3M",)),
    MacroVar("BREAKEVEN10Y", "10년 기대인플레이션 (BEI, %, 1개월 변화)", "rates", "fred:T10YIE", "diff_21",
             ("BEI10Y",), "2003-01 부터"),
    MacroVar("CREDIT", "Moody's Baa 회사채 − 10년 국채 금리차 (%p)", "credit", "fred:BAA10Y", "none",
             ("BaaSpread", "Baa10Y")),
    MacroVar("NFCI", "시카고 연준 금융여건지수 (주간, 0 위면 긴축)", "conditions", "fred:NFCI", "lag_1", (),
             "주간 (금요일 기준 · 다음 주 수요일 발표) 이라 1주 지연. 발표 후 수정되는 값"),
    # 원자재
    MacroVar("OIL", "Brent 원유 현물 (1개월 로그 변화율)", "commodity", "fred:DCOILBRENTEU", "logdiff_21",
             ("Brent", "CO1")),
    MacroVar("COPPER", "구리 선물 근월물 (1개월 로그 변화율)", "commodity", "yahoo:HG=F", "logdiff_21", ("HG1",)),
    # 환율
    MacroVar("USDJPY", "엔/달러 (1개월 로그 변화율, 안전자산 엔)", "fx", "fred:DEXJPUS", "logdiff_21", ()),
    MacroVar("EURUSD", "달러/유로 (1개월 로그 변화율)", "fx", "fred:DEXUSEU", "logdiff_21", (), "1999-01 부터"),
    MacroVar("USDKRW", "원/달러 (1개월 로그 변화율)", "fx", "fred:DEXKOUS", "logdiff_21", ()),
)}
MACRO_NAMES = tuple(CATALOG)


@dataclass(frozen=True)
class MacroSpec:
    var: MacroVar
    column: Optional[str] = None   # 입력 파일 열 (없으면 카탈로그 열 이름 후보로 찾음)
    transform: str = ""            # 비어 있으면 카탈로그 기본 변환

    @property
    def name(self) -> str:
        return self.var.name

    @property
    def effective_transform(self) -> str:
        return self.transform or self.var.transform

    @property
    def feature_name(self) -> str:
        t = self.effective_transform
        return self.name if t in ("none", "level") else f"{self.name}[{t}]"


def lookup(name: str) -> MacroVar:
    key = str(name).strip().upper().replace("-", "_")
    if key not in CATALOG:
        raise ValueError(f"알 수 없는 매크로 변수 '{name}' (가능: {', '.join(MACRO_NAMES)}). "
                         "카탈로그에 없는 변수는 --extra-features 파일:열:변환 으로 넣으세요")
    return CATALOG[key]


_SPEC_RE = re.compile(r"^(?P<name>[^=:]+)(?:=(?P<col>[^:]+))?(?::(?P<tr>.+))?$")


def parse_macro_spec(text: str) -> MacroSpec:
    """'NAME' · 'NAME:변환' · 'NAME=열' · 'NAME=열:변환' → ``MacroSpec`` (모듈 docstring)."""
    m = _SPEC_RE.match(str(text).strip())
    if not m:
        raise ValueError(f"잘못된 --macro 형식: {text!r} (NAME, NAME:변환, NAME=열, NAME=열:변환)")
    var = lookup(m.group("name"))
    transform = (m.group("tr") or "").strip()
    if transform and not is_valid_transform(transform):
        raise ValueError(f"--macro {text!r}: 알 수 없는 변환 '{transform}' "
                         "(none, log, diff_n, pct_n, logdiff_n, zscore_w, ewm_hl, lag_n, '+' 로 연결)")
    column = (m.group("col") or "").strip() or None
    return MacroSpec(var, column, transform)


def parse_macro_specs(specs: Sequence[str]) -> List[MacroSpec]:
    parsed = [parse_macro_spec(s) for s in specs]
    names = [p.feature_name for p in parsed]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"--macro 에 같은 피처가 두 번 있습니다: {dup}")
    return parsed


def find_macro_column(columns: Sequence, spec: MacroSpec) -> Optional[str]:
    """열 이름 찾기: 지정한 열(대소문자 · 기호 무시) 또는 카탈로그 후보와 정확히 일치하는 열 (부분 일치는 쓰지 않음)."""
    targets = (_norm(spec.column),) if spec.column else spec.var.column_aliases
    normed = {c: _norm(c) for c in columns}
    for t in targets:
        for c in columns:
            if normed[c] == t:
                return c
    return None


def load_macro_features(specs: Sequence[str], path: str, index: pd.DatetimeIndex, date_col: Optional[str] = None,
                        stale_days: int = STALE_DAYS) -> Optional[pd.DataFrame]:
    """--macro 변수를 path 파일에서 읽어 변환(원래 주기) → 거래일 forward-fill 정렬한 표 (열 = 피처 이름)."""
    if not specs:
        return None
    parsed = parse_macro_specs(specs)
    raw = read_table(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    cache = {path: raw}
    cols: Dict[str, pd.Series] = {}
    end = pd.Timestamp(index[-1])
    for spec in parsed:
        col = find_macro_column(raw.columns, spec)
        if col is None:
            want = spec.column or ", ".join(spec.var.column_aliases)
            raise KeyError(f"--macro {spec.name}: {path} 에서 열을 찾지 못했습니다 (후보: {want}). "
                           f"{spec.name}=열이름 으로 지정하세요. 열: {list(raw.columns)}")
        s = load_series(path, col, date_col=date_col, _cache=cache)
        if s.empty:
            raise ValueError(f"--macro {spec.name}: 열 '{col}' 에 값이 없습니다")
        last = s.index[-1]
        if (end - last).days > stale_days:
            raise ValueError(f"--macro {spec.name}: 마지막 관측 {last.date()} 이 데이터 끝 {end.date()} 보다 "
                             f"{(end - last).days}일 이릅니다 (그 뒤를 같은 값으로 채우게 됨). "
                             f"--end {last.date()} 로 표본을 줄이거나 최신 데이터를 쓰세요"
                             + (f" ({spec.var.note})" if spec.var.note else ""))
        if s.index[0] > index[0]:
            logger.warning("macro %s starts %s (after data start %s): earlier rows are dropped from the features",
                           spec.name, s.index[0].date(), index[0].date())
        cols[spec.feature_name] = align_to_index(apply_transform(s, spec.effective_transform), index)
        logger.info("macro feature %s (%s, column %s, %d obs %s ~ %s)", spec.feature_name, path, col, len(s),
                    s.index[0].date(), last.date())
    return pd.DataFrame(cols, index=index)


def merge_extra(*frames: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """--extra-features 표와 --macro 표를 열 방향으로 합친다 (피처 이름이 겹치면 오류)."""
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    names = [c for f in frames for c in f.columns]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"--extra-features 와 --macro 의 피처 이름이 겹칩니다: {dup}")
    return pd.concat(frames, axis=1)


def catalog_frame() -> pd.DataFrame:
    rows = [{"name": v.name, "category": v.category, "transform": v.transform, "source": v.source,
             "description": v.description, "note": v.note} for v in CATALOG.values()]
    return pd.DataFrame(rows).set_index("name")


def format_catalog() -> str:
    """--list-macro 출력."""
    lines = [f"{'name':14s}{'transform':14s}{'source':22s}description"]
    for v in CATALOG.values():
        lines.append(f"{v.name:14s}{v.transform:14s}{v.source:22s}{v.description}" + (f" — {v.note}" if v.note else ""))
    lines.append("")
    lines.append("형식: NAME | NAME:변환 | NAME=열 | NAME=열:변환  (예: --macro DXY VIX:log+zscore_252 PCR=PCR_BBG)")
    lines.append("데이터: python scripts/download_dual_regime_data.py --macro-only --macro DXY,VIX,PCR --macro-out macro.csv")
    return "\n".join(lines)
