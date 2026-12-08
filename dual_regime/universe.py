"""자산 유니버스 (논문 Exhibit 1 · 21) 와 입력 로드.

10개 위험자산 + 무위험자산(RiskFree) 을 한 파일(넓은 표)로 받는다::

    date, LargeCap, MidCap, SmallCap, EAFE, Treasury, HighYield, Corporate, REIT, Commodity, Gold, RiskFree

- 위험자산 열은 총수익 지수(또는 수정 종가) 수준값이다 (``asset_values="return"`` 이면 일간 단순수익률).
  열 이름은 자산 이름 대신 Bloomberg 티커(SPTR, LUACTRUU, ...)나 ETF 티커(IVV, SPBO, ...)여도 자동 인식한다.
- RiskFree 는 미국 3개월 T-bill 수익률 (FRED DTB3, 연율 %) 이다. ``rf_unit`` 으로 단위를 바꿀 수 있다.
- 거래일은 글로벌 국면 대리 자산(LargeCap = S&P 500)의 날짜를 쓰고, 다른 자산의 빈 날(예: 런던 금 가격의 영국 휴일)은
  직전 값으로 채운다 (그날 수익률 0). 모든 자산 · RiskFree 가 시작된 날 이후만 쓴다.

``Universe.asset_frame(name)`` 은 ``regime_jm.data_io.prepare_inputs`` 와 같은 열(close, asset_ret, rf, rf_ret, ret) 을
돌려주므로 단일 자산 RegimeMamba 파이프라인(``rolling`` · ``dynamic``) 을 그대로 쓸 수 있다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from regime_jm.data_io import (DATE_ALIASES, RF_ALIASES, _norm, _resolve_column, align_to_index, find_column,
                               load_series, parse_dates, parse_extra_spec, read_table, rf_to_daily, to_numeric)
from regime_jm.features import apply_transform

logger = logging.getLogger(__name__)

RISK_FREE = "RiskFree"
GLOBAL_ASSET = "LargeCap"


@dataclass(frozen=True)
class AssetInfo:
    name: str
    category: str     # Exhibit 1 의 분류
    role: str         # 관찰 절의 역할: growth | income | inflation-hedge | safe-haven
    index_name: str   # Exhibit 21 의 지수 (Bloomberg 티커)
    bloomberg: str
    etf: str
    aliases: tuple = ()


UNIVERSE: Dict[str, AssetInfo] = {a.name: a for a in (
    AssetInfo("LargeCap", "US Equity", "growth", "S&P 500 Total Return Index", "SPTR", "IVV",
              ("SP500", "S&P500", "SPX", "SPY")),
    AssetInfo("MidCap", "US Equity", "growth", "S&P MidCap 400 Total Return Index", "SPTRMDCP", "IJH", ("SP400",)),
    AssetInfo("SmallCap", "US Equity", "growth", "Russell 2000 Total Return Index", "RU20INTR", "IWM",
              ("Russell2000", "R2000")),
    AssetInfo("EAFE", "International Equity", "growth", "MSCI EAFE Net Total Return USD Index", "NDDUEAFE", "EFA",
              ("MSCIEAFE",)),
    AssetInfo("Treasury", "US Bonds", "safe-haven", "Bloomberg US Long Treasury Total Return Index", "LUTLTRUU",
              "SPTL", ("LongTreasury", "UST")),
    AssetInfo("HighYield", "US Bonds", "income", "iBoxx USD Liquid High Yield Total Return Index", "IBOXHY", "HYG",
              ("HY",)),
    AssetInfo("Corporate", "US Bonds", "income", "Bloomberg US Corporate Total Return Index", "LUACTRUU", "SPBO",
              ("IG", "CorporateBond")),
    AssetInfo("REIT", "US Real Estate", "growth", "Dow Jones US Real Estate Total Return Index", "DJUSRET", "IYR",
              ("RealEstate",)),
    AssetInfo("Commodity", "Commodity", "inflation-hedge", "DBIQ Optimum Yield Diversified Commodity Index ER",
              "DBLCDBCE", "DBC", ("Commodities",)),
    AssetInfo("Gold", "Commodity", "inflation-hedge", "LBMA Gold Price PM USD", "GOLDLNPM", "GLD", ("XAU",)),
)}
ASSETS = tuple(UNIVERSE)                                 # 위험자산 10개 (Exhibit 1 순서)
RF_INFO = AssetInfo(RISK_FREE, "Risk-Free", "safe-haven", "U.S. 3-Month Treasury Yield (FRED)", "DTB3", "-",
                    ("rf", "TBill3M", "TBill"))


def asset_aliases(name: str) -> tuple:
    """열 자동 인식에 쓸 이름 후보 (정규화 전): 자산 이름 → Bloomberg 티커 → ETF 티커 → 기타 별칭."""
    info = RF_INFO if name == RISK_FREE else UNIVERSE.get(name)
    if info is None:
        return (name,)
    return (info.name, info.bloomberg, info.etf) + tuple(info.aliases)


@dataclass
class Universe:
    """정렬된 유니버스.

    prices   날짜 × 위험자산 수준값 (글로벌 자산 거래일, 빈 날은 직전 값)
    rf       원본 무위험금리 (입력 단위)
    returns  날짜 × (위험자산 + RiskFree) 일간 단순수익률. RiskFree 는 t-1 일에 적용되던 일간 금리 (``rf_ret``)
    """
    prices: pd.DataFrame
    rf: pd.Series
    returns: pd.DataFrame
    rf_unit: str = "annual_pct"

    @property
    def assets(self) -> tuple:
        return tuple(self.prices.columns)

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.returns.index

    def asset_frame(self, name: str) -> pd.DataFrame:
        """단일 자산 입력 (``prepare_inputs`` 와 같은 열): close, asset_ret, rf, rf_ret, ret (= asset_ret - rf_ret)."""
        if name not in self.prices.columns:
            raise KeyError(f"자산 '{name}' 이 유니버스에 없습니다: {list(self.prices.columns)}")
        out = pd.DataFrame(index=self.index)
        out["close"] = self.prices[name].reindex(self.index)
        out["asset_ret"] = self.returns[name]
        out["rf"] = self.rf.reindex(self.index)
        out["rf_ret"] = self.returns[RISK_FREE]
        out["ret"] = out["asset_ret"] - out["rf_ret"]
        out.index.name = "date"
        return out


def _resolve_asset_column(raw: pd.DataFrame, name: str, requested: Optional[str], exclude: Iterable) -> str:
    if requested:
        return _resolve_column(raw, requested, (), (), f"{name}")
    col = find_column(raw.columns, tuple(_norm(a) for a in asset_aliases(name)), exclude)
    if col is None:
        raise KeyError(f"자산 '{name}' 열을 찾지 못했습니다 (후보: {', '.join(asset_aliases(name))}). "
                       f"--asset-col {name}=열이름 으로 지정하세요. 열: {list(raw.columns)}")
    return col


def load_universe(path: str, *, assets: Sequence[str] = ASSETS, global_asset: str = GLOBAL_ASSET,
                  date_col: Optional[str] = None, columns: Optional[Mapping[str, str]] = None,
                  rf_col: Optional[str] = None, rf_unit: str = "annual_pct", rf_const: Optional[float] = None,
                  asset_values: str = "level", start=None, end=None) -> Universe:
    """넓은 표 파일 → ``Universe`` (모듈 docstring 참고).

    Args:
        columns: {자산 이름: 열 이름} 직접 지정 (없으면 자산 이름 · Bloomberg · ETF 티커로 자동 인식)
        rf_col: 무위험금리 열 (없으면 RiskFree · DTB3 · rf 등 자동 인식)
        rf_const: 파일 대신 쓸 상수 무위험금리 (rf_unit 단위)
        asset_values: level (지수 · 가격 수준) | return (일간 단순수익률)
    """
    if asset_values not in ("level", "return"):
        raise ValueError("asset_values 는 level 또는 return 이어야 합니다")
    if global_asset not in assets:
        raise ValueError(f"글로벌 국면 자산 {global_asset} 이 자산 목록 {list(assets)} 에 없습니다")
    columns = dict(columns or {})
    unknown = set(columns) - set(assets) - {RISK_FREE}
    if unknown:
        raise KeyError(f"--asset-col 의 자산 {sorted(unknown)} 이 자산 목록에 없습니다: {list(assets)}")
    raw = read_table(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    dcol = _resolve_column(raw, date_col, DATE_ALIASES, (), "날짜") or raw.columns[0]
    used = [dcol]
    cols: Dict[str, str] = {}
    for name in assets:
        cols[name] = _resolve_asset_column(raw, name, columns.get(name), used)
        used.append(cols[name])
    rcol = None
    if rf_const is None:
        requested = rf_col or columns.get(RISK_FREE)
        rcol = (_resolve_column(raw, requested, (), (), "무위험금리") if requested else
                find_column(raw.columns, tuple(_norm(a) for a in asset_aliases(RISK_FREE)) + RF_ALIASES, used))
        if rcol is None:
            raise KeyError(f"무위험금리(RiskFree) 열을 찾지 못했습니다. --rf-col 로 지정하거나 --rf-const 를 주세요. "
                           f"열: {list(raw.columns)}")

    dates = parse_dates(raw[dcol])
    frame = pd.DataFrame({name: to_numeric(raw[c]).to_numpy() for name, c in cols.items()}, index=dates)
    frame[RISK_FREE] = float(rf_const) if rcol is None else to_numeric(raw[rcol]).to_numpy()
    frame = frame[frame.index.notna()].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    logger.info("universe %s: %s", path, ", ".join(f"{k}={v}" for k, v in {**cols, RISK_FREE: rcol}.items()))

    # 거래일 = 글로벌 자산이 있는 날. 나머지 자산 · 금리는 직전 값 (수익률이면 0) 으로 채운다
    frame = frame[frame[global_asset].notna()]
    if asset_values == "level":
        bad = [a for a in assets if (frame[a] <= 0).any()]
        if bad:
            raise ValueError(f"수준값이 0 이하인 자산이 있습니다: {bad} (수익률이면 --asset-values return)")
    first = {c: frame[c].first_valid_index() for c in frame.columns}
    missing = [c for c, d in first.items() if d is None]
    if missing:
        raise ValueError(f"값이 하나도 없는 열: {missing}")
    common = max(first.values())
    late = {c: d.date().isoformat() for c, d in first.items() if d > frame.index[0]}
    if late:
        logger.warning("시작이 늦은 열 %s → 공통 시작일 %s 부터 사용", late, common.date())
    frame = frame.loc[common:]
    n_gap = {c: int(frame[c].isna().sum()) for c in frame.columns if frame[c].isna().any()}
    if n_gap:
        logger.info("글로벌 자산 거래일 중 값이 빈 날 (직전 값으로 채움): %s", n_gap)
    if start is not None:
        frame = frame[frame.index >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame.index <= pd.Timestamp(end)]
    if len(frame) < 3:
        raise ValueError("유효한 데이터 행이 부족합니다")

    rf = frame[RISK_FREE].ffill()
    if asset_values == "level":
        prices = frame[list(assets)].ffill()
        asset_ret = prices.pct_change()
    else:
        asset_ret = frame[list(assets)].fillna(0.0)
        asset_ret.iloc[0] = np.nan
        prices = (1.0 + asset_ret.fillna(0.0)).cumprod()
    rf_daily = rf_to_daily(rf, rf_unit)
    returns = asset_ret.copy()
    returns[RISK_FREE] = rf_daily.shift(1).fillna(rf_daily)  # t 일 현금 수익률 = t-1 일 금리
    returns = returns.iloc[1:]
    returns.index.name = prices.index.name = "date"
    return Universe(prices=prices, rf=rf, returns=returns, rf_unit=rf_unit)


def load_extra_features(specs: Sequence[str], main_path: str, index: pd.DatetimeIndex) -> Optional[pd.DataFrame]:
    """(선택) ``파일:열:변환`` 사용자 변수 (예: 논문 comprehensive 세트의 VIX · 금리차) → 거래일에 forward-fill 정렬.

    ``run_pipeline.load_extra_features`` 와 같고, 파일을 생략하면 유니버스 파일의 열을 쓴다.
    """
    if not specs:
        return None
    cache: Dict[str, pd.DataFrame] = {}
    cols: Dict[str, pd.Series] = {}
    for raw in specs:
        spec = parse_extra_spec(raw)
        s = load_series(spec.file or main_path, spec.column, _cache=cache)
        if spec.name in cols:
            raise ValueError(f"사용자 변수 이름 '{spec.name}' 이 중복됩니다")
        cols[spec.name] = align_to_index(apply_transform(s, spec.transform), index)
        logger.info("extra feature %s (%d obs)", spec.name, len(s))
    return pd.DataFrame(cols, index=index)
