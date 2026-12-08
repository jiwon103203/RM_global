"""dual-regime 파이프라인 테스트 (run_dual_regime.py, dual_regime/).

인과성(미래 정보 미사용), 논문 식(9-12) 의 자산 선택, 다중 자산 백테스트 계산, 입력 로드와 CLI 를 검증한다.
mamba-ssm 은 CUDA 전용이므로 Mamba 경로는 같은 인터페이스의 작은 GRU 백본으로 CPU 에서 돌린다.

    pytest tests/test_dual_regime.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_dual_regime  # noqa: E402
from dual_regime.config import DualRegimeConfig  # noqa: E402
from dual_regime.forecast import combine_seeds, forecast_asset  # noqa: E402
from dual_regime.metrics import absolute_metrics, capture_ratios, drawdown, forecast_accuracy  # noqa: E402
from dual_regime.portfolio import (BMDA_BMGA, BMDA_SP500, BUY_HOLD, RF_SP500, backtest_weights,  # noqa: E402
                                   strategy_weights)
from dual_regime.selection import build_asset_sets, joint_smoothed_prob  # noqa: E402
from dual_regime.universe import ASSETS, RISK_FREE, load_universe  # noqa: E402
from regime_jm import mamba_encoder  # noqa: E402
from regime_jm.config import PipelineConfig  # noqa: E402
from regime_jm.dynamic import DynamicTuner  # noqa: E402
from regime_jm.features import build_features  # noqa: E402
from regime_jm.rolling import run_rolling_jm, switching_regimes  # noqa: E402

SMALL_ASSETS = ("LargeCap", "EAFE", "Treasury", "Gold")
# 작은 유니버스 · 짧은 창 (반기 재추정 3번 정도)
FAST_ARGS = ["--assets", ",".join(SMALL_ASSETS), "--encoder", "none", "--discrete", "--n-init", "2",
             "--train-window", "400", "--valid-train-window", "300", "--valid-months", "6", "--min-train", "250",
             "--refit-months", "1,7", "--oos-start", "2014-01-01", "--jump-penalties", "10,100",
             "--growth-basket", "LargeCap,EAFE", "--defensive-basket", "Treasury,Gold,RiskFree",
             "--benchmark-weights", "LargeCap=0.5", "EAFE=0.25", "Treasury=0.25", "--tc-grid", "0,10",
             "--split-date", "2015-01-01", "--no-plots", "-q"]


def simulate_universe(n=1300, seed=0, start="2010-01-04", assets=ASSETS):
    """글로벌 2-상태 마르코프 국면을 따르는 자산 수준값 + RiskFree (연율 %)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    g = np.zeros(n, dtype=int)
    for t in range(1, n):
        g[t] = g[t - 1] if rng.random() < (0.995 if g[t - 1] == 0 else 0.98) else 1 - g[t - 1]
    bull = g == 0
    df = pd.DataFrame(index=idx)
    for j, a in enumerate(assets):
        defensive = a in ("Treasury", "Gold", "Corporate")
        mu = np.where(bull, -1e-4 if defensive else 6e-4, 5e-4 if defensive else -1.5e-3)
        vol = np.where(bull, 0.006 if defensive else 0.009, 0.008 if defensive else 0.022)
        df[a] = 100 * np.cumprod(1 + mu + vol * rng.standard_normal(n))
    df[RISK_FREE] = 2.0 + 0.5 * np.sin(np.arange(n) / 300)
    df.index.name = "date"
    return df


@pytest.fixture
def universe_csv(tmp_path):
    path = tmp_path / "universe.csv"
    simulate_universe(assets=SMALL_ASSETS).to_csv(path)
    return str(path)


# ---------------------------------------------------------------------------
# 피처 · 전환 기준 · 평활 · 자산 집합
# ---------------------------------------------------------------------------

def test_minimalist_features_are_the_papers_twelve_and_causal():
    ret = pd.Series(np.random.default_rng(0).normal(0, 0.01, 600), index=pd.bdate_range("2015-01-01", periods=600))
    X = build_features(ret, "minimalist", warmup=63)
    assert list(X.columns) == [f"{f}_{h}" for f in ("ret", "DD-log", "sortino") for h in (1, 5, 10, 21)]
    ret2 = ret.copy()
    ret2.iloc[400:] = -0.05
    X2 = build_features(ret2, "minimalist", warmup=63)
    cut = X.index.get_loc(ret.index[399])
    pd.testing.assert_frame_equal(X.iloc[:cut + 1], X2.iloc[:cut + 1])
    assert not np.allclose(X.iloc[cut + 1:], X2.iloc[cut + 1:])


def test_switching_threshold():
    P = np.array([[0.9, 0.1], [0.4, 0.6], [0.25, 0.75], [0.6, 0.4], [0.35, 0.65], [0.2, 0.8], [0.75, 0.25]])
    np.testing.assert_array_equal(switching_regimes(P), [0, 1, 1, 0, 1, 1, 0])
    # 다른 국면 확률이 0.7 을 넘을 때만 전환
    np.testing.assert_array_equal(switching_regimes(P, 0.7), [0, 0, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(switching_regimes(P[1:], 0.7), [1, 1, 1, 1, 1, 0])  # 첫 행은 argmax


def test_joint_smoothed_prob_matches_formula():
    rng = np.random.default_rng(3)
    n, window = 200, 21
    idx = pd.bdate_range("2020-01-01", periods=n)
    g = pd.Series(rng.random(n) < 0.7, index=idx)
    a = pd.Series(rng.random(n) < 0.6, index=idx)
    p = pd.Series(rng.random(n), index=idx)
    got = joint_smoothed_prob(g, a, p, window)
    alpha = 2.0 / (window + 1.0)
    for t in (0, 5, 20, 21, 150, n - 1):
        ks = [k for k in range(window) if t - k >= 0 and g.iloc[t - k] == g.iloc[t] and a.iloc[t - k] == a.iloc[t]]
        w = np.array([(1 - alpha) ** k for k in ks])
        expect = (w * np.array([p.iloc[t - k] for k in ks])).sum() / w.sum()
        assert got.iloc[t] == pytest.approx(expect)
    pd.testing.assert_series_equal(joint_smoothed_prob(g, a, p, 0), p)
    # 인과성: t 이후 값이 바뀌어도 t 까지의 평활 확률은 그대로
    p2 = p.copy()
    p2.iloc[120:] = 0.0
    pd.testing.assert_series_equal(joint_smoothed_prob(g, a, p2, window).iloc[:120], got.iloc[:120])


def _table(regime, prob_bull, idx):
    return pd.DataFrame({"regime": regime, "prob_0": prob_bull, "prob_1": 1 - np.asarray(prob_bull)}, index=idx)


def test_asset_sets_follow_equations_9_and_10():
    idx = pd.bdate_range("2021-01-01", periods=6)
    glob = _table([0, 0, 1, 1, 1, 0], [0.9, 0.9, 0.1, 0.1, 0.1, 0.9], idx)
    assets = {
        "Treasury": _table([1, 0, 0, 0, 1, 0], [0.2, 0.9, 0.95, 0.9, 0.2, 0.8], idx),
        "Gold": _table([0, 0, 0, 0, 0, 0], [0.9, 0.9, 0.65, 0.68, 0.9, 0.9], idx),  # bull 이지만 p̃ ≤ 0.7 인 날
    }
    sets = build_asset_sets(glob, assets, global_asset="LargeCap", threshold=0.7, window=0)
    bear = ~sets.global_bull
    assert list(sets.bmda.columns) == ["LargeCap", "Treasury", "Gold", RISK_FREE]
    # RiskFree 는 글로벌 bear 일마다 BMDA, LargeCap 은 글로벌 bull 일마다 BMGA
    assert (sets.bmda[RISK_FREE] == bear).all() and (sets.bmga["LargeCap"] == sets.global_bull).all()
    assert not sets.bmda["LargeCap"].any() and not sets.bmga[RISK_FREE].any()
    assert list(sets.bmda["Treasury"]) == [False, False, True, True, False, False]
    assert list(sets.bmga["Treasury"]) == [False, True, False, False, False, True]
    assert list(sets.bmda["Gold"]) == [False, False, False, False, True, False]
    assert sets.members("bmda").iloc[2] == "Treasury,RiskFree" and sets.members("bmga").iloc[2] == ""
    # 평활: 결합 국면이 같은 과거 날의 확률이 섞인다 (Gold 2·3·4 일: 글로벌 bear & Gold bull)
    s = build_asset_sets(glob, assets, global_asset="LargeCap", threshold=0.7, window=63)
    assert s.smoothed["Gold"].iloc[4] > 0.7 and s.smoothed["Gold"].iloc[3] < 0.7


# ---------------------------------------------------------------------------
# 백테스트 · 지표
# ---------------------------------------------------------------------------

def test_backtest_drift_turnover_and_cost():
    idx = pd.bdate_range("2022-01-03", periods=4)
    R = pd.DataFrame({"A": [0.0, 0.10, -0.05, 0.02], RISK_FREE: [0.0, 0.0, 0.0, 0.0]}, index=idx)
    W = pd.DataFrame({"A": [0.5, 0.5, 1.0, 1.0], RISK_FREE: [0.5, 0.5, 0.0, 0.0]}, index=idx)
    bt = backtest_weights(W, R, delay=1, cost=0.001)
    assert list(bt.index) == list(idx[1:])  # 신호 다음 날부터
    # day1: w=(.5,.5), 첫날 비용 없음, ret=.05
    assert bt["turnover"].iloc[0] == 0 and bt["ret"].iloc[0] == pytest.approx(0.05)
    # day2: 표류 w̃ = (.55, .5)/1.05, 목표 (.5, .5) → turnover = 2 * |.5 - .55/1.05|
    pre = np.array([0.55, 0.5]) / 1.05
    to = np.abs(np.array([0.5, 0.5]) - pre).sum()
    assert bt["turnover"].iloc[1] == pytest.approx(to)
    assert bt["ret"].iloc[1] == pytest.approx(0.5 * -0.05 - 0.001 * to)
    # day3: (.5,.5) 에서 -5% 표류 후 (1, 0) 으로
    pre = np.array([0.5 * 0.95, 0.5]) / (1 - 0.025)
    assert bt["turnover"].iloc[2] == pytest.approx(np.abs(np.array([1.0, 0.0]) - pre).sum())
    # Buy-and-Hold 는 turnover 0
    hold = backtest_weights(W.assign(A=1.0, **{RISK_FREE: 0.0}), R)
    assert (hold["turnover"] == 0).all() and np.allclose(hold["ret"], R["A"].iloc[1:])
    with pytest.raises(ValueError, match="look-ahead"):
        backtest_weights(W, R, delay=0)


def test_backtest_is_causal():
    """적용일 t 의 비중은 t-1 신호까지만 쓴다: t 이후 신호가 바뀌어도 t 까지의 수익률은 그대로."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2022-01-03", periods=60)
    R = pd.DataFrame({"A": rng.normal(0, 0.01, 60), "B": rng.normal(0, 0.01, 60), RISK_FREE: 1e-4}, index=idx)
    W = pd.DataFrame({"A": rng.random(60)}, index=idx)
    W["B"] = 1 - W["A"]
    W[RISK_FREE] = 0.0
    bt = backtest_weights(W, R)
    W2 = W.copy()
    W2.iloc[40:] = [0.0, 0.0, 1.0]
    bt2 = backtest_weights(W2, R)
    pd.testing.assert_series_equal(bt["ret"].iloc[:40], bt2["ret"].iloc[:40])  # 적용일 1..40 = 신호 0..39
    assert not np.allclose(bt["ret"].iloc[40:], bt2["ret"].iloc[40:])


def test_metrics():
    idx = pd.bdate_range("2020-01-01", periods=300)
    r = pd.Series(np.random.default_rng(0).normal(5e-4, 0.01, 300), index=idx)
    rf = pd.Series(1e-4, index=idx)
    m = absolute_metrics(r, rf, pd.Series(0.1, index=idx))
    assert m["sharpe"] == pytest.approx(m["excess_return"] / m["excess_vol"])
    assert m["excess_return"] == pytest.approx((r - rf).mean() * 252)
    assert m["max_drawdown"] == pytest.approx(drawdown(r).min()) and m["turnover"] == pytest.approx(0.1)
    assert m["calmar"] == pytest.approx(m["cagr"] / abs(m["max_drawdown"]))
    # 월초 하루만 수익이 나는 기준 · 그 절반인 포트폴리오 → 월수익률도 정확히 절반: UCR = DCR = 0.5
    first = ~idx.to_period("M").duplicated()
    sign = np.where(np.arange(len(idx)) // 21 % 3 == 0, -1.0, 1.0)
    bench = pd.Series(np.where(first, 0.02 * sign, 0.0), index=idx)
    cr = capture_ratios(0.5 * bench, bench)
    assert cr["ucr"] == pytest.approx(0.5) and cr["dcr"] == pytest.approx(0.5)


def test_strategy_weights():
    idx = pd.bdate_range("2021-01-01", periods=3)
    glob = _table([0, 1, 1], [0.9, 0.1, 0.1], idx)
    assets = {"Treasury": _table([0, 0, 1], [0.9, 0.9, 0.1], idx), "Gold": _table([0, 1, 1], [0.9, 0.1, 0.1], idx)}
    sets = build_asset_sets(glob, assets, global_asset="LargeCap", window=0)
    cols = ["LargeCap", "Treasury", "Gold", RISK_FREE]
    w = strategy_weights(sets, cols, global_asset="LargeCap", growth_basket=("LargeCap",),
                         defensive_basket=("Treasury", RISK_FREE), benchmark={"LargeCap": 0.75, "Treasury": 0.25})
    for name, table in w.items():
        np.testing.assert_allclose(table.sum(axis=1), 1.0, err_msg=name)
    assert list(w[RF_SP500].iloc[1]) == [0, 0, 0, 1] and list(w[BUY_HOLD]["LargeCap"]) == [1, 1, 1]
    # bull 일 BMGA = LargeCap + Treasury + Gold (모두 bull) / bear 일 BMDA = Treasury + RiskFree → RiskFree
    np.testing.assert_allclose(w[BMDA_BMGA].iloc[0], [1 / 3, 1 / 3, 1 / 3, 0])
    np.testing.assert_allclose(w[BMDA_BMGA].iloc[1], [0, 0.5, 0, 0.5])
    np.testing.assert_allclose(w[BMDA_BMGA].iloc[2], [0, 0, 0, 1])
    np.testing.assert_allclose(w[BMDA_SP500].iloc[0], [1, 0, 0, 0])
    np.testing.assert_allclose(w[BMDA_SP500].iloc[1], [0, 0.5, 0, 0.5])


# ---------------------------------------------------------------------------
# 입력 · 설정
# ---------------------------------------------------------------------------

def test_load_universe_aliases_gaps_and_rf(tmp_path):
    df = simulate_universe(n=50)
    tickers = {"LargeCap": "SPTR", "MidCap": "IJH", "SmallCap": "RU20INTR", "EAFE": "EFA", "Treasury": "LUTLTRUU",
               "HighYield": "HYG", "Corporate": "LUACTRUU", "REIT": "IYR", "Commodity": "DBC", "Gold": "GLD",
               RISK_FREE: "DTB3"}
    raw = df.rename(columns=tickers)
    raw.loc[raw.index[10], "GLD"] = np.nan        # 금 휴일 → 직전 값 (수익률 0)
    raw.loc[raw.index[:3], "HYG"] = np.nan        # 늦게 시작 → 공통 시작일부터
    path = tmp_path / "u.csv"
    raw.to_csv(path)
    u = load_universe(str(path))
    assert u.assets == ASSETS and u.index[0] == df.index[3 + 1]
    assert u.returns.loc[df.index[10], "Gold"] == 0.0
    rf_daily = df[RISK_FREE] / 100 / 252
    assert u.returns.loc[df.index[20], RISK_FREE] == pytest.approx(rf_daily.iloc[19])  # t 일 = t-1 일 금리
    f = u.asset_frame("Treasury")
    assert list(f.columns) == ["close", "asset_ret", "rf", "rf_ret", "ret"]
    np.testing.assert_allclose(f["ret"], f["asset_ret"] - f["rf_ret"])
    u2 = load_universe(str(path), assets=("LargeCap", "Gold"), columns={"Gold": "GLD"})
    assert u2.assets == ("LargeCap", "Gold") and u2.index[0] == df.index[1]
    with pytest.raises(KeyError, match="--asset-col"):
        load_universe(str(path), assets=("LargeCap", "Bitcoin"))


def test_config_defaults_and_asset_config():
    cfg = DualRegimeConfig(input="u.csv")
    assert cfg.feature_set == "minimalist" and cfg.encoder == "mamba" and cfg.refit_months == (1, 4, 7, 10)
    assert cfg.train_window == 2520 and cfg.dynamic_train_window == 2016 and cfg.dynamic_valid_months == 24
    assert cfg.dynamic_jump_penalty == tuple(float(v) for v in range(10, 101, 10))
    assert cfg.switch_threshold == 0.7 and cfg.selection_threshold == 0.7 and cfg.smoothing_window == 63
    assert cfg.risky_assets == ASSETS[1:] and cfg.cost_bps == 10
    acfg = DualRegimeConfig(input="u.csv", encoder="none").asset_config("Gold", seed=3)
    assert type(acfg) is PipelineConfig and acfg.seed == 3 and acfg.dynamic and acfg.switch_threshold == 0.7
    fixed = DualRegimeConfig(input="u.csv", encoder="none", dynamic_jump_penalty=(30.0,)).asset_config("Gold")
    assert not fixed.dynamic and fixed.jump_penalty == 30.0
    off = DualRegimeConfig(input="u.csv", encoder="none", dynamic=False, jump_penalty=20).asset_config("Gold")
    assert not off.dynamic and off.jump_penalty == 20 and off.dynamic_jump_penalty == ()
    with pytest.raises(ValueError, match="benchmark_weights"):
        DualRegimeConfig(input="u.csv", encoder="none", benchmark_weights=(("LargeCap", 0.5),)).validate()
    with pytest.raises(ValueError, match="growth_basket"):
        DualRegimeConfig(input="u.csv", encoder="none", growth_basket=("Bitcoin",)).validate()
    with pytest.raises(ValueError, match="delay"):
        DualRegimeConfig(input="u.csv", encoder="none", delay=0).validate()


# ---------------------------------------------------------------------------
# 롤링 · 검증 (regime_jm 확장)
# ---------------------------------------------------------------------------

def _asset_inputs():
    df = simulate_universe(n=1100, assets=("LargeCap",))
    ret = df["LargeCap"].pct_change().iloc[1:]
    rf = (df[RISK_FREE] / 100 / 252).shift(1).iloc[1:]
    return pd.DataFrame({"close": df["LargeCap"].iloc[1:], "asset_ret": ret, "rf": df[RISK_FREE].iloc[1:],
                         "rf_ret": rf, "ret": ret - rf})


def test_tuner_uses_valid_train_window_and_switch_threshold():
    data = _asset_inputs()
    X = build_features(data["ret"], "minimalist", warmup=63)
    y = data["ret"].reindex(X.index)
    cfg = PipelineConfig(input="d.csv", model="jm", cont=True, n_init=2, train_window=500, min_train=250,
                         dynamic=True, dynamic_jump_penalty=(10.0, 100.0), dynamic_valid_months=6,
                         dynamic_train_window=300, switch_threshold=0.7).validate()
    tuner = DynamicTuner(cfg, data)
    res = run_rolling_jm(X, y, model="jm", cont=True, n_init=2, train_window=500, min_train=250,
                         refit_months=(1, 7), start="2013-01-01", tuner=tuner, reference_labels=True)
    hist = tuner.history_frame()
    assert (hist["n_valid_train"] == 300).all()  # 검증용 학습창 8년 ↔ 본 학습창 10년 분리
    assert (res.params.groupby("refit_date")["n_train"].first() == 500).all()
    valid = tuner.valid_regimes_frame()
    for d, grp in valid.groupby("refit_date"):
        expect = switching_regimes(grp[["prob_0", "prob_1"]].to_numpy(), 0.7)
        np.testing.assert_array_equal(grp["regime"].to_numpy(), expect)
    assert set(res.regimes["ref_regime"].unique()) <= {0, 1}
    with pytest.raises(ValueError, match="switch_threshold"):
        PipelineConfig(input="d.csv", switch_threshold=1.5).validate()


def test_forecast_asset_is_causal():
    """Step 1-2: t 일 신호(국면 · 확률)는 t 일 이후 수익률이 바뀌어도 그대로 (사후 기준 국면 ref_regime 은 예외)."""
    cfg = DualRegimeConfig(input="u.csv", assets=("LargeCap",), encoder="none", cont=False, n_init=2,
                           train_window=400, dynamic_train_window=300, dynamic_valid_months=6, min_train=250,
                           refit_months=(1, 7), oos_start="2013-01-01", dynamic_jump_penalty=(10.0, 100.0),
                           growth_basket=("LargeCap",), defensive_basket=(RISK_FREE,),
                           benchmark_weights=(("LargeCap", 1.0),)).validate()
    data = _asset_inputs()
    a = forecast_asset(cfg, "LargeCap", data, seed=0)["regimes"]
    cut = a.index[len(a) // 2]
    data2 = data.copy()
    data2.loc[data2.index > cut, ["asset_ret", "ret"]] *= -3
    b = forecast_asset(cfg, "LargeCap", data2, seed=0)["regimes"]
    cols = ["regime", "prob_0", "prob_1", "refit_date"]
    pd.testing.assert_frame_equal(a.loc[:cut, cols], b.loc[:cut, cols])
    assert not a.loc[a.index > cut, "prob_0"].equals(b.loc[b.index > cut, "prob_0"])


def test_combine_seeds_and_accuracy():
    idx = pd.bdate_range("2020-01-01", periods=5)
    t0 = pd.DataFrame({"prob_0": [0.9, 0.4, 0.2, 0.2, 0.9], "prob_1": [0.1, 0.6, 0.8, 0.8, 0.1],
                       "refit_date": idx[0], "ref_regime": [0, 1, 1, 1, 0]}, index=idx)
    t1 = t0.assign(prob_0=[0.9, 0.24, 0.44, 0.6, 0.9], prob_1=[0.1, 0.76, 0.56, 0.4, 0.1], ref_regime=[0, 1, 1, 0, 0])
    c = combine_seeds({0: t0, 1: t1}, 0.7)
    np.testing.assert_allclose(c["prob_1"], [0.1, 0.68, 0.68, 0.6, 0.1])
    assert list(c["regime"]) == [0, 0, 0, 0, 0]  # 평균 bear 확률 0.68 은 기준 0.7 을 넘지 않음
    assert list(combine_seeds({0: t0, 1: t1}, None)["regime"]) == [0, 1, 1, 1, 0]
    assert list(c["ref_regime"]) == [0, 1, 1, 0, 0] and "agreement" in c.columns  # 동률이면 bull
    # t 일 예측 ↔ t+1 일 기준: 예측 [1, 0, 0, 0] vs 기준 [1, 1, 0, 0]
    acc = forecast_accuracy(c.assign(regime=[1, 0, 0, 0, 0]), delay=1)
    assert acc["n"] == 4 and acc["accuracy"] == pytest.approx(0.75) and acc["recall"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_end_to_end(universe_csv, tmp_path):
    out = tmp_path / "out"
    assert run_dual_regime.main([universe_csv, "--out", str(out)] + FAST_ARGS) == 0
    for name in ("performance.csv", "performance_by_regime.csv", "active_performance.csv", "tc_sensitivity.csv",
                 "global_transition.csv", "returns_by_global_regime.csv", "returns_by_asset_regime.csv",
                 "forecast_accuracy.csv", "asset_switching.csv", "jump_penalties.csv", "asset_sets.csv",
                 "set_frequency.csv", "regime_forecasts.csv", "strategy_returns.csv", "current_state.json",
                 "run_config.json", "assets/LargeCap/regimes.csv", "assets/Gold/dynamic_tuning.csv",
                 "strategies/0_1_BMDA-BMGA.csv"):
        assert (out / name).exists(), name
    perf = pd.read_csv(out / "performance.csv", index_col=0)
    assert list(perf.index) == [BMDA_BMGA, BMDA_SP500, "0/1 Fixed Basket", "0/1 Treasury-SP500", "0/1 Gold-SP500",
                                RF_SP500, BUY_HOLD, "75/25 Benchmark"]
    assert perf.loc[BUY_HOLD, "turnover"] == 0
    sets = pd.read_csv(out / "asset_sets.csv", index_col=0, parse_dates=True)
    bear = sets["global_bull"] == 0
    assert (sets.loc[bear, f"bmda_{RISK_FREE}"] == 1).all() and (sets.loc[~bear, "bmga_LargeCap"] == 1).all()
    lam = pd.read_csv(out / "jump_penalties.csv", index_col=0)
    assert set(lam.stack().unique()) <= {10.0, 100.0} and list(lam.columns) == list(SMALL_ASSETS)
    state = json.load(open(out / "current_state.json"))
    assert state["global_regime"] in ("bull", "bear") and set(state["assets"]) == set(SMALL_ASSETS)
    w = state[f"weights {BMDA_BMGA}"]
    assert sum(w.values()) == pytest.approx(1.0)
    assert set(w) == set(state["BMDA"] if state["global_regime"] == "bear" else state["BMGA"])

    # --regimes-from: 학습 없이 같은 국면으로 Step 3 만 → 같은 성과, 다른 평활 창이면 BMDA 전략만 달라짐
    out2 = tmp_path / "out2"
    assert run_dual_regime.main([universe_csv, "--out", str(out2), "--regimes-from", str(out)] + FAST_ARGS) == 0
    pd.testing.assert_frame_equal(pd.read_csv(out2 / "performance.csv", index_col=0), perf)
    out3 = tmp_path / "out3"
    assert run_dual_regime.main([universe_csv, "--out", str(out3), "--regimes-from", str(out),
                                 "--smoothing-window", "0", "--selection-threshold", "0.0"] + FAST_ARGS) == 0
    perf3 = pd.read_csv(out3 / "performance.csv", index_col=0)
    assert perf3.loc[RF_SP500, "sharpe"] == pytest.approx(perf.loc[RF_SP500, "sharpe"])


def test_cli_errors(universe_csv, tmp_path):
    assert run_dual_regime.main([universe_csv, "--out", str(tmp_path / "o")] + FAST_ARGS
                                + ["--assets", "LargeCap,Bitcoin"]) == 1
    assert run_dual_regime.main([universe_csv, "--out", str(tmp_path / "o"), "--regimes-from",
                                 str(tmp_path / "missing")] + FAST_ARGS) == 1


# ---------------------------------------------------------------------------
# Mamba 경로 (CPU GRU 백본)
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")


class GRUBackbone(torch.nn.Module):
    """TimeSeriesMamba 와 같은 forward(x, return_hidden) 인터페이스."""

    def __init__(self, n_features, cfg):
        super().__init__()
        self.rnn = torch.nn.GRU(n_features, cfg.mamba_d_model, batch_first=True)
        self.head = torch.nn.Linear(cfg.mamba_d_model, mamba_encoder.n_outputs(cfg))

    def forward(self, x, return_hidden=False):
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        pred = self.head(h)
        return (pred, h) if return_hidden else pred


@pytest.fixture
def cpu_mamba(monkeypatch):
    monkeypatch.setattr(mamba_encoder, "resolve_device", lambda spec="auto": "cpu")
    monkeypatch.setattr(mamba_encoder, "build_mamba_backbone", GRUBackbone)


def test_cli_mamba_multi_seed(cpu_mamba, universe_csv, tmp_path):
    out = tmp_path / "out"
    args = [a for a in FAST_ARGS]
    args[args.index("--encoder") + 1] = "mamba"
    args += ["--n-seeds", "2", "--mamba-seq-len", "10", "--mamba-d-model", "4", "--mamba-epochs", "2",
             "--mamba-patience", "1", "--mamba-batch-size", "256", "--dynamic-lr", "5e-4,1e-3"]
    assert run_dual_regime.main([universe_csv, "--out", str(out)] + args) == 0
    reg = pd.read_csv(out / "assets" / "Treasury" / "regimes.csv", index_col=0)
    assert {"regime_seed0", "regime_seed1", "agreement", "ref_regime"} <= set(reg.columns)
    log = pd.read_csv(out / "assets" / "Treasury" / "mamba_train_log.csv")
    assert set(log["seed"]) == {0, 1} and set(log["mamba_lr"]) <= {5e-4, 1e-3}
    tuning = pd.read_csv(out / "assets" / "Treasury" / "dynamic_tuning.csv")
    assert set(tuning["mamba_lr"]) == {5e-4, 1e-3} and set(tuning["jump_penalty"]) == {10.0, 100.0}
    assert (out / "assets" / "Treasury" / "dynamic_mamba_train_log.csv").exists()


def test_cli_mamba_without_gpu_fails_cleanly(monkeypatch, universe_csv, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = [a for a in FAST_ARGS]
    args[args.index("--encoder") + 1] = "mamba"
    assert run_dual_regime.main([universe_csv, "--out", str(tmp_path / "o")] + args) == 1


def _download_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("download_dual_regime_data",
                                                  os.path.join(ROOT, "scripts", "download_dual_regime_data.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass 가 모듈을 찾는다
    spec.loader.exec_module(mod)
    return mod


def test_download_spec_blend_excess_and_splice():
    """데이터 스크립트의 SPEC: 혼합 · -RF (전날 금리/100/252 차감) · > (뒤 구간이 있는 날부터 이어 붙이기). 네트워크 없음."""
    dl = _download_module()
    segs = dl.parse_spec("A*1+B*3>C-RF")
    assert segs == [dl.Segment((("A", 0.25), ("B", 0.75)), False), dl.Segment((("C", 1.0),), True)]
    assert dl.parse_spec("GC=F") == [dl.Segment((("GC=F", 1.0),), False)]
    with pytest.raises(ValueError):
        dl.parse_spec("A+")

    idx = pd.bdate_range("2020-01-01", periods=6)
    close = pd.DataFrame({"A": [100, 101, 102.01, 100.99, 101, 103.02],
                          "C": [np.nan, np.nan, 50, 51, 50.49, 51]}, index=idx)
    rf = pd.Series([2.52, 2.52, 2.52, 5.04, 5.04, 5.04], index=idx)  # 연율 % → 일간 0.0001, 0.0002
    # 단일 티커는 원래 수준값
    pd.testing.assert_series_equal(dl.asset_level(close, dl.parse_spec("A"), rf), close["A"])
    level = dl.asset_level(close, dl.parse_spec("A>C-RF"), rf)
    ret = level.pct_change().dropna()
    assert level.index[0] == idx[0] and level.iloc[0] == 100.0
    np.testing.assert_allclose(ret.loc[idx[1:3]], close["A"].pct_change().loc[idx[1:3]])  # C 기준일(idx[2]) 까지 A
    c_ret = close["C"].pct_change()
    np.testing.assert_allclose(ret.loc[idx[3]], c_ret.loc[idx[3]] - 0.0001)  # 전날(idx[2]) 금리 2.52%
    np.testing.assert_allclose(ret.loc[idx[4:]], c_ret.loc[idx[4:]] - 0.0002)
    # 뒤 구간이 먼저 시작하면 앞 구간은 쓰지 않는다
    np.testing.assert_allclose(dl.asset_level(close, dl.parse_spec("C>A"), rf).to_numpy(), close["A"].to_numpy())
