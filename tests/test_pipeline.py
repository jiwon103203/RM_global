"""regime_jm 파이프라인 테스트 — 특히 인과성(미래 정보 미사용) 규칙을 검증한다.

    pytest tests/test_pipeline.py
"""

import dataclasses
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_pipeline  # noqa: E402
from regime_jm.config import PipelineConfig  # noqa: E402
from regime_jm.backtest import (delay_robustness_table, max_drawdown, performance_metrics,  # noqa: E402
                                performance_table, regime_to_weight, run_0_1_strategy, trade_legs)
from regime_jm.data_io import (align_to_index, load_market_data, parse_extra_spec, prepare_inputs,  # noqa: E402
                               resolve_signal_return, rf_to_daily)
from regime_jm import plotting  # noqa: E402
from regime_jm.dynamic import DynamicTuner, score_regimes  # noqa: E402
from regime_jm.features import (apply_transform, build_features, expand_feature_names, extra_columns,  # noqa: E402
                                feature_meta)
from regime_jm.hmm_benchmark import forward_filter, run_rolling_hmm, trailing_median  # noqa: E402
from regime_jm.regime_episodes import (compare_episode_paths, episode_metrics, extract_episodes,  # noqa: E402
                                       length_scenarios, rank_similar_episodes)
from regime_jm.rolling import (WindowPreprocessor, fit_window, infer_online, refit_schedule,  # noqa: E402
                                resolve_max_feats, run_rolling_jm, state_losses)
from regime_jm.sparse_pin import PinnedSparseJumpModel, solve_lasso_pinned  # noqa: E402
from regime_jm.weights import group_weights, weight_shares  # noqa: E402

FAST = dict(model="jm", cont=False, train_window=400, min_train=250, n_init=3)


def simulate(n=1600, seed=0, start="2010-01-04"):
    """2-상태 마르코프 국면 수익률 (bull: +, 저변동 / bear: -, 고변동)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = 0.995 if state[t - 1] == 0 else 0.98
        state[t] = state[t - 1] if rng.random() < stay else 1 - state[t - 1]
    mu = np.where(state == 0, 0.0006, -0.0015)
    sd = np.where(state == 0, 0.008, 0.022)
    return idx, pd.Series(rng.normal(mu, sd), index=idx), state


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    idx, ret, _ = simulate()
    rng = np.random.default_rng(1)
    close = 1000 * (1 + ret).cumprod()
    bench = 2000 * (1 + 0.6 * ret + rng.normal(0.0001, 0.006, len(ret))).cumprod()
    rf = 3.0 + np.cumsum(rng.normal(0, 0.01, len(ret)))
    asset = pd.DataFrame({
        "일자": idx.strftime("%Y.%m.%d"),
        "종가": [f"{c:,.2f}" for c in close],
        "CD91(%)": [f"{x:.2f}%" for x in rf],
        "거래량": rng.integers(1000, 5000, len(ret)),
    })
    asset.to_csv(d / "asset.csv", index=False, encoding="cp949")
    pd.DataFrame({"date": idx, "close": bench}).to_csv(d / "kospi.csv", index=False)
    pd.DataFrame({"Date": idx[::5], "VIX": 20 + np.abs(np.cumsum(rng.normal(0, 0.5, len(idx[::5]))))}).to_csv(
        d / "macro.csv", index=False)
    return {"asset": str(d / "asset.csv"), "bench": str(d / "kospi.csv"), "macro": str(d / "macro.csv"),
            "close": pd.Series(close.to_numpy(), index=idx), "rf": pd.Series(rf, index=idx)}


# ---------------------------------------------------------------------------
# 1) 데이터
# ---------------------------------------------------------------------------

def test_load_market_data_detects_korean_columns_cp949_commas_percent(files):
    df = load_market_data(files["asset"])
    assert df.attrs["source_columns"] == {"date": "일자", "close": "종가", "rf": "CD91(%)"}
    np.testing.assert_allclose(df["close"], files["close"].round(2), rtol=0, atol=1e-9)
    np.testing.assert_allclose(df["rf"], files["rf"].round(2), atol=1e-9)
    assert isinstance(df.index, pd.DatetimeIndex) and df.index.is_monotonic_increasing


def test_rf_to_daily_units():
    rf = pd.Series([3.65])
    assert rf_to_daily(rf).iloc[0] == pytest.approx(3.65 / 100 / 252)
    assert rf_to_daily(rf / 100, "annual").iloc[0] == pytest.approx(0.0365 / 252)
    assert rf_to_daily(rf, "daily_pct").iloc[0] == pytest.approx(0.0365)
    assert rf_to_daily(rf, "annual_percent").iloc[0] == rf_to_daily(rf).iloc[0]  # jump-models-application 이름
    assert rf_to_daily(rf / 100, "annual_decimal").iloc[0] == rf_to_daily(rf / 100, "annual").iloc[0]
    with pytest.raises(ValueError):
        rf_to_daily(rf, "monthly")


def test_prepare_inputs_rf_lag(files):
    """--rf-lag 0: t일 금리를 뺀다 (jump-models-application 의 excess_ret = ret - rf)."""
    lag1, lag0 = prepare_inputs(files["asset"]), prepare_inputs(files["asset"], rf_lag=0)
    np.testing.assert_array_equal(lag0["rf_ret"], rf_to_daily(lag0["rf"]))
    np.testing.assert_array_equal(lag0["ret"], lag0["asset_ret"] - rf_to_daily(lag0["rf"]))
    np.testing.assert_array_equal(lag1["rf_ret"].iloc[1:], lag0["rf_ret"].shift(1).iloc[1:])
    with pytest.raises(ValueError):
        prepare_inputs(files["asset"], rf_lag=2)


def test_prepare_inputs_excess_and_relative_returns(files):
    data = prepare_inputs(files["asset"], benchmark=files["bench"])
    expected_rf = rf_to_daily(data["rf"]).shift(1)
    np.testing.assert_allclose(data["rf_ret"].iloc[1:], expected_rf.iloc[1:])
    np.testing.assert_allclose(data["ret"], data["asset_ret"] - data["rf_ret"])
    np.testing.assert_allclose(data["rel_ret"], data["asset_ret"] - data["bench_ret"])
    assert resolve_signal_return(data, "auto") == "rel_ret"
    assert resolve_signal_return(data, "absolute") == "ret"
    plain = prepare_inputs(files["asset"])
    assert resolve_signal_return(plain, "auto") == "ret"
    with pytest.raises(ValueError):
        resolve_signal_return(plain, "relative")


def test_parse_extra_spec_variants(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("date,VIX\n2020-01-01,1\n")
    s = parse_extra_spec(f"{f}:VIX:log")
    assert (s.file, s.column, s.transform, s.name) == (str(f), "VIX", "log", "VIX[log]")
    s = parse_extra_spec(f"{f}:VIX")
    assert (s.file, s.column, s.transform) == (str(f), "VIX", "none")
    s = parse_extra_spec("거래량:zscore_60")
    assert (s.file, s.column, s.transform) == (None, "거래량", "zscore_60")
    s = parse_extra_spec(r"C:\data\macro.csv:USDKRW:logdiff")
    assert (s.file, s.column, s.transform) == (r"C:\data\macro.csv", "USDKRW", "logdiff")


def test_align_to_index_uses_only_past_values():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-01", "2020-01-08"]))
    idx = pd.bdate_range("2020-01-01", "2020-01-10")
    out = align_to_index(s, idx)
    assert (out.loc[:"2020-01-07"] == 1.0).all() and (out.loc["2020-01-08":] == 2.0).all()


# ---------------------------------------------------------------------------
# 2) 피처
# ---------------------------------------------------------------------------

def test_feature_sets_and_removal():
    _, ret, _ = simulate(800)
    paper = build_features(ret, "paper")
    assert list(paper.columns) == ["DD-log_10", "sortino_20", "sortino_60"]
    assert len(paper) == len(ret) - 252
    example = build_features(ret, "example")
    assert example.shape[1] == 9 and {"ret_5", "DD-log_60", "sortino_20"} <= set(example.columns)
    extra = build_features(ret, "extra")
    assert extra.shape[1] == 35 and list(extra.columns) == extra_columns()
    assert not any(c.startswith("DD-log") for c in extra.columns)
    assert {"DD_5", "DD_10", "std_60", "var_20", "mad_5", "rms_60", "vol-log_20", "vol-chg_60", "vol-ratio_5-20",
            "ret-cumlog"} <= set(extra.columns)
    reduced = build_features(ret, "extra", remove=["var", "vol-chg_5", "vol-ratio"])
    assert reduced.shape[1] == 35 - 3 - 1 - 2 and not any(c.startswith(("var_", "vol-ratio")) for c in reduced.columns)
    meta = feature_meta(["DD-log_10", "VIX[logdiff]", "vol-ratio_5-20", "ret-cumlog"])
    assert meta.loc["DD-log_10", "family"] == "DD-log" and meta.loc["DD-log_10", "horizon"] == 10
    assert meta.loc["VIX[logdiff]", "category"] == "custom"
    assert meta.loc["vol-ratio_5-20", "family"] == "vol-ratio" and meta.loc["vol-ratio_5-20", "horizon"] == "5-20"
    assert meta.loc["ret-cumlog", "category"] == "return" and pd.isna(meta.loc["ret-cumlog", "horizon"])
    assert expand_feature_names(extra.columns, ["sortino"]) == ["sortino_5", "sortino_20", "sortino_60"]


@pytest.mark.parametrize("feature_set", ["paper", "extra"])
def test_features_are_causal(feature_set):
    _, ret, _ = simulate(900)
    full = build_features(ret, feature_set)
    cut = ret.index[700]
    trunc = build_features(ret.loc[:cut], feature_set)
    pd.testing.assert_frame_equal(full.loc[:cut], trunc)


def test_apply_transform_is_causal():
    s = pd.Series(np.exp(np.random.default_rng(0).normal(size=300).cumsum() * 0.01) * 100)
    for tf in ["log", "diff_5", "pct", "logdiff+ewm_10", "zscore_60", "lag_2"]:
        full = apply_transform(s, tf)
        part = apply_transform(s.iloc[:200], tf)
        pd.testing.assert_series_equal(full.iloc[:200], part)
    assert apply_transform(s, "lag_2").iloc[5] == s.iloc[3]
    with pytest.raises(ValueError):
        apply_transform(s, "cube")


# ---------------------------------------------------------------------------
# 3) 롤링 재추정
# ---------------------------------------------------------------------------

def test_refit_schedule_first_business_day_of_jan_jul():
    idx = pd.bdate_range("2010-01-04", "2016-12-30")
    dates = refit_schedule(idx, (1, 7), min_train=300)
    assert dates and all(d.month in (1, 7) for d in dates)
    for d in dates:
        assert d == idx[(idx.year == d.year) & (idx.month == d.month)][0]
        assert idx.get_loc(d) >= 300
    assert refit_schedule(idx, (1, 7), 300, start="2014-03-01")[0] == pd.Timestamp("2014-07-01")


def test_preprocessor_is_fit_on_training_window_only():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 2)), columns=["a", "b"])
    prep = WindowPreprocessor(3.0).fit(X.iloc[:300])
    X2 = X.copy()
    X2.iloc[300:] *= 100.0  # 학습창 밖의 값이 바뀌어도
    prep2 = WindowPreprocessor(3.0).fit(X2.iloc[:300])
    pd.testing.assert_frame_equal(prep.transform(X.iloc[:300]), prep2.transform(X2.iloc[:300]))
    z = prep.transform(X.iloc[:300])
    np.testing.assert_allclose(z.mean(), 0, atol=1e-10)


def test_rolling_jm_is_causal_within_segment():
    """재추정 구간 중간 이후의 데이터를 바꿔도 그 이전 날짜의 국면·확률은 변하지 않아야 한다.

    (스케일러를 구간 데이터로 fit 하거나 온라인이 아닌 추론을 쓰면 실패한다.)
    """
    _, ret, _ = simulate(1600)
    X = build_features(ret, "paper")
    base = run_rolling_jm(X, ret, center_distance=True, **FAST)
    seg = base.regimes[base.regimes["refit_date"] == base.refit_dates[2]]
    cut = seg.index[len(seg) // 2]

    ret2 = ret.copy()
    rng = np.random.default_rng(99)
    ret2.loc[cut:] = rng.normal(-0.01, 0.05, int((ret.index >= cut).sum()))
    X2 = build_features(ret2, "paper")
    pert = run_rolling_jm(X2, ret2, center_distance=True, **FAST)

    before = base.regimes.index < cut
    pd.testing.assert_frame_equal(base.regimes[before], pert.regimes[before])
    assert not base.regimes[~before].equals(pert.regimes[~before])  # 이후는 실제로 달라짐


def test_rolling_jm_windows_and_state_order():
    _, ret, true_state = simulate(1600)
    X = build_features(ret, "paper")
    res = run_rolling_jm(X, ret, **FAST)
    p = res.params
    assert (p["n_train"] <= 400).all() and (p["n_train"] >= 250).all()
    assert (pd.to_datetime(p["train_end"]) < pd.to_datetime(p["refit_date"])).all()
    # sort_by="cumret": 상태 0 의 누적 수익 기여 >= 마지막 상태
    for _, g in p.groupby("refit_date"):
        contrib = (g["ann_ret"].fillna(-np.inf) * g["freq"]).to_numpy()
        assert contrib[0] >= contrib[-1]
    assert set(res.regimes["regime"].unique()) <= {0, 1}
    assert res.regimes.index.is_unique and res.regimes.index[0] == res.refit_dates[0]
    acc = (res.regimes["regime"].to_numpy() == pd.Series(true_state, index=ret.index)
           .reindex(res.regimes.index).to_numpy()).mean()
    assert acc > 0.6


def test_continuous_and_sparse_models_run():
    _, ret, _ = simulate(1100)
    X = build_features(ret, "example")
    cjm = run_rolling_jm(X, ret, model="jm", cont=True, train_window=400, min_train=250, n_init=2)
    probs = cjm.regimes[["prob_0", "prob_1"]]
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    sjm = run_rolling_jm(X, ret, model="sjm", cont=False, train_window=400, min_train=250, n_init=2,
                         max_feats=2.0, pinned=["ret_60"])
    assert sjm.feat_weights is not None and (sjm.feat_weights["ret_60"] > 0).all()
    assert list(sjm.feat_weights.index) == sjm.refit_dates


@pytest.mark.parametrize("model", ["jm", "sjm"])
def test_center_distance_matches_model_loss(model):
    """jump_penalty=0 이면 온라인 추론 국면 = 거리가 가장 가까운 중심점 (sjm 은 가중 공간에서)."""
    _, ret, _ = simulate(1100)
    X = build_features(ret, "example")
    kw = dict(model=model, cont=False, jump_penalty=0.0, train_window=400, min_train=250, n_init=2,
              max_feats=3.0 if model == "sjm" else None)
    res = run_rolling_jm(X, ret, center_distance=True, **kw)
    reg = res.regimes
    dist = reg[["dist_bull", "dist_bear"]].to_numpy()
    assert (dist >= 0).all() and np.isfinite(dist).all()
    np.testing.assert_array_equal(reg["regime"], dist.argmin(axis=1))
    pct = reg[["dist_bull_pct", "dist_bear_pct"]].to_numpy()
    assert ((pct >= 0) & (pct <= 100)).all()
    assert "dist_bull" not in run_rolling_jm(X, ret, **kw).regimes.columns


def test_centroid_distance_percentile_uses_training_window():
    """dist_*_pct = 같은 재추정 학습창 행들의 같은 중심점 거리 중 이 거리 이하인 비율 (jump-models-application 과 같음)."""
    _, ret, _ = simulate(1100)
    X = build_features(ret, "example")
    kw = dict(model="sjm", cont=False, jump_penalty=20.0, train_window=400, min_train=250, n_init=2, max_feats=3.0,
              pinned=["sortino_20"])
    res = run_rolling_jm(X, ret, center_distance=True, **kw)
    d = res.refit_dates[-1]
    pos = X.index.get_loc(d)
    X_tr, y_tr = X.iloc[pos - 400:pos], ret.reindex(X.index).iloc[pos - 400:pos]
    m, prep = fit_window(X_tr, y_tr, **{k: v for k, v in kw.items() if k not in ("train_window", "min_train")})
    seg = res.regimes[res.regimes["refit_date"] == d]
    loss = state_losses(m, prep, X.loc[seg.index])
    train = state_losses(m, prep, X_tr)
    np.testing.assert_allclose(seg["dist_bear"], np.sqrt(2 * loss[:, 1]))
    expected = [100.0 * (train[:, 1] <= v).mean() for v in loss[:, 1]]
    np.testing.assert_allclose(seg["dist_bear_pct"], expected)


# ---------------------------------------------------------------------------
# sparse_pin
# ---------------------------------------------------------------------------

def test_solve_lasso_pinned_keeps_pinned_and_respects_norms():
    from jumpmodels.sparse_jump import solve_lasso

    a = np.array([1.0, 0.8, 0.3, 0.05, 0.0])
    none = np.zeros(5, dtype=bool)
    # 고정 피처가 없으면 jumpmodels 의 lasso 해와 같다
    np.testing.assert_allclose(solve_lasso_pinned(a, np.sqrt(2.0), none), solve_lasso(a, np.sqrt(2.0)), atol=1e-6)
    pinned = np.array([False, False, False, True, True])
    w = solve_lasso_pinned(a, np.sqrt(2.0), pinned)
    assert (w[3:] > 0).all() and np.linalg.norm(w) == pytest.approx(1.0)
    # 임계값은 고정 피처가 없을 때 그대로: 나머지 피처의 상대 크기가 같다
    free = solve_lasso(a, np.sqrt(2.0))
    np.testing.assert_allclose(w[:3] / w[0], free[:3] / free[0], atol=1e-6)
    # 고정 피처는 자기 점수 (0 이면 최대 점수의 PIN_FLOOR 배) 만큼의 가중치
    assert w[3] / w[4] == pytest.approx(0.05 / 1e-3)


def test_resolve_max_feats_matches_jm_app_rule():
    assert resolve_max_feats(None, 14) == 7.0
    assert resolve_max_feats(None, 3) == 2.0
    assert resolve_max_feats(None, 6, n_pinned=4) == 4.0
    assert resolve_max_feats(5, 14, n_pinned=1) == 5.0
    with pytest.warns(UserWarning):
        assert resolve_max_feats(2, 14, n_pinned=3) == 3.0
    with pytest.warns(UserWarning):
        assert resolve_max_feats(20, 14) == 14.0
    with pytest.raises(ValueError):
        resolve_max_feats(0.5, 14)


def test_pinned_sparse_jump_model_selects_pinned_noise_feature():
    idx, ret, state = simulate(900)
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"sig1": state + rng.normal(0, 0.3, len(state)),
                      "sig2": state + rng.normal(0, 0.3, len(state)),
                      "noise": rng.normal(size=len(state))}, index=idx)
    X = (X - X.mean()) / X.std()
    plain = PinnedSparseJumpModel(n_components=2, max_feats=1.5, jump_penalty=10.0, random_state=0).fit(X, ret)
    pinned = PinnedSparseJumpModel(n_components=2, max_feats=1.5, jump_penalty=10.0, random_state=0,
                                   pinned=["noise"]).fit(X, ret)
    assert plain.feat_weights["noise"] == 0
    assert pinned.feat_weights["noise"] > 0


# ---------------------------------------------------------------------------
# 4) 백테스트
# ---------------------------------------------------------------------------

def _toy_data(n=10):
    idx = pd.bdate_range("2021-01-04", periods=n)
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"asset_ret": rng.normal(0, 0.01, n), "rf_ret": 0.0001, "bench_ret": rng.normal(0, 0.01, n)},
                        index=idx)
    regimes = pd.Series([0, 0, 1, 1, 1, 0, 0, 1, 0, 0], index=idx)
    return data, regimes


@pytest.mark.parametrize("delay", [1, 2])
def test_strategy_trades_after_delay(delay):
    data, regimes = _toy_data()
    s = run_0_1_strategy(regimes, data, delay=delay)
    expected_w = regime_to_weight(regimes).shift(delay).dropna()
    pd.testing.assert_series_equal(s["weight"], expected_w, check_names=False)
    assert s.index[0] == regimes.index[delay]
    w = s["weight"]
    np.testing.assert_allclose(s["strat_ret"], w * s["asset_ret"] + (1 - w) * s["rf_ret"])


def test_strategy_signal_uses_only_past_regimes():
    data, regimes = _toy_data()
    s1 = run_0_1_strategy(regimes, data, delay=1)
    changed = regimes.copy()
    changed.iloc[6:] = 1 - changed.iloc[6:]
    s2 = run_0_1_strategy(changed, data, delay=1)
    # t일 비중은 t-1일까지의 국면에만 의존
    pd.testing.assert_series_equal(s1["weight"].iloc[:6], s2["weight"].iloc[:6])


def test_trade_legs_and_separate_costs():
    w = pd.Series([1.0, 1.0, 0.0, 0.0, 1.0])
    legs = trade_legs(w)
    assert legs["buy"].tolist() == [0, 0, 0, 0, 1] and legs["sell"].tolist() == [0, 0, 1, 0, 0]
    both = trade_legs(w, both_legs=True)
    assert both["buy"].tolist() == [0, 0, 1, 0, 1] and both["sell"].tolist() == [0, 0, 1, 0, 1]

    data, regimes = _toy_data()
    s = run_0_1_strategy(regimes, data, delay=1, cost_buy=0.001, cost_sell=0.003)
    np.testing.assert_allclose(s["cost"], s["buy"] * 0.001 + s["sell"] * 0.003)
    free = run_0_1_strategy(regimes, data, delay=1)
    np.testing.assert_allclose(free["strat_ret"] - s["strat_ret"], s["cost"])


def test_min_max_cash_bounds():
    data, regimes = _toy_data()
    s = run_0_1_strategy(regimes, data, delay=1, min_cash=0.1, max_cash=0.7)
    assert set(np.round(s["weight"], 10)) == {0.9, 0.3}
    with pytest.raises(ValueError):
        run_0_1_strategy(regimes, data, min_cash=0.8, max_cash=0.2)


def test_relative_mode_holds_benchmark_in_bear():
    data, regimes = _toy_data()
    s = run_0_1_strategy(regimes, data, delay=1, mode="relative")
    bear = s["weight"] == 0
    np.testing.assert_allclose(s.loc[bear, "active_ret"], 0.0, atol=1e-15)
    np.testing.assert_allclose(s.loc[~bear, "active_ret"], (s["asset_ret"] - s["bench_ret"])[~bear])
    table = performance_table(s)
    assert {"information_ratio", "tracking_error", "active_return"} <= set(table.columns)
    with pytest.raises(ValueError):
        run_0_1_strategy(regimes, data.drop(columns="bench_ret"), mode="relative")


def test_performance_metrics_known_values():
    idx = pd.bdate_range("2021-01-04", periods=3)
    r = pd.Series([0.1, -0.5, 0.2], index=idx)
    assert max_drawdown(r) == pytest.approx(-0.5)
    m = performance_metrics(r)
    assert m["total_return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert m["max_drawdown"] == pytest.approx(-0.5)


def test_delay_robustness_uses_common_window():
    data, regimes = _toy_data(10)
    table = delay_robustness_table(regimes, data, delays=[1, 3])
    assert list(table.index) == [1, 3]
    assert table["n_days"].nunique() == 1 and table["start"].nunique() == 1


# ---------------------------------------------------------------------------
# 5) HMM
# ---------------------------------------------------------------------------

def test_hmm_forward_filter_and_median_are_causal():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0.05, 0.8, 200), rng.normal(-0.2, 2.5, 60), rng.normal(0.05, 0.8, 100)])
    args = (np.array([0.5, 0.5]), np.array([[0.98, 0.02], [0.05, 0.95]]), np.array([0.05, -0.2]),
            np.array([0.64, 6.25]))
    f1 = forward_filter(x, *args)
    x2 = x.copy()
    x2[300:] += 10
    f2 = forward_filter(x2, *args)
    np.testing.assert_allclose(f1[:300], f2[:300])
    np.testing.assert_allclose(f1.sum(axis=1), 1.0)
    reg = pd.Series(f1.argmax(axis=1))
    reg2 = pd.Series(f2.argmax(axis=1))
    pd.testing.assert_series_equal(trailing_median(reg, 5).iloc[:300], trailing_median(reg2, 5).iloc[:300])


def test_rolling_hmm_bull_is_higher_mean_state():
    _, ret, _ = simulate(900)
    hmm = run_rolling_hmm(ret, train_window=400, min_train=300, refit_every=63, n_init=1)
    assert hmm.index[0] == ret.index[300]
    grouped = ret.reindex(hmm.index).groupby(hmm["regime_raw"]).mean()
    assert grouped.loc[0] > grouped.loc[1]


# ---------------------------------------------------------------------------
# 6) 해석
# ---------------------------------------------------------------------------

def test_weight_shares_and_groups():
    fw = pd.DataFrame({"ret_5": [1.0, 0.0], "ret_20": [1.0, 1.0], "std_20": [0.0, 1.0], "VIX[log]": [1.0, 1.0]},
                      index=pd.to_datetime(["2020-01-02", "2020-07-01"]))
    shares = weight_shares(fw)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    cat = group_weights(fw, "category")
    assert cat.loc["2020-01-02", "return"] == pytest.approx(2 / 3)
    hz = group_weights(fw, "horizon")
    assert hz.loc["2020-07-01", "20d"] == pytest.approx(2 / 3) and hz.loc["2020-07-01", "custom"] == pytest.approx(1 / 3)
    fw2 = pd.DataFrame({"vol-ratio_5-20": [1.0], "ret-cumlog": [1.0]}, index=pd.to_datetime(["2020-01-02"]))
    assert set(group_weights(fw2, "horizon").columns) == {"5-20d", "none"}
    assert group_weights(fw2, "category").loc["2020-01-02", "return"] == pytest.approx(0.5)


def test_episodes_similarity_and_scenarios():
    idx = pd.bdate_range("2020-01-01", periods=30)
    reg = pd.Series([0] * 5 + [1] * 6 + [0] * 4 + [1] * 8 + [0] * 3 + [1] * 4, index=idx)
    ret = pd.Series(0.0, index=idx)
    ret.iloc[5:11] = -0.01      # bear 에피소드 1: 하락 → 정상 신호
    ret.iloc[15:23] = 0.01      # bear 에피소드 2: 상승 → 오신호
    ret.iloc[26:30] = -0.01     # 현재 bear: 하락
    eps = extract_episodes(reg)
    assert eps["n_days"].tolist() == [5, 6, 4, 8, 3, 4]
    assert eps["ongoing"].tolist() == [False] * 5 + [True]
    eps = episode_metrics(eps, ret, bear_state=1)
    assert eps.loc[1, "cum_ret"] == pytest.approx(0.99 ** 6 - 1)
    assert eps.loc[1, "mdd"] == pytest.approx(0.99 ** 6 - 1)
    assert bool(eps.loc[1, "false_signal"]) is False and bool(eps.loc[3, "false_signal"]) is True
    assert pd.isna(eps.loc[5, "false_signal"])

    sim = rank_similar_episodes(eps, ret, top_k=None)
    assert sim["episode_id"].tolist()[0] == 1  # 같은 하락 경로가 가장 비슷
    paths = compare_episode_paths(ret, eps)
    assert paths.iloc[0]["episode_id"] == 1 and paths.iloc[0]["rmse"] == pytest.approx(0.0)

    sc = length_scenarios(eps, similar_ids=[1]).set_index("scenario")
    assert sc.loc["all", "n_ref"] == 2                     # 길이 4 이상인 과거 bear: 6, 8
    assert sc.loc["all", "q50_remaining"] == pytest.approx(3.0)   # 남은 기간 2, 4
    assert sc.loc["similar", "mean_remaining"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 전체 파이프라인 / CLI
# ---------------------------------------------------------------------------

PIPE_FAST = dict(cont=False, train_window=400, min_train=250, n_init=2, delays=(1, 2))


def test_run_pipeline_end_to_end(files, tmp_path):
    out = tmp_path / "out"
    res = run_pipeline.run_pipeline(input=files["asset"], out_dir=str(out), hmm=True, hmm_refit=126,
                                    hmm_n_init=1, extra_features=[f"{files['macro']}:VIX:logdiff", "거래량:zscore_60"],
                                    **PIPE_FAST)
    for name in ["regimes.csv", "refit_params.csv", "strategy.csv", "performance.csv", "delay_robustness.csv",
                 "regime_episodes.csv", "similar_episodes.csv", "length_scenarios.csv", "model_comparison.csv",
                 "hmm_regimes.csv", "regimes_cumret.png", "similar_paths.png", "current_state.json"]:
        assert (out / name).exists(), name
    assert {"VIX[logdiff]", "거래량[zscore_60]"} <= set(res["features"].columns)
    strat, reg = res["strategy"], res["regimes"]
    # 거래는 신호보다 delay(1)일 늦게 체결
    expected = regime_to_weight(reg["regime"], bear_state=1).shift(1).reindex(strat.index)
    np.testing.assert_allclose(strat["weight"], expected)
    comp = res["model_comparison"]
    assert comp.loc["JM strategy", "start"] == comp.loc["HMM strategy", "start"]
    state = json.loads((out / "current_state.json").read_text(encoding="utf-8"))
    assert state["label"] in ("bull", "bear")


def test_run_pipeline_sjm_relative(files, tmp_path):
    res = run_pipeline.run_pipeline(input=files["asset"], out_dir=str(tmp_path), model="sjm",
                                    feature_set="example", pin_features=["DD-log_5"], max_feats=2.0,
                                    relative_benchmark=files["bench"], backtest_ret="relative", plots=False,
                                    **PIPE_FAST)
    assert res["signal_col"] == "rel_ret"
    assert "information_ratio" in res["performance"].columns
    assert (tmp_path / "feat_weights.csv").exists() and (tmp_path / "weight_groups.csv").exists()
    fw = pd.read_csv(tmp_path / "feat_weights.csv", index_col=0)
    assert (fw["DD-log_5"] > 0).all()


def test_inference_mode_fits_once_on_latest_half(files, tmp_path):
    res = run_pipeline.run_pipeline(input=files["asset"], out_dir=str(tmp_path), inference=True, **PIPE_FAST)
    X = res["features"]
    last_refit = refit_schedule(X.index, (1, 7), 250)[-1]
    assert res["result"].refit_dates == [last_refit]
    assert res["regimes"].index[0] == last_refit and res["regimes"].index[-1] == X.index[-1]
    assert res["params"]["n_train"].iloc[0] == 400
    assert (tmp_path / "inference_summary.csv").exists()
    assert not (tmp_path / "strategy.csv").exists()


def test_cli_main(files, tmp_path):
    rc = run_pipeline.main([files["asset"], "--out", str(tmp_path), "--discrete", "--train-window", "400",
                            "--min-train", "250", "--n-init", "2", "--delays", "1,2", "--no-plots", "-q",
                            "--cost-buy-bps", "5", "--cost-sell-bps", "25"])
    assert rc == 0
    cfg = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["cost_buy"] == pytest.approx(0.0005) and cfg["cost_sell"] == pytest.approx(0.0025)
    assert cfg["cont"] is False
    assert run_pipeline.main([str(tmp_path / "missing.csv"), "--out", str(tmp_path), "-q"]) == 1


def test_cli_use_features(files, tmp_path):
    """--use-features: 고른 피처 / 계열만 모델 입력으로 쓴다 (원래 열 순서)."""
    base = [files["asset"], "--discrete", "--train-window", "400", "--min-train", "250", "--n-init", "2",
            "--delays", "1", "--no-plots", "-q", "--extra-features", f"{files['macro']}:VIX:log"]
    out = tmp_path / "use"
    assert run_pipeline.main([*base, "--out", str(out), "--use-features", "VIX[log],sortino", "DD-log_10"]) == 0
    assert pd.read_csv(out / "features.csv", index_col=0).columns.tolist() == ["DD-log_10", "sortino_20",
                                                                                "sortino_60", "VIX[log]"]
    cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["use_features"] == ["VIX[log],sortino", "DD-log_10"]
    args = run_pipeline.build_parser().parse_args(["d.csv"])
    assert run_pipeline.config_from_args(args).use_features == ()  # 기본: 전부
    assert run_pipeline.main([*base, "--out", str(tmp_path / "bad"), "--use-features", "nope"]) == 1
    # sjm 에서 꼭 남길 피처는 고른 피처 안에 있어야 한다
    assert run_pipeline.main([*base, "--out", str(tmp_path / "pin"), "--model", "sjm", "--use-features", "sortino",
                              "--pin-features", "DD-log_10"]) == 1


JM_APP_REMOVE = ["var", "ret-cumlog", "ret-sq", "ret-abs", "ret-simple", "ret-log", "vol-chg", "vol-ratio", "rms_60",
                 "mad_60", "std_60", "DD", "ret_60"]
JM_APP_FEATURES = ["ret_5", "sortino_5", "ret_20", "sortino_20", "sortino_60", "std_5", "mad_5", "rms_5", "std_20",
                   "mad_20", "rms_20", "vol-log_5", "vol-log_20", "vol-log_60"]


def test_extra_features_match_reference_formulas():
    """extra 세트 = jump-models-application features.py 의 계산식 (EPS 클리핑 없음)."""
    _, ret, _ = simulate(900)
    X = build_features(ret, "extra", warmup=0)
    dd10 = np.sqrt(np.minimum(ret, 0.0).pow(2).ewm(halflife=10).mean())
    vol = {hl: np.log(np.sqrt(ret.pow(2).ewm(halflife=hl).mean())) for hl in (5, 20)}
    ref = pd.DataFrame({
        "sortino_20": ret.ewm(halflife=20).mean() / np.sqrt(np.minimum(ret, 0.0).pow(2).ewm(halflife=20).mean()),
        "DD_10": dd10, "ret-cumlog": np.log1p(ret).cumsum(), "ret-sq": ret ** 2, "mad_20": ret.abs().rolling(20).mean(),
        "vol-chg_20": vol[20] - vol[20].shift(20), "vol-ratio_5-20": vol[5] - vol[20],
    }).reindex(X.index)
    pd.testing.assert_frame_equal(X[ref.columns], ref, check_names=False)


def test_jm_app_command_features():
    """jump-models-application --feature-set extra + --remove-series 13개 → 14개 피처 (이름 · 순서)."""
    _, ret, _ = simulate(900)
    X = build_features(ret, "extra", remove=JM_APP_REMOVE)
    assert list(X.columns) == JM_APP_FEATURES


def test_cli_accepts_jm_app_options():
    """jump-models-application 의 명령 줄을 그대로 받는다 (옵션 이름 별칭)."""
    argv = ["--input", "data.xlsx", "--outdir", "out_x", "--jump-penalty", "30", "--feature-set", "extra",
            "--min-window", "1500", "--model", "sjm", "--max-feats", "5", "--cost-bps", "0"]
    for name in JM_APP_REMOVE:
        argv += ["--remove-series", name]
    argv += ["--pin-feature", "sortino_20", "--centroid-distance", "--no-cont", "--window", "2500",
             "--random-state", "3", "--n-components", "2", "--rf-unit", "annual_percent", "--no-plot"]
    cfg = run_pipeline.config_from_args(run_pipeline.build_parser().parse_args(argv)).validate()
    assert (cfg.input, cfg.out_dir, cfg.jump_penalty, cfg.feature_set) == ("data.xlsx", "out_x", 30.0, "extra")
    assert (cfg.min_train, cfg.train_window, cfg.model, cfg.max_feats, cfg.cost_bps) == (1500, 2500, "sjm", 5.0, 0.0)
    assert cfg.remove_series == JM_APP_REMOVE and cfg.pin_features == ["sortino_20"]
    assert cfg.center_distance and not cfg.cont and cfg.seed == 3 and not cfg.plots
    assert cfg.rf_lag == 1 and cfg.encoder == "none"


def test_compare_script_translates_jm_app_arguments():
    """scripts/compare_jm_app.py: jump-models-application 인자 → 같은 결과를 내는 RM_global 인자."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from compare_jm_app import rm_arguments

    args = rm_arguments(["--input", "d.xlsx", "--model", "sjm", "--delay", "3", "--delays", "1,5", "--excel",
                         "--plot-font", "NanumGothic", "--save-features", "--no-cont"])
    assert args[:4] == ["--input", "d.xlsx", "--model", "sjm"] and "--no-cont" in args
    assert args[args.index("--delay") + 1] == "4" and args[args.index("--delays") + 1] == "2,6"
    assert not {"--excel", "--plot-font", "NanumGothic", "--save-features"} & set(args)
    assert args[-6:] == ["--encoder", "none", "--rf-lag", "0", "--no-plots", "-q"]
    default = rm_arguments(["--input", "d.xlsx"])
    assert default[default.index("--delay") + 1] == "2"  # jump-models-application 기본 --delay 1
    cfg = run_pipeline.config_from_args(run_pipeline.build_parser().parse_args(args))
    assert cfg.delay == 4 and cfg.delays == (2, 6) and cfg.rf_lag == 0 and not cfg.cont


def test_jm_app_command_end_to_end(files, tmp_path):
    """jump-models-application 명령의 피처 · sjm · 중심점 거리 옵션으로 끝까지 실행된다."""
    argv = [files["asset"], "--out", str(tmp_path), "--jump-penalty", "30", "--feature-set", "extra",
            "--min-window", "250", "--train-window", "400", "--model", "sjm", "--max-feats", "5", "--cost-bps", "0",
            "--pin-feature", "sortino_20", "--centroid-distance", "--no-cont", "--rf-lag", "0", "--n-init", "2",
            "--delays", "1", "--no-plots", "-q"]
    for name in JM_APP_REMOVE:
        argv += ["--remove-series", name]
    assert run_pipeline.main(argv) == 0
    assert pd.read_csv(tmp_path / "features.csv", index_col=0).columns.tolist() == JM_APP_FEATURES
    fw = pd.read_csv(tmp_path / "feat_weights.csv", index_col=0)
    assert (fw["sortino_20"] > 0).all() and list(fw.columns) == JM_APP_FEATURES
    reg = pd.read_csv(tmp_path / "regimes.csv", index_col=0)
    assert {"dist_bull", "dist_bear", "dist_bull_pct", "dist_bear_pct"} <= set(reg.columns)
    assert set(np.unique(reg[["prob_0", "prob_1"]].to_numpy())) <= {0.0, 1.0}  # --no-cont: 이산형
    cfg = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["rf_lag"] == 0 and cfg["center_distance"] is True and cfg["max_feats"] == 5.0


# ---------------------------------------------------------------------------
# 여러 시드
# ---------------------------------------------------------------------------

def test_ensemble_regimes_averages_probabilities():
    idx = pd.bdate_range("2020-01-01", periods=4)

    def reg(p_bear):
        p = np.asarray(p_bear, dtype=float)
        return pd.DataFrame({"regime": (p > 0.5).astype(int), "prob_0": 1 - p, "prob_1": p,
                             "refit_date": idx[0], "signal_ret": 0.0}, index=idx)

    ens = run_pipeline.ensemble_regimes({0: reg([0, 1, 1, 0.9]), 1: reg([0, 0, 1, 0.1]),
                                         2: reg([0, 0, 1, 0.4])}, n_states=2)
    np.testing.assert_allclose(ens["prob_1"], [0, 1 / 3, 1, 1.4 / 3])
    assert list(ens["regime"]) == [0, 0, 1, 0] and list(ens["label"]) == ["bull", "bull", "bear", "bull"]
    np.testing.assert_allclose(ens["agreement"], [1, 2 / 3, 1, 2 / 3])
    assert list(ens["regime_seed0"]) == [0, 1, 1, 1]


def test_ensemble_regimes_bear_vote_threshold():
    idx = pd.bdate_range("2020-01-01", periods=4)

    def reg(regime):
        r = np.asarray(regime)
        return pd.DataFrame({"regime": r, "prob_0": 1.0 - r, "prob_1": r.astype(float),
                             "refit_date": idx[0], "signal_ret": 0.0}, index=idx)

    seeds = {0: reg([0, 1, 1, 0]), 1: reg([0, 0, 1, 0]), 2: reg([0, 0, 1, 1]), 3: reg([0, 0, 0, 0]),
             4: reg([0, 0, 1, 0])}
    base = run_pipeline.ensemble_regimes(seeds, n_states=2)
    np.testing.assert_allclose(base["bear_vote"], [0, 0.2, 0.8, 0.2])
    assert list(base["regime"]) == [0, 0, 1, 0]
    # 40%: 5개 중 2개 이상이면 bear / 20%: 1개만 bear 여도 bear
    assert list(run_pipeline.ensemble_regimes(seeds, 2, bear_vote=0.4)["regime"]) == [0, 0, 1, 0]
    low = run_pipeline.ensemble_regimes(seeds, 2, bear_vote=0.2)
    assert list(low["regime"]) == [0, 1, 1, 1]
    np.testing.assert_allclose(low["agreement"], [1, 0.2, 0.8, 0.2])
    np.testing.assert_allclose(low["prob_1"], base["prob_1"])

    # 3 상태: bear 표가 기준 미만이면 bear 를 뺀 상태 중 평균 확률 argmax
    def reg3(regime):
        r = np.asarray(regime)
        return pd.DataFrame({"regime": r, **{f"prob_{k}": (r == k).astype(float) for k in range(3)},
                             "refit_date": idx[0]}, index=idx)

    three = {0: reg3([2, 2, 1, 0]), 1: reg3([1, 2, 1, 0]), 2: reg3([1, 0, 2, 2])}
    assert list(run_pipeline.ensemble_regimes(three, 3)["regime"]) == [1, 2, 1, 0]
    assert list(run_pipeline.ensemble_regimes(three, 3, bear_vote=0.3)["regime"]) == [2, 2, 2, 2]
    assert list(run_pipeline.ensemble_regimes(three, 3, bear_vote=0.9)["regime"]) == [1, 0, 1, 0]


def test_multi_seed_bear_vote(files, tmp_path):
    kw = dict(input=files["asset"], seeds=(1, 4, 6), plots=False, seed_mode="ensemble", **PIPE_FAST)
    base = run_pipeline.run_pipeline(out_dir=str(tmp_path / "base"), **kw)
    res = run_pipeline.run_pipeline(out_dir=str(tmp_path / "vote"), ensemble_bear_vote=1 / 3, **kw)
    ens = res["ensemble"]["regimes"]
    seed_cols = [c for c in ens.columns if c.startswith("regime_seed")]
    np.testing.assert_array_equal(ens["regime"], (ens[seed_cols] == 1).any(axis=1).astype(int))
    assert (ens["regime"] >= base["ensemble"]["regimes"]["regime"]).all()
    strat = res["ensemble"]["strategy"]
    expected = regime_to_weight(ens["regime"], bear_state=1).shift(1).reindex(strat.index)
    np.testing.assert_allclose(strat["weight"], expected)
    cur = json.loads((tmp_path / "vote" / "ensemble" / "current_state.json").read_text(encoding="utf-8"))
    assert cur["bear_vote_threshold"] == pytest.approx(1 / 3) and cur["bear_vote"] == ens["bear_vote"].iloc[-1]

    for bad in (dict(ensemble_bear_vote=0.0), dict(ensemble_bear_vote=1.5),
                dict(ensemble_bear_vote=0.5, seed_mode="individual"),
                dict(ensemble_bear_vote=0.5, seeds=(), n_seeds=1)):
        with pytest.raises(ValueError, match="ensemble-bear-vote"):
            run_pipeline.run_pipeline(out_dir=str(tmp_path / "bad"), **{**kw, **bad})


def test_multi_seed_both_modes(files, tmp_path):
    res = run_pipeline.run_pipeline(input=files["asset"], out_dir=str(tmp_path), n_seeds=3, seed=7,
                                    **{**PIPE_FAST, "cont": True})
    assert res["seeds"] == [7, 8, 9]
    for s in (7, 8, 9):
        assert (tmp_path / f"seed_{s}" / "performance.csv").exists()
        assert json.loads((tmp_path / f"seed_{s}" / "run_config.json").read_text(encoding="utf-8"))["seed"] == s
    for name in ["regimes.csv", "strategy.csv", "performance.csv", "delay_robustness.csv", "current_state.json",
                 "regimes_cumret.png"]:
        assert (tmp_path / "ensemble" / name).exists(), name
    assert (tmp_path / "seed_performance.csv").exists() and (tmp_path / "seed_current_state.csv").exists()

    # 앙상블 국면 = 시드별 상태 확률 평균의 argmax, 전략은 그 국면으로 delay 1 체결
    ens = res["ensemble"]["regimes"]
    avg = np.mean([r["regimes"]["prob_1"].to_numpy() for r in res["seed_results"].values()], axis=0)
    np.testing.assert_allclose(ens["prob_1"], avg)
    np.testing.assert_array_equal(ens["regime"], (avg > 0.5).astype(int))
    strat = res["ensemble"]["strategy"]
    expected = regime_to_weight(ens["regime"], bear_state=1).shift(1).reindex(strat.index)
    np.testing.assert_allclose(strat["weight"], expected)

    # 개별 성과의 평균 · 표준편차
    table = res["seed_performance"]
    sharpes = [r["performance"].loc["JM strategy", "sharpe"] for r in res["seed_results"].values()]
    assert table.loc["mean", "sharpe"] == pytest.approx(np.mean(sharpes))
    assert table.loc["std", "sharpe"] == pytest.approx(np.std(sharpes, ddof=1))
    assert {"seed_7", "seed_8", "seed_9", "ensemble", "Buy & Hold"} <= set(table.index)
    assert res["current_state"]["seeds"] == [7, 8, 9]


def test_multi_seed_ensemble_only_matches_individual(files, tmp_path):
    kw = dict(input=files["asset"], seeds=(1, 4), plots=False, **PIPE_FAST)
    ens_only = run_pipeline.run_pipeline(out_dir=str(tmp_path / "e"), seed_mode="ensemble", **kw)
    both = run_pipeline.run_pipeline(out_dir=str(tmp_path / "b"), seed_mode="both", **kw)
    assert not (tmp_path / "e" / "seed_1").exists() and not (tmp_path / "e" / "seed_performance.csv").exists()
    assert ens_only["seed_performance"] is None
    pd.testing.assert_frame_equal(ens_only["ensemble"]["regimes"], both["ensemble"]["regimes"])

    ind = run_pipeline.run_pipeline(out_dir=str(tmp_path / "i"), seed_mode="individual", **kw)
    assert ind["ensemble"] is None and not (tmp_path / "i" / "ensemble").exists()
    assert "ensemble" not in ind["seed_performance"].index


def test_multi_seed_inference(files, tmp_path):
    res = run_pipeline.run_pipeline(input=files["asset"], out_dir=str(tmp_path), inference=True, n_seeds=2,
                                    plots=False, **PIPE_FAST)
    assert (tmp_path / "seed_0" / "inference_summary.csv").exists()
    assert (tmp_path / "ensemble" / "inference_regimes.csv").exists()
    assert not (tmp_path / "ensemble" / "strategy.csv").exists()
    last_refit = refit_schedule(res["seed_results"][0]["features"].index, (1, 7), 250)[-1]
    assert res["ensemble"]["regimes"].index[0] == last_refit


def test_multi_seed_parallel_matches_sequential(files, tmp_path):
    """--seed-workers 2: 시드를 별도 프로세스에서 동시에 돌려도 결과는 순차 실행과 같다."""
    kw = dict(input=files["asset"], seeds=(1, 4, 6), plots=False, **PIPE_FAST)
    seq = run_pipeline.run_pipeline(out_dir=str(tmp_path / "seq"), **kw)
    par = run_pipeline.run_pipeline(out_dir=str(tmp_path / "par"), seed_workers=2, **kw)
    assert par["seeds"] == [1, 4, 6] and list(par["seed_results"]) == [1, 4, 6]
    pd.testing.assert_frame_equal(par["ensemble"]["regimes"], seq["ensemble"]["regimes"])
    pd.testing.assert_frame_equal(par["seed_performance"], seq["seed_performance"])
    for s in (1, 4, 6):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "par" / f"seed_{s}" / "regimes.csv"),
                                      pd.read_csv(tmp_path / "seq" / f"seed_{s}" / "regimes.csv"))
    assert json.loads((tmp_path / "par" / "run_config.json").read_text(encoding="utf-8"))["seed_workers"] == 2
    assert json.loads((tmp_path / "par" / "seed_4" / "run_config.json").read_text(encoding="utf-8"))["seed"] == 4

    ens = run_pipeline.run_pipeline(out_dir=str(tmp_path / "ens"), seed_mode="ensemble", seed_workers=3, **kw)
    pd.testing.assert_frame_equal(ens["ensemble"]["regimes"], seq["ensemble"]["regimes"])
    inf = run_pipeline.run_pipeline(out_dir=str(tmp_path / "inf"), inference=True, seed_workers=2, **kw)
    assert (tmp_path / "inf" / "seed_6" / "inference_summary.csv").exists()
    assert inf["ensemble"]["regimes"].index[0] == refit_schedule(inf["seed_results"][1]["features"].index,
                                                                 (1, 7), 250)[-1]


def test_seed_workers_errors_and_options(files, tmp_path):
    kw = dict(input=files["asset"], out_dir=str(tmp_path), seeds=(1, 2), plots=False, **PIPE_FAST)
    with pytest.raises(ValueError, match="seed-workers"):
        run_pipeline.run_pipeline(seed_workers=0, **kw)
    with pytest.raises(ValueError, match="seed-devices"):
        run_pipeline.run_pipeline(seed_devices=("cuda:0",), **kw)
    with pytest.raises(ValueError, match="seed-devices"):
        PipelineConfig(input="d.csv", encoder="mamba", seed_devices=("cpu",)).validate()
    # 작업 프로세스의 예외는 호출한 쪽으로 그대로 올라온다
    with pytest.raises(FileNotFoundError):
        run_pipeline.run_pipeline(**{**kw, "input": str(tmp_path / "missing.csv")}, seed_workers=2)

    cfg = PipelineConfig(input="d.csv", encoder="mamba", seeds=(0, 1, 2), seed_workers=3,
                         seed_devices=("cuda:0", "cuda:1")).validate()
    scfgs = [run_pipeline._seed_cfg(cfg, s, "o", i) for i, s in enumerate(cfg.seed_list)]
    assert [c.device for c in scfgs] == ["cuda:0", "cuda:1", "cuda:0"]
    assert all(c.seed_workers == 1 and c.seed_devices == () and c.seed_list == (c.seed,) for c in scfgs)

    os.environ.pop("OPENBLAS_NUM_THREADS", None)
    before = dict(os.environ)
    with run_pipeline._worker_threads(4):
        assert int(os.environ["OPENBLAS_NUM_THREADS"]) >= 1
    assert dict(os.environ) == before


def test_cli_macro(files, tmp_path):
    """--macro: 카탈로그 이름으로 열을 찾고 기본 변환을 적용해 피처에 더한다 (--extra-features 와 같은 값)."""
    base = [files["asset"], "--discrete", "--train-window", "400", "--min-train", "250", "--n-init", "2",
            "--delays", "1", "--no-plots", "-q"]
    out = tmp_path / "macro"
    assert run_pipeline.main([*base, "--out", str(out), "--macro", "VIX", "vix:diff_5",
                              "--macro-file", files["macro"]]) == 0
    feats = pd.read_csv(out / "features.csv", index_col=0)
    assert feats.columns.tolist()[-2:] == ["VIX[log]", "VIX[diff_5]"]  # VIX 기본 변환 = log
    ref = tmp_path / "extra"
    assert run_pipeline.main([*base, "--out", str(ref), "--extra-features", f"{files['macro']}:VIX:log"]) == 0
    np.testing.assert_allclose(feats["VIX[log]"], pd.read_csv(ref / "features.csv", index_col=0)["VIX[log]"])
    cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["macro"] == ["VIX", "vix:diff_5"] and cfg["macro_file"] == files["macro"]
    assert run_pipeline.main([*base, "--out", str(tmp_path / "e1"), "--macro", "NOPE",
                              "--macro-file", files["macro"]]) == 1
    assert run_pipeline.main([*base, "--out", str(tmp_path / "e2"), "--macro", "DXY",
                              "--macro-file", files["macro"]]) == 1  # 열 없음
    assert run_pipeline.main([*base, "--out", str(tmp_path / "e3"), "--macro-file", files["macro"]]) == 1
    assert run_pipeline.main(["--list-macro"]) == 0


def test_cli_multi_seed(files, tmp_path):
    base = [files["asset"], "--out", str(tmp_path), "--discrete", "--train-window", "400", "--min-train", "250",
            "--n-init", "2", "--delays", "1,2", "--no-plots", "-q"]
    assert run_pipeline.main([*base, "--seeds", "3,5", "--seed-mode", "individual"]) == 0
    assert (tmp_path / "seed_3").exists() and (tmp_path / "seed_5").exists()
    cfg = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["seeds"] == [3, 5] and cfg["seed_mode"] == "individual"
    assert run_pipeline.main([*base, "--seeds", "1,1"]) == 1
    par = tmp_path / "par"
    assert run_pipeline.main([*base, "--out", str(par), "--seeds", "3,5", "--seed-mode", "individual",
                              "--seed-workers", "2"]) == 0
    pd.testing.assert_frame_equal(pd.read_csv(par / "seed_performance.csv", index_col=0),
                                  pd.read_csv(tmp_path / "seed_performance.csv", index_col=0))
    assert run_pipeline.main([*base, "--n-seeds", "2", "--seed-devices", "cuda:0"]) == 1


def test_cli_center_distance(files, tmp_path):
    base = [files["asset"], "--discrete", "--train-window", "400", "--min-train", "250", "--n-init", "2",
            "--delays", "1,2", "--no-plots", "-q", "--centroid-distance"]
    cols = ["dist_bull", "dist_bear", "dist_bull_pct", "dist_bear_pct"]
    assert run_pipeline.main([*base, "--out", str(tmp_path / "one")]) == 0
    reg = pd.read_csv(tmp_path / "one" / "regimes.csv", index_col=0)
    assert set(cols) <= set(reg.columns) and reg[cols].notna().all().all()
    # 거리는 개별 모델의 값: 시드별 결과에는 있고 앙상블 국면표에는 없다 (--center-distance 는 같은 옵션)
    multi = [a if a != "--centroid-distance" else "--center-distance" for a in base]
    assert run_pipeline.main([*multi, "--out", str(tmp_path / "multi"), "--n-seeds", "2"]) == 0
    assert "dist_bull" in pd.read_csv(tmp_path / "multi" / "seed_1" / "regimes.csv", index_col=0).columns
    assert "dist_bull" not in pd.read_csv(tmp_path / "multi" / "ensemble" / "regimes.csv", index_col=0).columns
    assert run_pipeline.main([*base, "--out", str(tmp_path / "inf"), "--inference"]) == 0
    assert "dist_bear_pct" in pd.read_csv(tmp_path / "inf" / "inference_regimes.csv", index_col=0).columns
    assert run_pipeline.main([*base, "--n-seeds", "0"]) == 1


# ---------------------------------------------------------------------------
# 동적 학습 (--dynamic)
# ---------------------------------------------------------------------------

DYN_JP = (0.0, 10.0, 50.0, 200.0)


def _dyn_inputs(ret: pd.Series):
    data = pd.DataFrame({"asset_ret": ret, "rf_ret": 0.0001}, index=ret.index)
    X = build_features(ret, "paper")
    return data, X, ret.reindex(X.index)


def test_dynamic_config():
    args = run_pipeline.build_parser().parse_args(["d.csv", "--dynamic", "--dynamic-jump-penalty", "10, 50,100",
                                                   "--dynamic-valid-months", "3", "--dynamic-metric", "calmar"])
    cfg = run_pipeline.config_from_args(args).validate()
    assert cfg.dynamic and cfg.dynamic_jump_penalty == (10.0, 50.0, 100.0) and cfg.dynamic_lr == ()
    assert (cfg.dynamic_valid_months, cfg.dynamic_metric, cfg.dynamic_lr_grid) == (3, "calmar", (5e-4,))
    d = PipelineConfig()
    assert not d.dynamic and (d.dynamic_valid_months, d.dynamic_metric) == (6, "sharpe")
    assert d.dynamic_jp_grid == (50.0,)
    base = PipelineConfig(input="d.csv", dynamic=True, dynamic_jump_penalty=(10.0, 50.0))
    for bad, match in [(dict(dynamic_jump_penalty=()), "2개 이상"), (dict(dynamic_jump_penalty=(50.0,)), "2개 이상"),
                       (dict(dynamic_jump_penalty=(10.0, -1.0)), "0 이상"),
                       (dict(dynamic_jump_penalty=(10.0, float("nan"))), "0 이상"),
                       (dict(dynamic_jump_penalty=(10.0, 10.0)), "중복"),
                       (dict(dynamic_lr=(1e-4, 1e-3)), "encoder mamba"),
                       (dict(dynamic_valid_months=0), "valid-months"), (dict(dynamic_metric="mdd"), "dynamic-metric"),
                       (dict(dynamic_metric="information_ratio"), "relative")]:
        with pytest.raises(ValueError, match=match):
            dataclasses.replace(base, **bad).validate()
    with pytest.raises(ValueError, match="--dynamic 에서만"):
        PipelineConfig(input="d.csv", dynamic_jump_penalty=(10.0, 50.0)).validate()
    # mamba: learning rate 만 골라도 된다 (jump penalty 는 --jump-penalty 고정)
    mamba = PipelineConfig(input="d.csv", encoder="mamba", dynamic=True, dynamic_lr=(1e-4, 1e-3)).validate()
    assert mamba.dynamic_jp_grid == (50.0,) and mamba.dynamic_lr_grid == (1e-4, 1e-3)
    for bad in [(1e-4, 0.0), (1e-4, float("inf"))]:
        with pytest.raises(ValueError, match="dynamic-lr"):
            dataclasses.replace(mamba, dynamic_lr=bad).validate()


def test_dynamic_tuner_selects_best_validation_candidate():
    """재추정마다 직전 6개월 검증 구간에서 후보별로 학습 · 백테스트하고, 가장 좋은 jump penalty 로 학습창 전체를
    다시 학습해 테스트 구간을 추론한다."""
    data, X, y = _dyn_inputs(simulate()[1])
    cfg = PipelineConfig(input="d.csv", dynamic=True, dynamic_jump_penalty=DYN_JP, **FAST).validate()
    tuner = DynamicTuner(cfg, data)
    res = run_rolling_jm(X, y, jump_penalty=999.0, tuner=tuner, **FAST)
    tun = tuner.history_frame()

    # 검증 구간 시작 전에 min_train 행이 없는 앞쪽 재추정은 건너뛴다
    plain = refit_schedule(X.index, (1, 7), 250)
    assert res.refit_dates == [d for d in plain if X.index.searchsorted(d - pd.DateOffset(months=6)) >= 250]
    assert res.refit_dates[0] > plain[0] and len(res.refit_dates) >= 4
    assert len(tun) == len(DYN_JP) * len(res.refit_dates)
    for d, g in tun.groupby("refit_date"):
        assert list(g["jump_penalty"]) == list(DYN_JP) and g["selected"].sum() == 1
        best = g[g["selected"]].iloc[0]
        assert best.name == g["score"].idxmax()  # 점수가 가장 큰 후보 (같으면 앞쪽)
        np.testing.assert_allclose(g["score"], g["sharpe"].fillna(0.0))
        pos, v = X.index.get_loc(d), X.index.get_loc(best["valid_start"])
        assert X.index[v - 1] < d - pd.DateOffset(months=6) <= X.index[v]  # 테스트 구간 직전 6개월
        assert best["valid_end"] == X.index[pos - 1] and best["n_valid"] == pos - v
        assert best["n_valid_train"] == min(v, 400)
        assert (res.params.loc[res.params["refit_date"] == d, "jump_penalty"] == best["jump_penalty"]).all()

    # 검증 성과는 검증용 학습창으로 적합 → 검증 구간 온라인 추론 → 0/1 전략 (delay 1, 10bp) 의 Sharpe
    d = res.refit_dates[2]
    row = tun[(tun["refit_date"] == d) & (tun["jump_penalty"] == 10.0)].iloc[0]
    pos, v = X.index.get_loc(d), X.index.get_loc(row["valid_start"])
    lo = max(0, v - 400)
    m, prep = fit_window(X.iloc[lo:v], y.iloc[lo:v], model="jm", cont=False, n_init=3, jump_penalty=10.0)
    proba = infer_online(m, prep, X.iloc[lo:v], X.iloc[v:pos])
    regime = pd.Series(proba.to_numpy().argmax(axis=1), index=proba.index)
    strat = run_0_1_strategy(regime, data, delay=1, cost_buy=0.001, cost_sell=0.001)
    assert row["sharpe"] == pytest.approx(performance_metrics(strat["strat_ret"], strat["rf_ret"])["sharpe"])

    # 테스트 구간은 고른 jump penalty 로 d 직전 학습창 전체를 학습한 결과 (그 값으로 고정한 실행과 같다)
    for d in res.refit_dates[-2:]:
        jp = tun.loc[(tun["refit_date"] == d) & tun["selected"], "jump_penalty"].iloc[0]
        fixed = run_rolling_jm(X, y, jump_penalty=jp, start=d, **FAST)
        seg = fixed.regimes[fixed.regimes["refit_date"] == d]
        pd.testing.assert_frame_equal(res.regimes.loc[seg.index], seg)


def test_dynamic_tuning_is_causal():
    """재추정 d 의 선택은 d 이전 데이터만 쓴다: d 부터 수익률을 바꿔도 d 까지의 검증 성과 · 선택은 그대로."""
    _, ret, _ = simulate()
    cfg = PipelineConfig(input="d.csv", dynamic=True, dynamic_jump_penalty=DYN_JP, **FAST).validate()
    data, X, y = _dyn_inputs(ret)
    t1 = DynamicTuner(cfg, data)
    r1 = run_rolling_jm(X, y, tuner=t1, **FAST)
    cut = r1.refit_dates[3]
    ret2 = ret.copy()
    ret2.loc[cut:] = -3 * ret2.loc[cut:] + 0.002
    data2, X2, y2 = _dyn_inputs(ret2)
    t2 = DynamicTuner(cfg, data2)
    run_rolling_jm(X2, y2, tuner=t2, **FAST)
    h1, h2 = t1.history_frame(), t2.history_frame()
    pd.testing.assert_frame_equal(h1[h1["refit_date"] <= cut], h2[h2["refit_date"] <= cut])
    assert not np.allclose(h1.loc[h1["refit_date"] > cut, "score"], h2.loc[h2["refit_date"] > cut, "score"])


def test_run_pipeline_dynamic(files, tmp_path):
    res = run_pipeline.run_pipeline(input=files["asset"], out_dir=str(tmp_path), dynamic=True,
                                    dynamic_jump_penalty=(5.0, 50.0, 150.0), dynamic_valid_months=3, **PIPE_FAST)
    for name in ["dynamic_tuning.csv", "dynamic_params.png", "refit_params.csv", "performance.csv", "strategy.csv"]:
        assert (tmp_path / name).exists(), name
    assert not (tmp_path / "dynamic_mamba_train_log.csv").exists()
    tun = pd.read_csv(tmp_path / "dynamic_tuning.csv", parse_dates=["refit_date", "valid_start", "valid_end"])
    sel = tun[tun["selected"]]
    assert list(sel["refit_date"]) == res["result"].refit_dates and len(tun) == 3 * len(sel)
    assert (tun["valid_start"] >= tun["refit_date"] - pd.DateOffset(months=3)).all()
    assert (tun["valid_end"] < tun["refit_date"]).all()
    # 백테스트는 동적 재추정의 첫 테스트 구간부터
    assert res["strategy"].index[0] >= res["result"].refit_dates[0]
    state = json.loads((tmp_path / "current_state.json").read_text(encoding="utf-8"))
    assert state["jump_penalty"] == sel["jump_penalty"].iloc[-1] and state["valid_metric"] == "sharpe"
    assert state["valid_start"] == sel["valid_start"].iloc[-1].date().isoformat()
    assert "mamba_lr" not in state


def test_dynamic_inference_relative(files, tmp_path):
    res = run_pipeline.run_pipeline(input=files["asset"], out_dir=str(tmp_path), inference=True, dynamic=True,
                                    dynamic_jump_penalty=(5.0, 50.0, 150.0), relative_benchmark=files["bench"],
                                    backtest_ret="relative", dynamic_metric="information_ratio", plots=False,
                                    **PIPE_FAST)
    tun = pd.read_csv(tmp_path / "inference_dynamic_tuning.csv")
    assert len(tun) == 3 and tun["refit_date"].nunique() == 1 and "information_ratio" in tun.columns
    np.testing.assert_allclose(tun["score"], tun["information_ratio"].fillna(0.0))
    summary = pd.read_csv(tmp_path / "inference_summary.csv")
    chosen = tun.loc[tun["selected"], "jump_penalty"].iloc[0]
    assert summary["jump_penalty"].iloc[0] == chosen and res["params"]["jump_penalty"].iloc[0] == chosen
    assert res["regimes"].index[0] == res["result"].refit_dates[0]


def test_dynamic_multi_seed(files, tmp_path):
    """시드마다 따로 고른다. ensemble 모드는 시드별 검증 기록을 seed 열과 함께 모은다."""
    kw = dict(input=files["asset"], seeds=(1, 4), plots=False, dynamic=True, dynamic_jump_penalty=(5.0, 50.0),
              **PIPE_FAST)
    ens = run_pipeline.run_pipeline(out_dir=str(tmp_path / "e"), seed_mode="ensemble", **kw)
    tun = pd.read_csv(tmp_path / "e" / "ensemble" / "dynamic_tuning.csv")
    assert sorted(tun["seed"].unique()) == [1, 4]
    both = run_pipeline.run_pipeline(out_dir=str(tmp_path / "b"), seed_mode="both", **kw)
    pd.testing.assert_frame_equal(ens["ensemble"]["regimes"], both["ensemble"]["regimes"])
    seed4 = pd.read_csv(tmp_path / "b" / "seed_4" / "dynamic_tuning.csv")
    pd.testing.assert_frame_equal(tun[tun["seed"] == 4].drop(columns="seed").reset_index(drop=True), seed4)


def test_dynamic_best_seed(files, tmp_path):
    """--seed-mode best (jm): 재추정마다 각 시드가 고른 후보의 직전 검증 구간 Sharpe 가 가장 큰 시드 하나로 다음
    구간을 예측한다. 고른 시드의 테스트 구간 국면은 그 시드 실행의 국면 그대로다."""
    kw = dict(input=files["asset"], seeds=(1, 4, 6), plots=False, dynamic=True, dynamic_jump_penalty=(5.0, 50.0),
              **PIPE_FAST)
    res = run_pipeline.run_pipeline(out_dir=str(tmp_path / "ib"), seed_mode="individual,best", **kw)
    best = res["best"]
    sel = best["seed_selection"]
    score = pd.DataFrame({s: r["dynamic_tuning"][r["dynamic_tuning"]["selected"]].set_index("refit_date")["score"]
                          for s, r in res["seed_results"].items()}).loc[sel.index]
    assert list(sel["selected_seed"]) == [score.columns[i] for i in np.argmax(score.to_numpy(), axis=1)]
    for d, row in sel.iterrows():
        seed_reg = res["seed_regimes"][row["selected_seed"]]
        seg = seed_reg[seed_reg["refit_date"] == d]
        np.testing.assert_allclose(best["regimes"].loc[seg.index, "prob_1"], seg["prob_1"])
        tun = res["seed_results"][row["selected_seed"]]["dynamic_tuning"]
        assert row["jump_penalty"] == tun.loc[tun["selected"] & (tun["refit_date"] == d), "jump_penalty"].iloc[0]
    assert res["current_state"]["selected_seed"] == sel["selected_seed"].iloc[-1]
    table = res["seed_performance"]
    assert {"seed_1", "mean", "best", "Buy & Hold"} <= set(table.index) and "ensemble" not in table.index
    assert (tmp_path / "ib" / "best" / "dynamic_valid_regimes.csv").exists()
    # best 만 (개별 실행 없이) 돌려도 같은 결과, 시드별 검증 기록은 best/ 에 모은다
    only = run_pipeline.run_pipeline(out_dir=str(tmp_path / "b"), seed_mode="best", **kw)
    pd.testing.assert_frame_equal(only["best"]["regimes"], best["regimes"])
    assert sorted(pd.read_csv(tmp_path / "b" / "best" / "dynamic_tuning.csv")["seed"].unique()) == [1, 4, 6]
    assert not (tmp_path / "b" / "seed_1").exists() and only["seed_performance"] is None


def test_dynamic_best_top_k_seeds(files, tmp_path):
    """--seed-mode best --best-k 2: 재추정마다 직전 검증 구간 Sharpe 상위 두 시드의 상태 확률을 평균한 국면으로 다음
    구간을 예측한다 (--ensemble-bear-vote 는 고른 두 시드의 bear 표 비율)."""
    seeds = (1, 4, 6)
    kw = dict(input=files["asset"], seeds=seeds, plots=False, dynamic=True, dynamic_jump_penalty=(5.0, 50.0),
              **PIPE_FAST)
    res = run_pipeline.run_pipeline(out_dir=str(tmp_path / "ib"), seed_mode="individual,best", best_k=2,
                                    ensemble_bear_vote=0.5, **kw)
    best, regs = res["best"], res["seed_regimes"]
    sel = best["seed_selection"]
    score = pd.DataFrame({s: r["dynamic_tuning"][r["dynamic_tuning"]["selected"]].set_index("refit_date")["score"]
                          for s, r in res["seed_results"].items()})
    assert sel.index.nunique() == len(pd.unique(regs[1]["refit_date"]))
    for d, g in sel.groupby(level=0):
        top = sorted(seeds, key=lambda s: -score.at[d, s])[:2]  # 같은 점수면 앞 시드
        assert list(g["rank"]) == [1, 2] and list(g["selected_seed"]) == top
        np.testing.assert_allclose(g["valid_score"], score.loc[d, top])
        seg = [regs[s][regs[s]["refit_date"] == d] for s in top]
        out = best["regimes"].loc[seg[0].index]
        np.testing.assert_allclose(out["prob_1"], (seg[0]["prob_1"] + seg[1]["prob_1"]) / 2)
        either_bear = (seg[0]["regime"] == 1) | (seg[1]["regime"] == 1)
        assert (out["regime"] == either_bear.astype(int)).all()  # 두 시드 중 하나만 bear 여도 bear
        assert (out["selected_seeds"] == ",".join(map(str, top))).all()
    assert list(best["regimes"].index) == list(regs[1].index)
    cur = res["current_state"]
    last = sel.loc[sel.index == sel.index[-1]]
    assert cur["best_k"] == 2 and cur["selected_seeds"] == list(last["selected_seed"])
    assert cur["jump_penalty"] == list(last["jump_penalty"]) and cur["bear_vote_threshold"] == 0.5
    assert cur["valid_score"] == pytest.approx(list(last["valid_score"])) and "selected_seed" not in cur
    assert len(best["slots"]) == 2 and len(best["valid_slots"]) == 2
    table = res["seed_performance"]
    assert {"seed_1", "mean", "best", "Buy & Hold"} <= set(table.index)
    vr = pd.read_csv(tmp_path / "ib" / "best" / "dynamic_valid_regimes.csv", parse_dates=["date", "refit_date"])
    assert (vr["date"] < vr["refit_date"]).all() and {"selected_seeds", "regime_rank2"} <= set(vr.columns)
    # best 만 (개별 실행 없이) 돌려도 같은 결과
    only = run_pipeline.run_pipeline(out_dir=str(tmp_path / "b"), seed_mode="best", best_k=2, ensemble_bear_vote=0.5,
                                     **kw)
    pd.testing.assert_frame_equal(only["best"]["regimes"], best["regimes"])
    pd.testing.assert_frame_equal(only["best"]["seed_selection"], sel)


def test_cli_dynamic(files, tmp_path):
    base = [files["asset"], "--discrete", "--train-window", "400", "--min-train", "250", "--n-init", "2",
            "--delays", "1", "--no-plots", "-q"]
    assert run_pipeline.main([*base, "--out", str(tmp_path / "dyn"), "--dynamic", "--dynamic-jump-penalty",
                              "5,50"]) == 0
    cfg = json.loads((tmp_path / "dyn" / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["dynamic"] is True and cfg["dynamic_jump_penalty"] == [5.0, 50.0]
    assert (cfg["dynamic_valid_months"], cfg["dynamic_metric"]) == (6, "sharpe")
    assert "jump_penalty" in pd.read_csv(tmp_path / "dyn" / "refit_params.csv").columns
    # 일반 실행은 그대로
    assert run_pipeline.main([*base, "--out", str(tmp_path / "plain")]) == 0
    assert not (tmp_path / "plain" / "dynamic_tuning.csv").exists()
    assert "jump_penalty" not in pd.read_csv(tmp_path / "plain" / "refit_params.csv").columns
    for bad in (["--dynamic"], ["--dynamic-jump-penalty", "5,50"], ["--dynamic", "--dynamic-lr", "1e-4,1e-3"],
                ["--dynamic", "--dynamic-jump-penalty", "5,50", "--dynamic-valid-months", "60"]):  # 검증 데이터 부족
        assert run_pipeline.main([*base, "--out", str(tmp_path / "bad"), *bad]) == 1, bad


def test_dynamic_blend_config():
    sep = PipelineConfig(input="d.csv", encoder="mamba", mamba_targets=("return", "mdd"), separate=True, dynamic=True)
    with pytest.raises(ValueError, match="2개 이상"):
        sep.validate()  # 균등 비중 하나뿐이고 jump penalty · lr 후보도 없음
    two = dataclasses.replace(sep, separate_weights=((0.3,), (0.7,))).validate()
    assert two.dynamic_blend
    child = run_pipeline._target_cfg(two, 0, "x")
    assert child.dynamic and child.dynamic_blend_target and not child.dynamic_blend
    child.validate()  # 타깃 실행은 후보가 1개여도 검증 구간 국면을 만든다
    lr_only = dataclasses.replace(sep, dynamic_lr=(1e-4, 1e-3)).validate()  # 비중 후보 1개면 비중은 고정
    assert not lr_only.dynamic_blend and not run_pipeline._target_cfg(lr_only, 0, "x").dynamic_blend_target
    assert not dataclasses.replace(two, dynamic=False).validate().dynamic_blend  # --dynamic 없으면 고정 비중만
    with pytest.raises(ValueError, match="dynamic"):
        PipelineConfig(input="d.csv", dynamic_blend_target=True).validate()


def test_dynamic_blend_picks_weights_on_validation(tmp_path):
    """재추정마다 직전 검증 구간에서 타깃별 검증 확률을 비중 후보마다 섞어 백테스트하고, 가장 좋은 비중으로
    테스트 구간을 섞는다."""
    idx = pd.bdate_range("2020-01-01", "2021-12-31")
    ret = pd.Series(np.random.default_rng(0).choice([0.01, -0.02], len(idx)), index=idx)
    data = pd.DataFrame({"asset_ret": ret, "rf_ret": 0.0}, index=idx)
    d1, d2 = pd.Timestamp("2021-01-01"), pd.Timestamp("2021-07-01")
    perfect = (ret.shift(-1) < 0).astype(int)  # 다음 날 손실이면 bear: delay 1 에서 손실만 피한다

    def frame(prob_bear, index, refit):
        p = pd.Series(prob_bear, index=index, dtype=float)
        return pd.DataFrame({"regime": (p > 0.5).astype(int), "prob_0": 1 - p, "prob_1": p, "refit_date": refit})

    test = idx[idx >= d1]
    refit = np.where(test < d2, d1, d2)
    members = {"a": frame(0.2, test, refit), "b": frame(0.9, test, refit)}  # 섞은 prob_1 로 고른 비중을 알 수 있다
    v1, v2 = idx[(idx >= "2020-07-01") & (idx < d1)], idx[(idx >= d1) & (idx < d2)]
    valid = {"a": pd.concat([frame(perfect[v1], v1, d1), frame(1 - perfect[v2], v2, d2)]),  # 첫 검증에서만 a 가 맞음
             "b": pd.concat([frame(1 - perfect[v1], v1, d1), frame(perfect[v2], v2, d2)])}
    cfg = PipelineConfig(input="d.csv", encoder="mamba", mamba_targets=("return", "mdd"), separate=True, dynamic=True,
                         separate_weights=((1.0, 0.0), (0.5, 0.5), (0.0, 1.0))).validate()
    reg, tun = run_pipeline.dynamic_blend(cfg, members, valid, {"a": 0, "b": 1}, data, ["return", "mdd"])

    assert len(tun) == 6 and list(tun["valid_start"].unique()) == [v1[0], v2[0]]
    sel = tun[tun["selected"]].set_index("refit_date")
    assert list(sel["w_return"]) == [1.0, 0.0] and list(sel["w_mdd"]) == [0.0, 1.0]
    assert sel.loc[d1, "score"] == pytest.approx(score_regimes(cfg, data, perfect[v1])[0])
    # 0.5/0.5 는 확률이 0.5 로 같아 늘 bull (= 그 구간 Buy & Hold)
    half = tun[(tun["refit_date"] == d1) & (tun["w_return"] == 0.5)].iloc[0]
    assert half["score"] == pytest.approx(score_regimes(cfg, data, pd.Series(0, index=v1))[0])
    np.testing.assert_allclose(reg["prob_1"], np.where(reg.index < d2, 0.2, 0.9))
    np.testing.assert_allclose(reg["w_return"], np.where(reg.index < d2, 1.0, 0.0))
    assert reg.index.equals(test) and list(reg.columns[:6]) == ["regime", "label", "prob_0", "prob_1", "refit_date",
                                                                "w_return"]
    assert os.path.exists(plotting.plot_dynamic_blend(tun, ["return", "mdd"], "sharpe", str(tmp_path / "w.png")))
