# Regime Mamba

Mamba(선택적 상태공간 모델)로 시계열 피처를 압축하고 Jump Model로 bull/bear 국면을 나누는 금융 국면 탐지 모델.

![Regime Mamba Architecture](./architecture.png)

## 구조

```
run_pipeline.py          진입점 (CLI · run_pipeline() · run_inference())
regime_jm/
  data_io.py             1) 입력 로드·정제 → 초과수익률 (+ 벤치마크 상대수익률 rel_ret)
  features.py            2) 피처 세트 (paper / example / extra) + 사용자 변수 변환
  macro.py                  (--macro) 대표 글로벌 매크로 변수 카탈로그 (달러 인덱스 · VIX · 풋/콜 비율 · 금리 · 신용 등)
  mamba_encoder.py          (--encoder mamba) 피처 시퀀스 → Mamba hidden 벡터
  rolling.py             3) 1·7월 재추정 + 사이 구간 온라인 추론 (Jump Model)
  dynamic.py                (--dynamic) 재추정마다 직전 6개월 검증 구간으로 jump penalty · learning rate 선택
  sparse_pin.py             Sparse Jump Model (피처 고정 지원, jump-models-application 과 같은 lasso)
  backtest.py            4) 0/1 전략 백테스트 · 성과 · 거래 지연 로버스트니스
  hmm_benchmark.py       5) Gaussian HMM 벤치마크 (--hmm)
  weights.py             6) sjm 피처 가중 비중
  regime_episodes.py        bear 에피소드 · 유사 국면 · 종료 시나리오
  plotting.py            7) 그림
regime_mamba/
  models/mamba_model.py  Mamba 백본 (TimeSeriesMamba, --encoder mamba 가 사용)
  models/e2e_regime_mamba.py, train/e2e_train.py, config/e2e_config.py
                         End-to-End Regime Mamba (Mamba + 미분 가능한 jump penalty 로 국면을 직접 학습)
  data/, evaluate/       E2E 용 데이터셋 · 롤링 윈도우 · 스무딩 비교
scripts/e2e_backtest.py  E2E 롤링 백테스트 진입점
scripts/compare_jm_app.py  jump-models-application 과 결과 비교 (아래 절)
run_dual_regime.py       Dual-regime 자산배분 진입점 (아래 절, regime_jm 을 자산마다 사용)
dual_regime/             universe · config · forecast · selection · portfolio · metrics · pipeline · plotting
scripts/download_dual_regime_data.py   dual-regime 유니버스 무료 데이터 (Yahoo Finance · FRED)
tests/                   인과성·파이프라인 테스트
```

## 실행

```bash
python run_pipeline.py data.csv                                        # 피처 → Jump Model
python run_pipeline.py data.csv --encoder mamba --device cuda:0        # 피처 → Mamba → Jump Model
python run_pipeline.py data.csv --encoder mamba --model sjm --feature-set extra --hmm
python run_pipeline.py --input data.xlsx --outdir out --feature-set extra --model sjm --max-feats 5 \
    --remove-series var --remove-series DD --pin-feature sortino_20 --centroid-distance --no-cont   # jump-models-application 옵션 이름 그대로
python run_pipeline.py sector.csv --relative-benchmark kospi.csv --backtest-ret relative
python run_pipeline.py data.csv --extra-features macro.csv:VIX:log macro.csv:USDKRW:logdiff
python run_pipeline.py data.csv --macro DXY VIX T10Y2Y CREDIT --macro-file macro.csv   # 카탈로그 매크로 변수 (아래 절)
python run_pipeline.py data.csv --inference                            # 현재 반기만 추론
python run_pipeline.py data.csv --encoder mamba --n-seeds 5            # 시드 0~4: 개별 성과 평균 + 앙상블
python run_pipeline.py data.csv --encoder mamba --n-seeds 20 --seed-workers 8   # 시드 8개씩 동시에 실행
python run_pipeline.py data.csv --encoder mamba --mamba-horizons 1,5,20  # 다음 날·1주·1달 수익률을 동시에 예측하며 학습
python run_pipeline.py data.csv --encoder mamba --mamba-horizons 1,5,20 --mamba-loss-weights 0.5,0.25,0.25  # 손실 가중치
python run_pipeline.py data.csv --encoder mamba --mamba-horizons 5,20 --mamba-targets vol,mdd  # 1주·1달 변동성·MDD
python run_pipeline.py data.csv --encoder mamba --mamba-targets return,mdd --separate --separate-weights 0.3 0.5 0.7  # 따로 학습 → 비중별로 섞기
python run_pipeline.py data.csv --encoder mamba --feature-set example --mamba-targets return,mdd --separate \
    --separate-features mdd=DD-log,sortino_20 return=ret,sortino   # 타깃마다 다른 입력 피처
python run_pipeline.py data.csv --encoder mamba --mamba-targets return,mdd --separate \
    --separate-jump-penalty return=80 mdd=30                        # 타깃마다 다른 jump penalty
python run_pipeline.py data.csv --encoder mamba --mamba-targets return,mdd --mamba-horizons 1,5,20 --separate \
    --separate-loss-weights return=0.5,0.25,0.25 mdd=1,1,2           # 타깃마다 다른 손실 가중치
python run_pipeline.py data.csv --dynamic --dynamic-jump-penalty 10,30,50,100   # 직전 6개월 검증으로 jump penalty 선택
python run_pipeline.py data.csv --encoder mamba --dynamic --dynamic-jump-penalty 10,30,50,100 \
    --dynamic-lr 1e-4,5e-4,1e-3                                       # jump penalty · learning rate 동시 선택
python run_pipeline.py data.csv --encoder mamba --mamba-targets return,mdd --separate \
    --separate-weights 0 0.25 0.5 0.75 1 --dynamic --dynamic-lr 1e-4,5e-4,1e-3   # 섞는 비중도 재추정마다 선택
python run_pipeline.py data.csv --encoder mamba --n-seeds 20 --dynamic --seed-mode best   # 직전 6개월 검증 최고 시드 하나로 예측
python run_pipeline.py data.csv --encoder mamba --n-seeds 20 --dynamic --dynamic-jump-penalty 10,50,100 \
    --seed-mode both,best --seed-workers 8                           # 시드 × jump penalty 선택, 개별 · 앙상블과 비교
python run_pipeline.py data.csv --encoder mamba --n-seeds 20 --dynamic --seed-mode ensemble,best \
    --best-k 5                                                        # 재추정마다 검증 상위 5개 시드의 확률 평균으로 예측
```

`--encoder`는 Jump Model 앞에 붙는 단계일 뿐이라, 아래 데이터·피처·모델·재추정·백테스트 옵션은 `--encoder none`과 `mamba`에서 똑같이 동작합니다.

## 옵션

| 단계 | 옵션 (기본값) |
|---|---|
| 데이터 | `--date-col/--close-col/--rf-col` (자동 인식), `--rf-unit annual_pct`, `--rf-const`, `--rf-lag 1`, `--relative-benchmark`, `--signal-ret auto`, `--start/--end` |
| 피처 | `--feature-set paper\|example\|extra\|minimalist\|none` (minimalist = ret · DD-log · sortino × half-life 1·5·10·21 의 12개), `--extra-features 파일:열:변환`, `--macro NAME[=열][:변환]`, `--macro-file`, `--list-macro`, `--remove-series`, `--use-features`, `--warmup 252` |
| 인코더 | `--encoder none\|mamba`, `--device auto\|cuda\|cuda:N`, `--mamba-seq-len 60`, `--mamba-warmup-context`, `--mamba-d-model 8`, `--mamba-d-state 32`, `--mamba-d-conv 4`, `--mamba-expand 2`, `--mamba-layers 4`, `--mamba-dropout 0.1`, `--mamba-epochs 100`, `--mamba-patience 10`, `--mamba-batch-size 1024`, `--mamba-lr 5e-4`, `--mamba-valid-frac 0.2`, `--mamba-horizons 1`, `--mamba-targets return`, `--mamba-loss-weights`, `--separate`, `--separate-weights`, `--separate-features`, `--separate-jump-penalty`, `--separate-loss-weights` |
| 모델 | `--model jm\|sjm`, `--discrete`, `--n-states 2`, `--jump-penalty 50`, `--max-feats`, `--pin-features`, `--n-init 10`, `--clip-mul 3`, `--centroid-distance` |
| 재추정 | `--train-window 3000`, `--min-train 500`, `--refit-months 1,7`, `--oos-start` |
| 동적 학습 | `--dynamic`, `--dynamic-jump-penalty`, `--dynamic-lr`, `--dynamic-valid-months 6`, `--dynamic-metric sharpe\|sortino\|calmar\|cagr\|information_ratio` |
| 백테스트 | `--delay 1`, `--delays 1,2,3,5,10`, `--min-cash 0`, `--max-cash 1`, `--cost-bps 10`, `--backtest-ret absolute\|relative` |
| 여러 시드 | `--n-seeds 1` (`--seed`부터 연속), `--seeds 0,1,2,3,4`, `--seed-mode ensemble\|individual\|both\|best` (both, 콤마로 여러 개), `--best-k 1`, `--ensemble-bear-vote 0.4`, `--seed-workers 1`, `--seed-devices cuda:0,cuda:1` |
| HMM | `--hmm`, `--hmm-states 2`, `--hmm-refit 21`, `--hmm-median 5` |

- 피처 세트: `paper` = DD-log_10, sortino_20, sortino_60 / `example` = ret·DD-log·sortino × 5·20·60일 (9개) / `extra` = jump-models-application 의 `--feature-set extra` 와 같은 35개 (아래).
- `extra` (35개, 열 이름 · 순서 · 계산식이 jump-models-application 과 같음): `ret_h` · `sortino_h` (EWM 반감기 5·20·60), `ret-simple` · `ret-log` · `ret-abs` · `ret-sq` · `ret-cumlog` (일간 수익률 · 로그 · 절대값 · 제곱 · 누적 로그), `std_w` · `var_w` · `mad_w` · `rms_w` (롤링 5·20·60일), `vol-log_h` · `vol-chg_h` (log EWMA 변동성과 h일 변화), `vol-ratio_5-20` · `vol-ratio_20-60` (log 변동성 차), `DD_h` (EWM downside deviation, 반감기 5·10·20·60, 로그 없이).
- `--remove-series`: 계열 이름(`var` = `var_5,var_20,var_60`, `DD` = `DD_5..DD_60`, `vol-ratio`, `ret-cumlog`) 또는 피처 이름(`rms_60`)을 받습니다. 여러 번 줘도(`--remove-series var --remove-series DD`) 한 번에 줘도(`--remove-series var DD`) 됩니다. 예: jump-models-application 명령의 `--remove-series var ret-cumlog ret-sq ret-abs ret-simple ret-log vol-chg vol-ratio rms_60 mad_60 std_60 DD ret_60` 은 `extra` 에서 `ret_5, sortino_5, ret_20, sortino_20, sortino_60, std_5, mad_5, rms_5, std_20, mad_20, rms_20, vol-log_5, vol-log_20, vol-log_60` 14개를 남깁니다 (`--encoder mamba` 에서도 이 14개가 Mamba 입력).
- 사용자 변수 변환: `none, log, diff_n, pct_n, logdiff_n, zscore_w, ewm_hl, lag_n` (`+`로 연결).
- `--macro DXY VIX PCR`: 대표 글로벌 매크로 변수를 이름으로 고릅니다 (열 자동 인식 · 기본 변환, 아래 [글로벌 매크로 변수](#글로벌-매크로-변수---macro) 절). `--extra-features`와 함께 쓸 수 있고, 만든 피처는 `--use-features`·`--separate-features`로 고를 수 있습니다.
- `--use-features sortino DD_20 VIX[log]`: 만든 피처(`--feature-set` · `--extra-features`, `--remove-series` 뒤) 중 이 피처만 모델 입력으로 씁니다(기본: 전부). 정확한 이름(`sortino_20`, `VIX[log]`) 또는 계열 이름(`sortino` = `sortino_5,sortino_20,sortino_60`)을 공백이나 콤마로 주고, 열 순서는 원래 순서를 따릅니다. 없는 이름이면 사용 가능한 피처 목록과 함께 오류가 납니다. 결측 행은 고른 피처로만 판단하므로, 늦게 시작하는 사용자 변수를 고르지 않으면 그 앞 날짜도 씁니다. `--encoder none`(jm/sjm)과 `mamba` 모두에서 동작하며, `sjm`의 `--pin-features`는 고른 피처 안에 있어야 합니다.
- 상태 0 = bull, 마지막 상태 = bear. 0/1 전략은 bear일 때 현금(`relative`면 벤치마크)을 보유합니다.
- `--model sjm` (Sparse Jump Model): 재추정마다 BCSS 로 피처 가중치를 정하고 lasso 제약 `‖w‖₁ ≤ √max_feats` 로 정보 없는 피처를 0 으로 만듭니다. jump penalty 는 내부에서 `1/√피처 수` 로 줄어듭니다. 가중치는 `feat_weights.csv`(재추정 × 피처, 0 = 탈락), 유형 · 계열 · 기간별 비중은 `weight_groups*.csv` 에 남습니다.
  - `--max-feats K`: 유효 피처 수 κ² (기본: 피처 수의 절반, 최소 2). 고정 피처 수보다 작으면 그 수로, 피처 수보다 크면 피처 수로 맞춥니다 (경고).
  - `--pin-features sortino_20` (= `--pin-feature`, 여러 번 가능): 재추정마다 꼭 남길 피처 / 계열. 고정 피처가 없을 때와 같은 lasso 임계값을 구한 뒤 고정 피처만 임계값에서 빼 자기 BCSS 만큼의 가중치를 줍니다 (BCSS 가 0 이면 최대값의 0.001 배). jump-models-application 의 `--pin-feature` 와 같은 계산이라, 고정한 피처가 원래 탈락할 피처였다면 `‖w‖₁` 이 상한을 조금 넘습니다.
- `--encoder mamba`: 재추정마다 학습창으로 Mamba를 새로 학습하고(시퀀스 → 다음 날 수익률, MSE, 뒤쪽 `--mamba-valid-frac`로 early stopping), 각 날짜의 마지막 hidden 벡터 `h_0..`를 Jump Model 입력으로 씁니다. mamba-ssm은 CUDA 전용이라 GPU가 없으면 시작 단계에서 에러로 끝납니다. `--pin-features`는 쓸 수 없습니다.
- `--mamba-horizons 1,5,20`: Mamba 출력을 horizon 수만큼 늘려 다음 날·5거래일·20거래일 뒤까지의 수익률(t+1..t+h 일별 신호 수익률의 합, 학습창의 h일 수익률 표준편차로 나눔)을 동시에 예측하도록 학습합니다(기본: horizon별 MSE의 평균, `--mamba-loss-weights`로 가중합). 타깃이 모두 재추정일 이전인 시퀀스만 쓰고, 학습 타깃이 검증 구간과 겹치지 않게 학습·검증 사이 `max(h)-1`개 시퀀스를 버립니다. Jump Model 입력은 여전히 hidden 벡터이며, `mamba_train_log.csv`에 horizon별 검증 손실 `valid_loss_h<h>`가 추가됩니다. 기본값 `1`은 기존(다음 날만 예측)과 같습니다.
- `--mamba-targets return,vol,mdd`: 수익률 대신(또는 함께) 예측할 값입니다. 각 타깃 × `--mamba-horizons`가 출력이 됩니다.
- `--mamba-loss-weights 0.5,0.25,0.25`: 출력별 MSE를 단순 평균하는 대신 가중합합니다. horizon 수만큼 주면 horizon별 가중치(타깃이 여러 개면 모든 타깃에 같은 가중치)이고, 타깃 × horizon 수만큼 주면 출력별 가중치(타깃 → horizon 순서, 예: `--mamba-targets return,vol --mamba-horizons 5,20`이면 return_h5, return_h20, vol_h5, vol_h20)입니다. 합으로 나눠 정규화하므로 `2,1,1`도 `0.5,0.25,0.25`와 같습니다. 0 이상이어야 하며, early stopping의 검증 손실(`mamba_train_log.csv`의 `valid_loss`)도 같은 가중합입니다. 출력별 검증 손실 `valid_loss_<출력>`은 가중치 없이 그대로 기록됩니다.
  - `return`: t+1..t+h 일 신호 수익률 합, 학습창의 h일 값 표준편차로 나눔 (기본).
  - `vol`: t+1..t+h 일 실현 변동성 `sqrt(mean(r²))` (일간 단위), 학습창의 h일 값으로 표준화.
  - `mdd`: t일 종가에서 시작한 `(1+r)` 복리 경로의 최대 낙폭 `1 - min(W/이전 고점)` (0 이상), 학습창의 h일 값으로 표준화.
  - 여러 타깃이면 `mamba_train_log.csv`의 검증 손실 열이 `valid_loss_<타깃>_h<h>`입니다.
- `--separate`: `--mamba-targets`의 타깃을 한 Mamba로 함께 학습하지 않고, 타깃마다 그 타깃만 예측하는 Mamba → Jump Model을 따로 돌린 뒤(`target_<타깃>/`, 각자 일반 실행과 같은 결과 파일) 날짜마다 상태 확률을 비중대로 섞어 국면을 정합니다: `prob = Σ 비중 × (그 타깃의 시드 평균 상태 확률)`, argmax가 국면입니다. 상태 순서는 모든 모델이 같은 규칙(0 = bull, 마지막 = bear)이라 바로 섞을 수 있습니다.
  - `--separate-weights 0.7,0.3 0.5,0.5`: 섞을 비중 목록입니다. 비중마다 타깃 수만큼 콤마로 주고(`--mamba-targets` 순서, 합으로 정규화), 타깃이 2개면 첫 타깃 비중 하나만 줘도 됩니다(`0.3` = `0.3,0.7`). 여러 개 주면 학습은 한 번만 하고 비중마다 결과를 `blend_<이름>/`(예: `blend_return0.7_mdd0.3/`)에 저장합니다. 기본은 균등 비중 하나입니다.
  - `separate_performance.csv`에 타깃 단독(`return`, `mdd`)과 비중별 결과가 `w_<타깃>` 열과 함께 한 표로 정리되고, `separate_current_state.csv`에 각각의 현재 국면이, `separate_cumret.png`에 누적수익률이 함께 그려집니다. 비중 `1`(또는 `0`)은 타깃 단독 행과 같아 따로 폴더를 만들지 않습니다.
  - 여러 시드(`--n-seeds`)와 함께 쓰면 타깃마다 시드 실행을 그대로 하고(`target_<타깃>/seed_<s>/`, `ensemble/`), 섞을 때는 타깃 비중을 그 타깃의 시드 수로 나눠 시드별 확률에 줍니다. `--seed-mode`에 `best`가 있으면 시드 평균 대신 타깃마다 재추정별로 고른 검증 최고 시드의 확률을 섞습니다(`target_<타깃>/best/`, 모델별 국면 열 `regime_<타깃>_best`, `--best-k K`면 상위 K개 시드에 타깃 비중을 K로 나눠 `regime_<타깃>_best1`..`best<K>`; `--dynamic`의 비중 선택도 고른 시드의 검증 구간 확률로 합니다). `--ensemble-bear-vote X`를 주면 비중으로 가중한 bear 표 비율(`bear_vote`)이 X 이상인 날을 bear로 삼습니다(시드가 하나여도 사용 가능). `--inference`와 함께 쓰면 현재 반기 국면만 섞습니다.
  - `--separate-features mdd=a,b,c return=b,c,d`: 타깃마다 Mamba에 넣을 입력 피처를 따로 정합니다. `타깃=피처,피처` 형식(`타깃:피처,..`도 가능)으로 타깃마다 하나씩 주고, 피처는 `--feature-set` · `--extra-features`로 만든(`--remove-series` 뒤) 피처 중에서 정확한 이름(`sortino_20`, `VIX[log]`) 또는 계열 이름(`sortino` = `sortino_5,sortino_20,sortino_60`)으로 고릅니다. 이름이 없으면 사용 가능한 피처 목록과 함께 오류가 납니다. 주지 않은 타깃은 `--use-features`(없으면 피처 전부)를 씁니다. `--separate-features`는 `--use-features`와 상관없이 전체 피처에서 고릅니다. 각 타깃의 `target_<타깃>/features.csv`에 실제 입력이, `run_config.json`의 `use_features`에 고른 이름이 남습니다.
    - 결측 행은 그 타깃이 고른 피처로만 판단하므로(예: 늦게 시작하는 사용자 변수를 안 쓰는 타깃은 그 앞 날짜도 사용) 타깃마다 시작일·재추정일이 다를 수 있고, 섞을 때는 모든 타깃에 있는 날짜만 씁니다.
  - `--separate-jump-penalty return=80 mdd=30`: 타깃마다 Jump Model의 jump penalty를 따로 정합니다. `타깃=값` 형식(`타깃:값`도 가능)으로 타깃마다 하나씩 주고(0 이상), 주지 않은 타깃은 `--jump-penalty`를 씁니다. 각 타깃의 `target_<타깃>/run_config.json`의 `jump_penalty`에 실제 값이 남습니다.
  - `--separate-loss-weights return=0.5,0.25,0.25 mdd=1,1,2`: 타깃마다 Mamba의 horizon별 MSE 가중치를 따로 정합니다. `타깃=값,값` 형식(`타깃:값,..`도 가능)으로 타깃마다 하나씩, horizon 수만큼 주고(0 이상, 합으로 정규화), 주지 않은 타깃은 `--mamba-loss-weights`(없으면 단순 평균)를 씁니다. 각 타깃의 `target_<타깃>/run_config.json`의 `mamba_loss_weights`에 실제 값이 남습니다.
  - `--mamba-loss-weights`는 horizon 수만큼 주면 각 타깃 모델에 그대로, 타깃 × horizon 수만큼 주면 각 타깃 모델에 자기 몫만 씁니다(`--separate-loss-weights`에 준 타깃은 그쪽이 우선). 타깃은 순서대로 하나씩 학습하며, 시드 병렬(`--seed-workers`)은 타깃마다 적용됩니다.
- `--dynamic`: 재추정마다 테스트 구간 `[d, 다음 재추정)` 직전 `--dynamic-valid-months`(기본 6)개월 `[d - 6개월, d)`를 검증 구간으로 두고, 후보 중 검증 구간 성과가 가장 좋은 jump penalty · Mamba learning rate로 학습합니다.
  1. 후보마다 검증 구간 시작 직전 `--train-window` 행(검증용 학습창)으로 (Mamba →) Jump Model을 학습하고, 검증 구간을 온라인 추론해 같은 설정(`--delay`, 거래비용, `--min-cash/--max-cash`, `--backtest-ret`)의 0/1 전략을 백테스트한 뒤 `--dynamic-metric`(기본 Sharpe)을 잽니다. Mamba는 learning rate 후보마다 한 번만 학습하고(본 학습과 같은 시드), jump penalty 후보는 그 hidden 벡터로 Jump Model만 다시 적합합니다.
  2. 지표가 가장 큰 후보(같으면 후보 목록 앞쪽, lr → jump penalty 순)를 골라, 일반 실행처럼 d 직전 학습창 전체(검증 구간 포함)로 다시 학습해 테스트 구간을 추론합니다. 지표를 계산할 수 없으면(예: 검증 구간 내내 현금이라 변동성 0) 0으로 봅니다.
  - `--dynamic-jump-penalty 10,30,50,100`: jump penalty 후보 (0 이상). 주지 않으면 `--jump-penalty`로 고정합니다.
  - `--dynamic-lr 1e-4,5e-4,1e-3`: (`--encoder mamba`) learning rate 후보 (0 초과). 주지 않으면 `--mamba-lr`로 고정합니다. 둘 중 하나는 후보가 2개 이상이어야 합니다.
  - `--dynamic-metric`: `sharpe`(기본) · `sortino` · `calmar` · `cagr` · `information_ratio`(`--backtest-ret relative`). 클수록 좋은 값으로 고릅니다.
  - 검증용 학습창이 `--min-train` 행보다 짧거나 검증 구간이 20거래일보다 짧은 재추정은 건너뛰므로, 첫 테스트 구간이 일반 실행보다 늦게 시작합니다(기본 설정이면 약 반기). 일반 실행과 같은 구간을 비교하려면 둘 다 `--oos-start`를 주세요.
  - 비용: 재추정마다 Mamba 학습 `lr 후보 수 + 1`번, Jump Model 적합 `lr 후보 수 × jump penalty 후보 수 + 1`번.
  - 여러 시드면 시드마다, `--separate`면 타깃마다(그 타깃 단독 전략의 검증 성과로) 따로 고릅니다. `--seed-mode best`를 주면 **시드도** 검증 구간 성과로 고릅니다(아래 여러 시드의 `best`). `--separate-jump-penalty`와 함께 쓰면 그 타깃의 jump penalty는 고정하고 lr만 고르며, `--dynamic-jump-penalty`와는 함께 쓸 수 없습니다. `--inference`와 함께 쓰면 최근 반기 직전 6개월로 골라 현재 반기만 추론합니다.
  - `--separate`에서 `--separate-weights` 비중이 2개 이상이면 **섞는 비중도** 재추정마다 고릅니다(`blend_dynamic/`). 각 타깃은 고른 후보의 검증 구간 상태 확률(`target_<타깃>/dynamic_valid_regimes.csv`, 검증 구간 시작 전 데이터로만 학습한 모델의 온라인 추론)을 남기고, 재추정 d마다 비중 후보마다 이 확률을 테스트 구간과 같은 방식(타깃 비중을 시드 수로 나눔, `--ensemble-bear-vote`)으로 섞어 검증 구간에서 백테스트한 뒤 `--dynamic-metric`이 가장 큰 비중(같으면 `--separate-weights` 앞쪽)으로 테스트 구간을 섞습니다. 타깃 단독을 후보에 넣으려면 `0`·`1`도 주세요. 비중만 고를 때(`--dynamic-jump-penalty`·`--dynamic-lr` 없음)는 타깃마다 후보 하나로 검증 구간 국면만 만듭니다(재추정마다 Mamba 학습 1번 추가). 고정 비중 결과(`blend_<이름>/`)도 그대로 저장되어 `separate_performance.csv`에서 `dynamic` 행과 비교할 수 있고(`dynamic` 행의 `w_<타깃>`은 시기마다 달라 비움), `separate_current_state.csv`·`blend_dynamic/current_state.json`의 비중은 마지막 재추정에서 고른 값입니다.
- `--centroid-distance` (= `--center-distance`): `regimes.csv`(`--inference`면 `inference_regimes.csv`)에 jump-models-application 의 `--centroid-distance` 와 같은 열을 추가합니다.
  - `dist_bull` · `dist_bear` (상태가 3개 이상이면 `dist_state<k>` 도): 날짜별 상태 중심점까지의 유클리드 거리. 모델이 손실을 재는 공간(학습창 기준 클리핑·표준화, `sjm`이면 피처 가중치를 곱한 공간, `--encoder mamba`면 hidden 벡터)에서 그 반기를 맡은 재추정 모델의 중심점으로 계산합니다. Jump Model의 손실은 `0.5 × dist²`이며, jump penalty 때문에 국면이 항상 가장 가까운 중심점과 일치하지는 않습니다.
  - `dist_bull_pct` · `dist_bear_pct` (0~100): 그 거리가 같은 재추정 학습창 날들의 같은 중심점 거리 중 몇 백분위인지 (이 거리 이하인 날의 비율). 재추정마다 중심점 · 표준화가 달라 원래 거리는 서로 비교하기 어렵지만 백분위는 비교할 수 있습니다 (예: `dist_bear_pct = 5` → 학습창에서 bear 중심에 이만큼 가까웠던 날은 5%).
  - 개별 모델의 값이라 여러 시드 실행에서는 `seed_<s>/`에만 들어가고 앙상블 표에는 없습니다.
- `--rf-lag 1` (기본): t일 초과수익률 · 현금 수익률에 t-1일 무위험금리를 씁니다. `0` 이면 t일 금리 (jump-models-application 의 `excess_ret = ret - rf` 와 같음).
- 여러 시드 (`--n-seeds`/`--seeds`가 2개 이상): 시드는 Jump Model 초기값(`--n-init`)과 Mamba 가중치 초기화·배치 순서를 바꿉니다.
  - `individual`: 시드마다 전체 파이프라인을 `seed_<s>/`에 저장하고, 전략 성과의 평균·표준편차·최소·최대를 `seed_performance.csv`로 정리합니다.
  - `ensemble`: 날짜마다 시드별 상태 확률을 평균해 argmax를 국면으로 삼고(이산형이면 다수결) 한 번 백테스트해 `ensemble/`에 저장합니다. HMM·에피소드 분석은 하지 않습니다.
  - `both`: 둘 다 하며, 앙상블은 개별 실행 결과를 재사용합니다. `seed_performance.csv`에 `ensemble` 행이 함께 들어갑니다.
  - `best`: 재추정마다 시드 중 **검증 성과가 가장 좋은 시드 하나**를 골라, 그 시드의 모델로 다음 재추정 전까지(test 구간)를 예측합니다. 이어 붙인 국면으로 한 번 백테스트해 `best/`에 저장하고, 재추정별로 고른 시드와 모든 시드의 점수를 `best/seed_selection.csv`에 남깁니다. 같은 점수면 앞 시드를 고르고, NaN은 고르지 않습니다. 고르는 데 재추정일 이후 데이터는 쓰지 않습니다.
    - `--dynamic`이면: 각 시드가 그 재추정에서 고른 후보(jump penalty · lr)의 직전 검증 구간(`--dynamic-valid-months`) `--dynamic-metric`(기본 Sharpe, `dynamic_tuning.csv`의 `selected` 행 `score`)이 가장 큰 시드를 고릅니다. 결과적으로 시드 × lr × jump penalty 중 검증 구간 성과가 가장 좋은 조합을 고르는 것과 같고, test 구간은 고른 시드가 학습창 전체로 다시 학습한 모델입니다(검증용 · 본 학습 Mamba는 같은 시드). 시드가 후보라 `--dynamic-jump-penalty`·`--dynamic-lr` 없이도 쓸 수 있고, `--encoder none`(jm/sjm)에서도 됩니다. `seed_selection.csv`에 `valid_score`(+ 시드별 `valid_score_seed<s>`), 고른 시드의 `jump_penalty`·`mamba_lr`·`valid_start`~`valid_end`가, `best/dynamic_valid_regimes.csv`에 고른 시드의 검증 구간 국면이 들어갑니다.
    - `--dynamic`이 아니면 (`--encoder mamba`): 학습창 뒤쪽 `--mamba-valid-frac` 구간의 Mamba early stopping 검증 손실(`mamba_train_log.csv`의 `valid_loss`, `--mamba-loss-weights`를 주면 그 가중합)이 가장 작은 시드를 고릅니다. 시드끼리 검증 구간 · 타깃이 같아 바로 비교할 수 있습니다.
    - 시드마다 끝까지 학습하므로 비용은 다른 시드 모드와 같습니다(`--seed-workers`로 병렬 실행 가능).
    - `--best-k K` (기본 1): 재추정마다 검증 점수 **상위 K개 시드**를 골라, 그 K개 시드의 상태 확률을 `ensemble`과 같은 방식으로 평균해 argmax를 국면으로 삼습니다(이산형이면 다수결). 순위는 위와 같은 점수로 매기고(같으면 앞 시드, NaN은 맨 뒤), 고른 시드는 재추정마다 바뀔 수 있습니다. `--ensemble-bear-vote X`를 주면 고른 K개 시드 중 bear 표 비율이 X 이상인 날을 bear로 삼습니다. K는 시드 수보다 작아야 합니다(모두 고르면 `ensemble`과 같음). 결과 파일은 `best/`에 그대로 저장되며, `regimes.csv`에 평균 확률 · `agreement` · `bear_vote` · 고른 시드 `selected_seeds`(순위 순, 예: `3,7,1,0,4`) · 순위별 국면 `regime_rank<r>`가, `seed_selection.csv`에 재추정일 × 순위(`rank` 1..K)마다 한 행씩 고른 시드와 점수가 들어갑니다. `current_state.json`의 `selected_seeds` · `valid_score`/`valid_loss` · (`--dynamic`) `jump_penalty`·`mamba_lr`는 순위 순 목록입니다. `--separate`면 타깃마다 상위 K개 시드의 확률을 섞습니다(타깃 비중을 K로 나눔, 모델별 국면 열 `regime_<타깃>_best<r>`).
  - 여러 모드를 콤마로 함께 줄 수 있습니다 (예: `ensemble,best`, `both,best` = 개별 + 앙상블 + 검증 최고 시드). 학습은 한 번만 하고 결과를 재사용하며, `individual`이 있거나 `ensemble`과 `best`를 함께 주면 `seed_performance.csv`에 `ensemble` · `best` 행이 함께 들어갑니다.
  - `--ensemble-bear-vote X` (0~1): bear 국면에 더 빨리 반응하도록, bear로 판정한 시드 비율(`bear_vote`)이 X 이상인 날을 앙상블 bear로 삼습니다 (예: `0.4`면 5개 시드 중 2개). 나머지 날은 bear를 뺀 상태 중 평균 확률이 가장 큰 상태입니다. 상태 확률 평균(`prob_k`)은 그대로이고, 국면·전략·`current_state.json`(`bear_vote`, `bear_vote_threshold`)에 반영됩니다.
  - `--inference`와 함께 쓰면 시드별 · 앙상블 · 검증 최고 시드 현재 국면만 저장합니다 (`best/inference_seed_selection.csv`에 최근 재추정에서 고른 시드).
  - `--seed-workers N`: 시드 N개를 별도 프로세스에서 동시에 실행합니다 (기본 1 = 순차). 시드마다 프로세스가 따로라 난수 상태가 섞이지 않고, 결과 파일은 순차 실행과 같습니다. Mamba 모델이 작아 시드 하나로는 GPU를 다 쓰지 못하므로 동시에 돌리면 전체 시간이 줄어듭니다. 프로세스마다 CUDA 컨텍스트(수백 MB)와 학습 메모리가 따로 들므로 `nvidia-smi`로 메모리를 보며 4~8부터 늘려 보세요. 작업 프로세스의 BLAS/OpenMP 스레드는 `CPU 코어 수 / N`개로 제한합니다(`OMP_NUM_THREADS` 등을 직접 지정했으면 그 값 사용). 로그 줄 앞에는 `[seed s]`가 붙습니다.
  - `--seed-devices cuda:0,cuda:1` (`--encoder mamba`): 시드를 목록의 GPU에 돌아가며 배정합니다 (시드 0→cuda:0, 1→cuda:1, 2→cuda:0, …). 지정하지 않으면 모든 시드가 `--device`를 씁니다.

## 출력 (`--out`, 기본 `out/`)

| 파일 | 내용 |
|---|---|
| `regimes.csv` | 날짜별 국면·상태 확률·재추정일 (`--centroid-distance`면 중심점 거리 `dist_bull` · `dist_bear` 와 학습창 백분위 `dist_bull_pct` · `dist_bear_pct`) |
| `refit_params.csv` | 재추정 × 상태별 중심점, 연율 수익률·변동성, stay_prob |
| `strategy.csv`, `performance.csv`, `delay_robustness.csv` | 전략 일별 내역, 성과, 지연별 성과 |
| `feat_weights.csv`, `weight_groups*.csv` | (sjm) 피처 가중치와 그룹별 비중 |
| `regime_episodes.csv`, `similar_episodes.csv`, `length_scenarios.csv` | 에피소드, 유사 국면, 종료 시나리오 |
| `hmm_regimes.csv`, `model_comparison.csv` | (--hmm) HMM 비교 |
| `mamba_train_log.csv` | (--encoder mamba) 재추정별 epoch, train/valid loss (출력이 여러 개면 `valid_loss_h<h>` 또는 `valid_loss_<타깃>_h<h>`, `--dynamic`이면 고른 `mamba_lr`) |
| `dynamic_tuning.csv`, `dynamic_mamba_train_log.csv`, `dynamic_valid_regimes.csv`, `dynamic_params.png` | (--dynamic) 재추정 × 후보(`mamba_lr`, `jump_penalty`)별 검증 구간(`valid_start`~`valid_end`) 성과 `score`(= `--dynamic-metric`)·Sharpe·CAGR·MDD 등과 고른 후보 `selected`, 검증용 Mamba 학습 기록, 고른 후보의 검증 구간 국면·상태 확률, 고른 값 추이 그림. 고른 값은 `refit_params.csv`의 `jump_penalty`·`mamba_lr` 열과 `current_state.json`에도 남습니다 |
| `blend_dynamic/` | (--dynamic --separate, 비중 2개 이상) 재추정마다 고른 비중으로 섞은 결과: `regimes.csv`(그 날 쓴 비중 `w_<타깃>`), `dynamic_tuning.csv`(재추정 × 비중 후보별 검증 성과, `selected`), `dynamic_weights.png`, 전략·성과 파일 |
| `current_state.json`, `run_config.json`, `*.png` | 현재 국면, 실행 설정, 그림 |
| `seed_<s>/`, `seed_performance.csv`, `seed_current_state.csv` | (여러 시드 · individual) 시드별 결과, 시드별 성과와 평균·표준편차, 시드별 현재 국면 |
| `target_<타깃>/`, `blend_<이름>/`, `separate_performance.csv`, `separate_current_state.csv`, `separate_cumret.png` | (--separate) 타깃별 실행 결과, 비중별 섞은 결과(`regimes.csv`에 섞은 확률 `prob_k`, 타깃별 확률 `prob_k_<타깃>`, 모델별 국면 `regime_<타깃>[_seed<s>]`, `agreement`, `bear_vote`), 타깃 단독 · 비중별 성과 비교표와 현재 국면 |
| `ensemble/` | (여러 시드 · ensemble) `regimes.csv`(평균 확률, `agreement`, `bear_vote`, `regime_seed<s>`), `strategy.csv`, `performance.csv`, `delay_robustness.csv`, `current_state.json` |
| `best/` | (여러 시드 · best) `regimes.csv`(재추정마다 고른 시드의 확률, `selected_seed`, `valid_score` 또는 `valid_loss`, `regime_seed<s>`), `seed_selection.csv`(재추정별 고른 시드 · 점수 · 시드별 점수, `--dynamic`이면 고른 `jump_penalty`·`mamba_lr`·검증 구간), `dynamic_valid_regimes.csv`(`--dynamic`, 고른 시드의 검증 구간 국면), `strategy.csv`, `performance.csv`, `delay_robustness.csv`, `current_state.json`(`selected_seed`). `--best-k K`(2 이상)면 `regimes.csv`는 고른 K개 시드의 평균 확률 · `agreement` · `bear_vote` · `selected_seeds` · `regime_rank<r>`, `seed_selection.csv`는 재추정일 × 순위(`rank`)별 행, `current_state.json`은 `selected_seeds` 목록 |

`--inference`는 최근 반기 시작점 직전 학습창으로 한 번만 학습하고 현재 반기만 추론합니다 (`inference_*.csv`).

## jump-models-application 과 같은 결과 (`--encoder none`)

`run_pipeline.py` 는 jump-models-application 의 옵션 이름도 받습니다: `--outdir`, `--min-window` (= `--min-train`), `--window` (= `--train-window`), `--pin-feature`, `--centroid-distance`, `--no-cont` (= `--discrete`), `--random-state` (= `--seed`), `--n-components`, `--start-date/--end-date`, `--refit-start` (= `--oos-start`), `--no-plot`, `--rf-unit annual_percent/annual_decimal`. 그래서 jump-models-application 명령을 그대로 넘기고 아래 두 저장소의 규칙 차이만 맞추면 Mamba 없는 Jump Model 결과가 같습니다.

| 규칙 | jump-models-application | RM_global | 같게 하려면 |
|---|---|---|---|
| 초과수익률 · 현금 수익률의 금리 | t일 금리 | t-1일 금리 | `--rf-lag 0` |
| 거래 지연 `--delay d` | t일 신호를 t+d+1 일 수익률부터 | t+d 일 수익률부터 | `--delay d+1` (기본 1 → 2) |
| 성과표 | Sharpe = 연율 초과수익 평균 / 총수익률 변동성 | Sharpe = 초과수익 평균 / 초과수익 표준편차 | 일별 전략 수익률(`strategy.csv`)로 비교 |

```bash
# jump-models-application 명령
python jump-models-application/run_pipeline.py --input data.xlsx --outdir out_jm --jump-penalty 30 --feature-set extra \
    --min-window 1500 --model sjm --max-feats 5 --cost-bps 0 --remove-series var --remove-series ret-cumlog ... \
    --pin-feature sortino_20 --centroid-distance --no-cont
# RM_global: 같은 인자 + --encoder none --rf-lag 0 --delay 2
python run_pipeline.py --input data.xlsx --outdir out_rm --jump-penalty 30 --feature-set extra \
    --min-window 1500 --model sjm --max-feats 5 --cost-bps 0 --remove-series var --remove-series ret-cumlog ... \
    --pin-feature sortino_20 --centroid-distance --no-cont --encoder none --rf-lag 0 --delay 2
# 두 저장소를 같은 인자로 실행하고 결과를 비교 (-- 뒤는 jump-models-application 인자 그대로)
python scripts/compare_jm_app.py --jm-app ../jump-models-application --out cmp -- --input data.xlsx --jump-penalty 30 ...
```

`scripts/compare_jm_app.py` 는 피처(`features.csv`), 국면 · 상태 확률 · 재추정일, 중심점 거리와 백분위, sjm 피처 가중치, 재추정별 상태 비중 · 연율 수익률 · 변동성, 위험자산 비중 · 일별 전략 수익률을 비교합니다 (실수는 `--atol 1e-9`: 프로세스마다 부동소수점 끝자리 ~1e-14 가 달라질 수 있음). 같은 프로세스에서 두 구현을 돌리면 비트 단위로 같습니다. `--rf-lag 1`(기본)로 돌리면 피처가 표준편차의 0.1% 이내로만 달라 국면은 대개 같지만 값이 정확히 같지는 않습니다.

## 글로벌 매크로 변수 (`--macro`)

`run_pipeline.py` · `run_dual_regime.py` 공통. `--extra-features 파일:열:변환`은 어떤 열이든 받지만 변수마다 열 이름 · 변환을 직접 정해야 합니다. `--macro`는 자주 쓰는 글로벌 매크로 변수를 이름으로 고르면 카탈로그(`regime_jm/macro.py`, `--list-macro`로 출력)의 열 이름 후보로 파일에서 열을 찾고 기본 변환을 적용해 피처로 더합니다.

```bash
python scripts/download_dual_regime_data.py --macro-only --macro DXY,VIX,PCR,T10Y2Y,CREDIT --macro-out macro.csv   # 무료 소스
python run_dual_regime.py universe.csv --macro DXY VIX T10Y2Y CREDIT --macro-file macro.csv
python run_dual_regime.py universe.csv --macro DXY VIX:log+zscore_252 PCR=PCR_BBG --macro-file bbg.xlsx    # 변환 · 열 지정
python run_dual_regime.py universe.csv --macro VIX CREDIT --macro-file macro.csv --macro-assets LargeCap     # 글로벌 국면에만
python run_pipeline.py data.csv --list-macro
```

| 이름 | 변수 | 기본 변환 | 무료 소스 |
|---|---|---|---|
| `DXY` | ICE 미국 달러 인덱스 | `logdiff_21` (1개월 로그 변화율) | Yahoo `DX-Y.NYB` |
| `USD_BROAD` | Fed 명목 광의 달러 지수 (26개 통화) | `logdiff_21` | FRED `DTWEXBGS` (2006~) |
| `VIX` | Cboe VIX | `log` | FRED `VIXCLS` (1990~) |
| `MOVE` | ICE BofA MOVE (국채 내재변동성) | `log` | Yahoo `^MOVE` |
| `SKEW` | Cboe SKEW | `none` | Yahoo `^SKEW` |
| `PCR` · `PCR_EQUITY` · `PCR_INDEX` | Cboe 전체 · 주식 · 지수옵션 풋/콜 비율 | `ewm_5` (5일 반감기 평활) | Cboe 아카이브 (1995-09 / 2003-10 ~ **2019-10-04**) |
| `US10Y` · `US2Y` | 미 국채 10년 · 2년 금리 | `diff_21` (1개월 변화) | FRED `DGS10` · `DGS2` |
| `T10Y2Y` · `T10Y3M` | 장단기 금리차 (10Y−2Y, 10Y−3M) | `none` | FRED `T10Y2Y` (1976~) · `T10Y3M` (1982~) |
| `BREAKEVEN10Y` | 10년 기대인플레이션 | `diff_21` | FRED `T10YIE` (2003~) |
| `CREDIT` | Moody's Baa − 10년 국채 금리차 | `none` | FRED `BAA10Y` (1986~) |
| `NFCI` | 시카고 연준 금융여건지수 (주간) | `lag_1` (1주 지연) | FRED `NFCI` |
| `OIL` · `COPPER` | Brent 원유 · 구리 선물 | `logdiff_21` | FRED `DCOILBRENTEU` · Yahoo `HG=F` |
| `USDJPY` · `EURUSD` · `USDKRW` | 환율 | `logdiff_21` | FRED `DEXJPUS` · `DEXUSEU` (1999~) · `DEXKOUS` |

- 형식: `NAME` (기본 변환) · `NAME:변환` · `NAME=열` · `NAME=열:변환`. 이름은 대소문자를 가리지 않고, 같은 변수를 변환을 달리해 여러 번 줄 수 있습니다 (`VIX:log VIX:diff_5`). 피처 이름은 `이름[변환]` (예: `DXY[logdiff_21]`, 변환이 `none`이면 `VIX`).
- 열 인식: 카탈로그 이름(`DXY`), 무료 소스 코드(`DX-Y.NYB`, `VIXCLS`), 별칭(`USDX`, `DXY Index`, `USGG10YR` 등)과 대소문자 · 공백 · 기호를 무시하고 **정확히** 일치하는 열만 씁니다 (예: `PCR`을 `PCR_EQUITY` 열로 잘못 읽지 않음). Bloomberg 등 다른 이름이면 `NAME=열`로 지정합니다.
- 파일: `--macro-file` (기본: 입력 · 유니버스 파일). 변환은 원래 관측 주기에서 과거 값만 써서 적용하고 거래일에 forward-fill 로 맞춥니다 (`--extra-features`와 같음). 발표 시차가 있는 변수는 `+lag_n`을 붙이세요 (NFCI 는 기본 1주 지연).
- 마지막 관측이 데이터 끝보다 31일 넘게 이르면 그 뒤를 같은 값으로 채우게 되므로 오류로 멈춥니다. Cboe 무료 풋/콜 비율은 2019-10-04 까지라, 그 뒤까지 쓰려면 다른 데이터(예: Bloomberg)의 열을 `PCR=열`로 주거나 `--end 2019-10-04`로 표본을 줄이세요. 데이터 시작이 늦은 변수는 그 전 날짜가 피처에서 빠집니다 (경고).
- `scripts/download_dual_regime_data.py --macro 이름,...` (`all` = 전부)은 카탈로그 소스(FRED · Yahoo Finance · Cboe)에서 받아 `--macro-out`(기본 `macro.csv`)에 열마다 원래 관측일 그대로 저장합니다. `--macro-only`면 유니버스는 받지 않습니다.

## End-to-End Regime Mamba (`scripts/e2e_backtest.py`)

Jump Model 없이 Mamba가 국면 확률을 직접 출력하도록 학습하는 실험용 모델입니다 (Gumbel-Softmax, jump penalty · 분리 · 2단계 엔트로피 손실). `[학습 train_years][검증 valid_years]` 창을 `forward_months`씩 옮기며 학습하고, 다음 구간에서 스무딩 방법별 전략 성과를 비교합니다.

```bash
python scripts/e2e_backtest.py --data_path data.csv --feature_set paper --e2e_preset balanced   # CSV: Date, returns, target_returns_1
```

## Dual-regime 자산배분 (`run_dual_regime.py`)

Luo & Mulvey (2026), *Regime-Aware Asset Allocation with Dual-Regime Signals and Regime-Dependent Asset Selection* 을 구현합니다. 논문의 국면 모델 SJM(식별) + XGBoost(다음 날 예측) 을 **RegimeMamba (12개 피처 → Mamba hidden → Jump Model 온라인 추론)** 로 바꾸고, 변수 · 시장 데이터 · 학습 일정 · 자산 선택 · 포트폴리오 · 평가는 논문과 같게 두었습니다.

```bash
python scripts/download_dual_regime_data.py --out universe.csv          # (Bloomberg 데이터가 없을 때) 무료 대체 데이터
python scripts/download_dual_regime_data.py --out universe.csv --macro DXY,VIX,PCR,T10Y2Y,CREDIT   # + macro.csv
python run_dual_regime.py universe.csv --device cuda:0                   # 논문 설정 (GPU)
python run_dual_regime.py universe.csv --asset-workers 4 --asset-devices cuda:0,cuda:1   # (자산 × 시드) 작업 4개 동시, GPU 2개에 배정
python run_dual_regime.py universe.csv --n-seeds 5 --asset-workers 10    # 시드 5개의 상태 확률 평균
python run_dual_regime.py universe.csv --n-seeds 10 --seed-mode best --best-k 3   # 분기마다 검증 상위 3개 시드만 평균
python run_dual_regime.py universe.csv --regimes-from out_dual --out out_k5 --seed-mode best --best-k 5   # 학습 없이 K 만 바꿈
python run_dual_regime.py universe.csv --macro DXY VIX T10Y2Y CREDIT --macro-file macro.csv   # 글로벌 매크로 변수 추가
python run_dual_regime.py universe.csv --encoder none                    # Mamba 없이 12개 피처 → Jump Model (CPU, 비교용)
python run_dual_regime.py universe.csv --regimes-from out_dual --out out_dual_tau21 --smoothing-window 21   # 학습 없이 Step 3 만 다시
```

jump-models-application 과 같은 변수 · sjm · centroid-distance 로 돌리려면 그 옵션을 그대로 줍니다 (`--encoder none`). dual-regime 은 기본으로 λ 를 검증으로 고르므로 `--jump-penalty 30` 을 고정하려면 `--no-dynamic` 이 필요합니다. 중심점 거리는 `assets/<자산>/regimes.csv` 에 들어갑니다.

```bash
python run_dual_regime.py universe.csv --encoder none --feature-set extra --model sjm --max-feats 5 \
    --pin-feature sortino_20 --centroid-distance --no-cont --no-dynamic --jump-penalty 30 \
    --remove-series var ret-cumlog ret-sq ret-abs ret-simple ret-log vol-chg vol-ratio rms_60 mad_60 std_60 DD ret_60
```

### 논문과의 대응

| 논문 | 이 구현 (기본값) |
|---|---|
| 자산 (Exhibit 1 · 21): LargeCap(S&P 500, 글로벌 국면), MidCap, SmallCap, EAFE, Treasury, HighYield, Corporate, REIT, Commodity, Gold + RiskFree(3개월 T-bill) | 같음 (`--assets`, `--global-asset LargeCap`). 열 이름이 자산 이름 · Bloomberg 티커(SPTR, SPTRMDCP, RU20INTR, NDDUEAFE, LUTLTRUU, IBOXHY, LUACTRUU, DJUSRET, DBLCDBCE, GOLDLNPM) · ETF 티커(IVV, IJH, IWM, EFA, SPTL, HYG, SPBO, IYR, DBC, GLD) 면 자동 인식, 아니면 `--asset-col LargeCap=열`. RiskFree 는 DTB3 · rf · RiskFree 열 (연율 %, `--rf-unit`) |
| Minimalist 피처 12개: 초과수익률의 Return · Downside Deviation · Sortino × half-life 1, 5, 10, 21 | `--feature-set minimalist` (`ret_h`, `DD-log_h`, `sortino_h`, h = 1·5·10·21). `--feature-return excess` (rf 차감) |
| 국면 모델: SJM 식별 + XGBoost 다음 날 예측 | **RegimeMamba**: 피처 → Mamba (다음 날 수익률 예측으로 학습) → hidden 벡터 → Jump Model (`--encoder mamba`, `--model jm`, 연속형). t 일 상태 확률은 t 일까지의 데이터로 온라인 추론하며 t+1 일 국면 예측으로 씁니다 |
| 분기 재추정 (1 · 4 · 7 · 10월), 첫 테스트 2000-01, 테스트 3개월 | `--refit-months 1,4,7,10`, `--oos-start 2000-01-01` |
| Algorithm 2: 8년 학습 → 2년 검증으로 λ ∈ {10, …, 100} 선택 (0/1 RiskFree-Asset 전략 Sharpe, 10bp) → 10년으로 재학습 | `--valid-train-window 2016` (8년) · `--valid-months 24` · `--jump-penalties 10,20,…,100` · `--dynamic-metric sharpe` · `--train-window 2520` (10년). 자산마다 따로 고릅니다. `--dynamic-lr` 로 Mamba learning rate 도 함께 고를 수 있습니다 |
| 전환 기준: 다른 국면의 예측 확률이 0.7 을 넘을 때만 국면 전환 | `--switch-threshold 0.7` (검증 구간 국면에도 같은 기준, `none` 이면 argmax) |
| 식 11-12: 최근 τ=63 일 중 같은 결합 국면(글로벌, 자산) 날의 지수가중(α = 2/(τ+1)) bull 확률 p̃ | `--smoothing-window 63` |
| 식 9-10: BMDA = {글로벌 bear 일에 bull & p̃ > 0.7 인 자산} ∪ {RiskFree}, BMGA = {글로벌 bull 일에 bull & p̃ > 0.7 인 자산} ∪ {LargeCap} | `--selection-threshold 0.7` |
| Exhibit 7 전략: SP500 Buy-and-Hold, 0/1 RiskFree-SP500, Treasury-SP500, Gold-SP500, Fixed Basket, BMDA-SP500, BMDA-BMGA (집합 내 균등 비중) | 같음. Fixed Basket 은 `--growth-basket` (LargeCap, MidCap, SmallCap, EAFE, REIT) / `--defensive-basket` (Treasury, Gold, Corporate, RiskFree) |
| 매일 리밸런싱, 비중 표류, 편도 10bp, t 일 예측 → t+1 일 적용 | `--cost-bps 10`, `--delay 1`. TC = τ·Σ\|w_t − w̃_t\|, turnover = Σ\|w_t − w̃_t\| 의 일평균 (전량 교체 = 2) |
| 75/25 기준 (Exhibit 19: 주식 75% 를 지역 비중으로 · Treasury 25%) | `--benchmark-weights LargeCap=0.4125 MidCap=0.075 SmallCap=0.0375 EAFE=0.225 Treasury=0.25` |
| 성과: Exhibit 16 (Excess Ret · Vol · Sharpe · AvgDD · MDD · Calmar · Turnover), 18 (국면별), 20 (75/25 대비 Active Return · IR · UCR · DCR), 23 (거래비용 민감도) | `performance.csv`, `performance_by_regime.csv`, `active_performance.csv`, `tc_sensitivity.csv` (`--tc-grid 0,5,10,20,50`) |
| 국면 평가: Exhibit 9 (전이), 10 · 12 (국면별 수익률), 11 (예측 정확도), 13 (자산별 0/1 전략), 15 (집합 편입 빈도), 22 (λ*) | `global_transition.csv`, `returns_by_*_regime.csv`, `forecast_accuracy.csv`, `asset_switching.csv`, `set_frequency.csv` (`--split-date 2013-01-01` 전후), `jump_penalties.csv` |

예측 정확도(Exhibit 11)의 기준 국면은 재추정마다 [학습창 + 테스트 구간] 전체에 같은 표현(Mamba hidden 또는 피처)과 고른 λ* 로 Jump Model 을 사후 적합한 국면입니다 (`ref_regime`, 거래에는 쓰지 않음, `--no-reference-labels` 로 끔).

### 입력

날짜 + 10개 위험자산 + RiskFree 의 넓은 표 (csv/xlsx). 위험자산은 총수익 지수 수준값(`--asset-values level`, 기본) 또는 일간 수익률(`return`). 거래일은 글로벌 자산(LargeCap)이 있는 날이며 다른 자산의 빈 날은 직전 값(수익률 0)으로 채웁니다. 모든 열이 있는 첫날부터 씁니다. RiskFree 의 t 일 수익률은 t−1 일 금리입니다.

논문 표본(1990~, 첫 테스트 2000-01)을 그대로 쓰려면 Bloomberg 지수가 필요합니다. 없을 때 `scripts/download_dual_regime_data.py` 가 Yahoo Finance 수정주가와 FRED DTB3 로 대체 파일을 만듭니다.

FRED 가 요청을 거부하면 (`HTTP Error 403: Forbidden`, Colab 등에서 생김) 무위험금리만 다른 곳에서 받습니다: 브라우저로 [DTB3](https://fred.stlouisfed.org/series/DTB3) 를 Download → CSV 로 받아 `--rf-series DTB3.csv`, 또는 Yahoo Finance 13주 T-bill 할인율 `--rf-series 'yahoo:^IRX'`.

논문(Exhibit 21)의 수익률 기준은 8개 자산이 총수익(TR) 지수, Commodity 가 초과수익(ER, 담보 T-bill 이자 제외) 지수 DBLCDBCE, Gold 가 LBMA 현물 가격(금은 현금흐름이 없어 가격 = 총수익)입니다. 스크립트는 수정주가(배당 · 분배금 재투자)로 같은 기준을 맞추고, 배당이 빠진 가격 지수(^MID, ^RUT 등)는 쓰지 않습니다.

- `--preset long` (기본): ^SP500TR, IJH, IWM, VEURX·VPACX 혼합(EAFE), VUSTX, VWEHX, VWESX, FRESX, Commodity = `^TRCCRB>DBC-RF`, GC=F.
  - 펀드 · ETF 는 보수만큼 지수보다 낮습니다 (IJH 0.05%, IWM 0.19%, DBC 0.85%/년 등).
  - Commodity 는 2006-02 부터 DBC(DBLCDBCE 추종 + 담보 T-bill 이자) 수익률에서 T-bill 을 뺀 ER, 그 전은 TR/CC CRB 선물 지수입니다.
  - ^RUTTR(Russell 2000 TR)은 1995 년부터 있지만 잘못된 값이 있어(2015-10-20 −26%, 다음 날 +33%) 쓰지 않습니다.
  - 하이일드 펀드 NAV 는 1센트 단위라 일간 수익률이 0 인 날이 많습니다 (VWEHX 약 40%).
  - 금(GC=F)이 2000-08 부터라 공통 시작일이 2000-08 이고, 최소 학습(`--min-train 500`) + 검증 2년이 쌓인 2005년경부터 테스트가 시작됩니다 (학습창이 10년이 되는 것은 2010년경). 1990 년부터 쓰려면 Bloomberg 데이터가 필요합니다.
- `--preset etf`: 논문 Exhibit 21 의 ETF. SPBO 가 2011-04 부터라 테스트 구간이 짧습니다.
- `--ticker Corporate=VFICX 'Commodity=^SPGSCI>DBC-RF'` 처럼 자산별로 바꿀 수 있습니다. `T1*w1+T2*w2` 는 일간 리밸런싱 혼합, `SPEC-RF` 는 무위험 수익률을 뺀 초과수익, `SPEC1>SPEC2` 는 SPEC2 가 있는 날부터 SPEC2 로 이어 붙이기입니다.

### 옵션

| 단계 | 옵션 (기본값) |
|---|---|
| 데이터 | `--asset-col ASSET=COL`, `--date-col`, `--rf-col`, `--rf-unit annual_pct`, `--rf-const`, `--asset-values level\|return`, `--assets` (10개), `--global-asset LargeCap`, `--start/--end` |
| 피처 | `--feature-set minimalist`, `--feature-return excess\|total`, `--remove-series`, `--use-features`, `--warmup 63`, `--extra-features 파일:열:변환`, `--macro NAME[=열][:변환]` (선택, [글로벌 매크로 변수](#글로벌-매크로-변수---macro)), `--macro-file`, `--macro-assets` (기본: 모든 자산), `--list-macro` |
| 국면 모델 | `--encoder mamba\|none`, `--device auto`, `--mamba-*` (`run_pipeline.py` 와 같음), `--model jm\|sjm`, `--max-feats`, `--pin-features` (`--encoder none`), `--centroid-distance`, `--discrete` (`--no-cont`), `--n-init 10`, `--clip-mul 3`, `--seed 0`, `--n-seeds 1`, `--seeds`, `--seed-mode ensemble\|best`, `--best-k 1` |
| 롤링 · 검증 | `--train-window 2520`, `--valid-train-window 2016`, `--valid-months 24`, `--min-train 500` (`--min-window`), `--refit-months 1,4,7,10`, `--oos-start 2000-01-01`, `--jump-penalties 10,…,100`, `--dynamic-lr`, `--dynamic-metric sharpe`, `--no-dynamic` (+ `--jump-penalty 50` 고정) |
| 자산 선택 | `--switch-threshold 0.7` (`none` = argmax), `--selection-threshold 0.7`, `--smoothing-window 63`, `--no-reference-labels` |
| 포트폴리오 | `--cost-bps 10`, `--delay 1`, `--growth-basket`, `--defensive-basket`, `--benchmark-weights ASSET=W …`, `--tc-grid 0,5,10,20,50`, `--split-date 2013-01-01` |
| 실행 | `--asset-workers 1`, `--asset-devices cuda:0,cuda:1`, `--regimes-from DIR`, `--no-plots`, `-v/-q`, `--out out_dual` |

자산 10개 × 시드는 서로 독립이라 `--asset-workers N` 으로 N개를 별도 프로세스에서 동시에 돌립니다 (`--seed-workers` 와 같은 방식, 로그 줄 앞에 `[자산 seed s]`). 시드가 여러 개면 자산마다 시드별 상태 확률을 평균한 뒤 전환 기준을 적용합니다. `--regimes-from` 은 이전 실행의 `assets/<자산>/` 국면 확률을 읽어 Step 1-2 를 건너뛰므로, 전환 · 선택 기준, 평활 창, 바스켓, 거래비용, 시드 선택(`--seed-mode` · `--best-k`)만 바꿔 볼 때 씁니다.

**시드 선택 (`--seed-mode best --best-k K`)**: `run_pipeline.py`의 `--seed-mode best --best-k`와 같은 규칙으로, 자산마다 · 재추정(분기)마다 시드를 검증 점수로 순위 매겨 **상위 K개 시드의 상태 확률만 평균**한 뒤 전환 기준(0.7)을 적용합니다 (기본 `ensemble` = 모든 시드 평균).
- 점수: 검증을 하면(기본) 각 시드가 고른 λ(· lr) 후보의 직전 2년 검증 구간 0/1 RiskFree-Asset 전략 `--dynamic-metric`(기본 Sharpe, `dynamic_tuning.csv`의 `selected` 행 `score`, 클수록 좋음), `--no-dynamic --encoder mamba`면 학습창 뒤쪽 Mamba early stopping 검증 손실(`mamba_train_log.csv`의 `valid_loss`, 작을수록 좋음). 모두 재추정일 이전 데이터로 잰 값이라 테스트 구간 정보를 쓰지 않습니다. 같은 점수면 앞 시드, NaN 은 맨 뒤.
- 고른 시드는 재추정마다 · 자산마다 다를 수 있고, `agreement` · `ref_regime`(다수결)도 고른 시드 안에서 계산합니다. `jump_penalties.csv`는 고른 시드의 λ 평균입니다.
- K 는 1 이상 시드 수 미만 (`K=1`이면 검증 최고 시드 하나). 시드가 2개 이상이어야 하고, `--no-dynamic --encoder none`이면 점수가 없어 쓸 수 없습니다. λ 후보가 하나뿐이어도(`--jump-penalties 50`) 시드를 고를 검증 점수를 남기려고 검증 백테스트는 돌립니다.
- 시드가 2개 이상인 실행은 `assets/<자산>/seed_regimes.csv`(시드별 상태 확률)를 저장하므로, `--regimes-from 폴더 --seed-mode best --best-k K` 로 다시 학습하지 않고 K 를 바꾸거나 `ensemble`과 비교할 수 있습니다 (`--seed-mode ensemble`이면 그 폴더의 모든 시드 평균).

### 출력 (`--out`, 기본 `out_dual/`)

| 파일 | 내용 |
|---|---|
| `assets/<자산>/regimes.csv` | 신호일별 `regime` (전환 기준 적용, 0 = bull), `prob_0` · `prob_1`, `raw_regime` (argmax), `refit_date`, `ref_regime` (사후 기준), 여러 시드면 `regime_seed<s>` · `agreement`, `--seed-mode best`면 그 날 쓴 시드 `selected_seeds` (검증 순위 순, 예: `3,7,1`) |
| `assets/<자산>/seed_regimes.csv`, `assets/<자산>/seed_selection.csv`, `selected_seeds.csv` | (여러 시드) 시드별 상태 확률 (`seed` 열, `--regimes-from` 재선택용), (`--seed-mode best`) 재추정일 × 순위(`rank`)별 고른 시드 · 점수(`valid_score` 또는 `valid_loss`) · 고른 λ · 시드별 점수 `<점수>_seed<s>`, 재추정 × 자산별 고른 시드 표 |
| `assets/<자산>/dynamic_tuning.csv`, `dynamic_valid_regimes.csv`, `refit_params.csv`, `features.csv`, `mamba_train_log.csv`, `dynamic_mamba_train_log.csv` | 재추정 × λ(· lr) 후보별 검증 성과와 `selected`, 고른 후보의 검증 구간 국면, 상태별 파라미터, 12개 피처, Mamba 학습 기록 |
| `regime_forecasts.csv` | 자산별 국면 · bull 확률 (넓은 표) |
| `asset_sets.csv`, `set_frequency.csv`, `asset_sets.png` | 신호일별 글로벌 · 자산 국면, 평활 확률 p̃, BMDA/BMGA 편입과 구성, 집합별 자산 편입 빈도 (Exhibit 15) |
| `strategy_returns.csv`, `strategies/<전략>.csv`, `wealth.png` | 전략 일별 수익률, 전략별 수익률 · 비용 · turnover · 적용 비중 `w_<자산>`, 자산 곡선 (Exhibit 17) |
| `performance.csv`, `performance_by_regime.csv`, `active_performance.csv`, `tc_sensitivity.csv`, `tc_sensitivity.png` | Exhibit 16, 18, 20, 23 |
| `global_transition.csv`, `returns_by_global_regime.csv`, `returns_by_asset_regime.csv`, `forecast_accuracy.csv`, `asset_switching.csv`, `jump_penalties.csv`, `global_regimes.png`, `asset_regimes.png`, `jump_penalties.png` | Exhibit 8 – 13, 22 |
| `current_state.json`, `run_config.json` | 마지막 신호일의 글로벌 · 자산 국면, BMDA/BMGA, BMDA-BMGA · BMDA-SP500 목표 비중 (다음 거래일 적용, `--seed-mode best`면 자산별 `selected_seeds`), 실행 설정 |

국면별 성과(`performance_by_regime.csv`)는 해당 국면 적용일만 이어 붙여 계산하므로 국면이 바뀌는 날의 거래비용이 그 국면에 들어갑니다 (예: 0/1 RiskFree-SP500 의 bear 구간 초과수익이 0 보다 약간 낮음).
`returns_by_*_regime.csv` 는 적용일(신호 다음 거래일)의 총수익률 기준 연율 평균 · 변동성입니다. 급락 뒤에야 bear 로 바뀌면 그 뒤 반등일이 bear 에 들어가므로 bear 평균이 bull 보다 높게 나올 수 있습니다 (bear 변동성은 여전히 높음).

### 실데이터 예시 (무료 데이터, `--encoder none`, CPU)

`scripts/download_dual_regime_data.py` (long 프리셋, 2026-12-07 까지) → `run_dual_regime.py universe.csv --encoder none --asset-workers 4` (논문 기본값, 4코어에서 약 1.5~2시간). 금 데이터 때문에 표본 밖 구간은 2005-01 ~ 2026-12 입니다.

| 전략 (10bp) | 초과수익 | Sharpe | MDD | turnover/일 |
|---|---|---|---|---|
| SP500 Buy-and-Hold | 10.1% | 0.53 | -55.3% | 0 |
| 75/25 Benchmark | 7.0% | 0.52 | -42.8% | 0.005 |
| 0/1 RiskFree-SP500 | 2.9% | 0.30 | -20.0% | 0.069 |
| 0/1 Gold-SP500 | 7.0% | 0.43 | -33.4% | 0.069 |
| 0/1 BMDA-SP500 | 2.3% | 0.21 | -21.2% | 0.120 |
| 0/1 BMDA-BMGA | 0.6% | 0.06 | -21.9% | 0.143 |

글로벌 국면 예측 정확도(사후 기준 대비)는 90%, 글로벌 bear 는 34% · 연 8.7회 전환입니다. 낙폭은 크게 줄지만 2010 년 이후 V자 반등에서 늦게 복귀하고 거래비용(0/1 RiskFree-SP500 연 1.7%p)이 커서 수익 · Sharpe 는 Buy-and-Hold 보다 낮습니다 (`tc_sensitivity.csv`: 0bp 에서 BMDA-SP500 Sharpe 0.48). Jump Model 만 쓴 결과이므로 Mamba 인코더(`--encoder mamba`, GPU) · 다중 시드 결과와는 다릅니다.

## 인과성 규칙 (`tests/`에서 검증)

- 클리핑·표준화·Mamba 학습은 재추정일 이전 학습창으로만 합니다.
- `--dynamic`의 후보 학습·검증 백테스트·선택은 재추정일 이전 데이터(검증 구간은 그 직전 6개월)로만 합니다.
- t일의 국면(과 hidden 벡터)은 t일까지의 데이터만 씁니다.
- 거래는 신호보다 `--delay`일 늦게 체결됩니다.
- (dual-regime) 검증용 학습창 · 검증 구간 · 본 학습창은 모두 재추정일 이전이고, t 일의 결합 국면 평활 확률 · BMDA/BMGA 는 t 일까지의 예측만 씁니다. 사후 기준 국면(`ref_regime`)은 정확도 평가에만 씁니다.

## License

CC BY-SA 4.0. 데이터: S&P 500·T-bill·Dollar Index·개별 종목(Yahoo Finance), KOSPI·CD-91(한국은행 ECOS, KOGL Type 1).
