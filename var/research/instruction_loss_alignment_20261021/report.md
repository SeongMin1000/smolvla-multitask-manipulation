# 지시문·시연 행동 정합성 검사 — 2026-10-21

기존575·865·822 및 최근575기반10k OFF/ON을 동결하고, 같은 영상·관절 상태·정답 행동·FM noise/time에서 지시문만 올바른 작업/반대 작업으로 바꿨다. 추가 학습이나 로봇 실행은 없다.

양의 margin은 해당 정답 행동에 대해 올바른 지시문의 FM velocity MSE가 더 낮다는 뜻이다. 행동 확률이나 실제 작업 성공률을 측정한 값은 아니다.

## 주요 결과

아래는 놓기 직전15개 명령(기록된 열기 명령 시점 포함)의 팔5축 손실을 비교한 수다. FM 노이즈4개와 유효 명령을 먼저 평균 낸 뒤 각 시연·색상 구간의 손실 순위를 비교했다.

| 모델 | 추가Task1: 올바른 지시문 손실이 더 낮음 | 원래 추가Task2 | 기존Clean Task2 |
|---|---:|---:|---:|
| 575 | 18/25 | 25/25 | 20/20 |
| 865 | 25/25 | 25/25 | 20/20 |
| 822 | 25/25 | 25/25 | 20/20 |
| OFF 10k | 22/25 | 25/25 | 16/20 |
| ON 10k | 24/25 | 25/25 | 16/20 |

추가Task1/Task2는 각각5색×5episode=25개다. 기존Clean Task2의20개는4개 물리 시연×5색상 구간이므로20회의 독립 실험으로 해석하지 않는다. 추가Task1은 나중에 수집한575 이후 데이터이고,865 등 부모 모델이 학습한 데이터를 포함한다. 미학습 일반화 평가가 아니다.

## 해석

- 575의 추가Task1에서7/25개는 반대 지시문 손실이 더 낮았다(Red1,Yellow1,Wood3,Blue2). 원래575 Clean Task1은10/10개(2물리 시연×5색상)에서 올바른 지시문이 유리했다. 새 시연의 장면/상태/시연 변화와 작업 구분 문제를 분리할 수 없다.
- 865·822는 검사한 기본평가의 각 출처·작업에서 하강 first5/놓기 직전15 구간의 에피소드 평균 손실이 올바른 지시문에서 낮았다. 원래/보정된Task2를 분리해도 이 순위는 유지됐다. 이는 지시문을 완전히 무시한다는 가설과 맞지 않지만, 실제 배치 위치가 올바르거나 과거 실물 실패의 원인이 해결됐다는 증거는 아니다.
- 최근10k OFF/ON 추가Task1의 순위는22/25→24/25지만, 평균 episode-normalized margin은0.5813→0.5762로 오히려 약간 낮아졌다. 한 학습seed의 섞인 결과이며 PCGrad의 실제 슬롯 편향 개선 근거로 대체할 수 없다. 기존Clean Task2는둘다16/20이고, 원래 추가Task2는둘다25/25다.
- ON의 추가Task1에서17/25개는 같은15명령의 예측 관절 FK 평면RMSE가20mm 이상이면서 올바른 지시문의FM 손실이 더 낮았다. 따라서 지시문 손실 순위 개선만으로 위치 오차가 해결된다고 볼 수 없다.20mm는 여기서 설명용 크기 기준이며 실제 블록 실패 판정이 아니다.
- 575 Wood의 고정t=0.5/0.9에서는 올바른 지시문이 유리한 수가 각각1/5,0/5였다. 고정t=0.1에서는5/5였다. FM의 noisy action 입력에는 정답 행동 일부가 들어가므로, 이 민감도를 숨기고 언어 혼동이라고 단정하지 않는다.

이번 검사는 지시문 구분 손실을865에 추가하면 과거Task2 슬롯 편향을 고칠 수 있다는 근거를 제공하지 않는다. 추가 학습은 시작하지 않았다. 575의 일부 추가Task1 시연은 국소 후보를 제공하지만, 그 후보를 학습하더라도 기존Task2 유지와 실제 위치 오차를 별도로 검증해야 한다.

## 검증과 산출물

- 고정관측1515개에서 생성-noise 중복을 제거한1410관측. 일반FM4draw; release105관측에 고정t0.1/0.5/0.9×같은4noise 추가.
-5모델 모두 native 손실·반복실행·동일지시문 대조의 최대 차이0; 입력 영상/state/행동/padding 일치, 공통noise/time 명시 전달, 가중치SHA 불변.
- 별도 집계로7,350개 episode/축/time 행 재검증: 최대 차이8.89e-16 미만. Processor/config/dataset metadata46개 파일SHA 불변.
- 기존575 마지막15명령 FK 결과105개 행을 재현: 최대 차이2.85e-14mm 미만. FK는 기록된 관절명령의 도구 좌표이며 실제 블록 이동이 아니다.
- 단위검사10개 및 추가3개 소스 ruff 검사 통과.

`summary_by_color.csv` 전체 색상별 결과, `episode_scores.csv` 시연별 구간 결과, `placement_context_draw_scores.csv` 개별noise 결과, `primary_counts_and_losses.csv` 위 표의 수치, `release_geometry_vs_instruction_margin.csv` FK 대조, `independent_validation.json` 별도 수치 검증을 보존한다. 각 모델 raw손실은 자체 normalization을 사용하므로 모델간 raw손실 크기보다 동일 모델 내 지시문 paired effect를 해석한다.

`instruction_loss_diagnostic.png` 및 PDF는 정합성 margin/시연 수/위치 오차/노이즈 강도 민감도를 함께 표시한다. 원래Task2와 후기 보정Task2의 목표·세션 차이는 유지하며, 후자의 오차로 원래865 실물 실패를 재현했다고 하지 않는다.

## 재실행

```bash
env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_NO_CACHE=1 PYTHONDONTWRITEBYTECODE=1 \
uv run --no-project --python /home/eslab/miniconda3/envs/lerobot/bin/python \
python project/scripts/tools/probe_smolvla_instruction_loss.py \
  --output-dir var/research/<fresh-output-name> --batch-size 32
```

독립 코드: `src/lerobot/grad_project/tools/instruction_loss_probe.py`, CLI: `project/scripts/tools/probe_smolvla_instruction_loss.py`, 검사: `tests/grad_project/test_instruction_loss_probe.py`. 기존 학습/정책/실물 runtime 코드는 변경하지 않았다.
