# LoRA-SP → 현재 SmolVLA 이식 검증 — 2026-10-22

**기술적으로 이식 가능하며 실제865 체크포인트의 순전파·역전파·저장·재로딩까지 통과했다. 본학습이나 배치 편향 개선 검증은 수행하지 않았다.**

## 무엇을 확인했나

- 기존865150k 체크포인트를FP32로 정확히 읽고, 저장된 카메라 매핑·정규화·50-action 인터페이스를 유지했다. 기존 SmolVLA/학습기/서버/로봇 코드는 수정하지 않았다.
- 비전48개, 언어112개, 행동expert112개, 총272개의 attention/MLP linear projection에 하나의 공유LoRA-SP bank를 추가했다. Task1/Task2용 별도 어댑터나 task별 모델 교체는 없다.
- bank rank128,alpha256,에너지목표0.9. 새 trainable parameter105,971,712개, 전체556,017,888개. 상류 코드/논문과 파라미터 수까지 일치하는 완전 재현이라고 주장하지 않는다.
- 어댑터 출력부U를0으로 초기화했을 때 원래 액션 청크 및 native FM loss와 최대 차이0.
- 기존 평가용56episode를 피한625/626(Task1),745/746(Task2)의 기록 영상4개로각4회AdamW 갱신. 비전·언어·action 세 모듈 모두 finite/nonzero gradient, 원래 동결 가중치SHA 불변, 어댑터 파라미터 변화 확인.
- 하나의 전체 정책 가중치 `model.safetensors`와 원래 processors를 저장하고 전용 로더로 strict 재로딩했다. 재로딩 전후 예측 차이0. 저장 검증용 체크포인트는4회 갱신한 임시 파일이라 확인 후 삭제했고, SHA와검증 로그/예측 probe는 남겼다.

## 두 구현을 구분한다

| 경로 | 점수/선택 규칙 | GPU 검증 | 최대 할당VRAM |
|---|---|---|---:|
| `paper` | softplus 비음수 점수 + 목표 에너지를 넘는 벡터 포함 |4회 갱신·저장/재로딩 통과 | 8.59GiB |
| `upstream` | 공개 코드의 부호 있는 점수 + 누적 에너지 이하 선택 |4회 갱신·저장/재로딩 통과 | 8.35GiB |

`paper`는 논문의 선택 조건에 맞춘 독립 reference port다. 단일 linear router와 표준 finite z-loss 등을 사용하며, 논문 저자의 실험을 그대로 재현한 코드가 아니다. `upstream`은 공개 코드의 signed-score/threshold 선택과 z-loss 표현을 보존하지만, dropout/EMA telemetry/직렬화 등까지 원본과 동일한 전체 구현은 아니다. 두 경로를 섞어 같은 기법의 결과처럼 보고하지 않는다.

## 공개 코드 감사에서 발견한 점

공식 저장소를 고정commit `dfbf57d1fae902a3796e4d6b76823ce49331b9be`으로 읽기 전용 보존했다. 외부 모듈을 설치하거나 프로젝트 소스로 통째로 복사하지 않았다.

1. `scripts/train.py`의 현재 기본값은LoRA-SP가 아닌AdaLoRA다. README의 예시와 다르므로 그대로 실행해 재현했다고 할 수 없다.
2. 공개 `_threshold_mask`는 누적 제곱에너지가 목표보다 작거나 같은 벡터만 남기므로, 목표를 넘기는 마지막 벡터를 제외한다. 점수 `[0.8,0.5,0.1]`,목표0.9일 때 공개식은 `[1,0,0]`으로71.11%만 유지하고, 논문 조건은 `[1,1,0]`으로98.89%를 유지한다. 두 구현의 smoke routing_audit.json과 단위검사에 같은 예를 보존했다.
3. 공개 router는 기본 분기에서 부호 있는 선형출력을 그대로 반환한다. 논문의 비음수 singular-value-like 점수 설명과 다르다. 또한 source constructor의 bank폭은`num_experts*r`이어서README 예의두값128을 그대로 넣어 직접 생성하면128이 아닌16,384가 된다. 이식본은 bank폭을명시적rank128로 관리한다.
4. 공개 저장소는 policy 내부Normalize와Python3.11 경로를 사용하지만 우리LeRobot0.5.2는 저장된 processor pipeline과Python3.12를 쓴다. normalizer를 새 dataset통계로 대체하지 않고 우리checkpoint의processor를 유지했다.

이 감사는 공개 코드와 논문/예시 사이의 확인된 차이이며, 저자가 논문 실험에 어떤 비공개 설정을 사용했는지를 단정하지 않는다. 에너지 보장은 router score의 제곱합에 관한 것이고, U/V가 일반 행렬일 때 실제 업데이트 행렬의Frobenius error bound까지 검증한 것은 아니다.

## 현재 사용 가능한 범위

- 별도 모듈: `src/lerobot/grad_project/training/lora_sp.py`의`inject`, `auxiliary_loss`, `save_checkpoint`, `load_checkpoint`.
- 실행 검증기: `project/scripts/tools/check_smolvla_lora_sp_port.py`(`--steps`는의도적으로1~12의smoke 범위만 허용).
- 기존추론서버에경로만바꾸는배포는지원하지않는다. 입력별 가중치를 사용하는모듈이라단순dense merge가불가능하며`load_checkpoint`를 사용하는서버진입점 연결이후에만 로봇용검증대상이된다.
- 정식본학습용 trainer, optimizer/scheduler resume, train/validation recipe 및 통제군은 아직 별도 구성해야 한다. 이4회갱신결과를 성능향상으로 해석하지 않는다. 원본865와 데이터/정규화/학습량을고정한통제실험없이LoRA-SP 기여를주장하지 않는다.

## 검증

13개 단위검사: 에너지선택 경계·최소rank·0초기화·명시적 dense update와의 일치·동결/그래디언트·상태복원 통과.5개추가Python파일 ruff/syntax 검증통과. 정책/장비/서버소스는수정하지 않았으므로카메라·모터·네트워크·물리회귀검사는실행하지 않았다.

기존 프로젝트 전체설정 점검은 `project/config/experiment-profiles/active.env`가원래없어실패했다. 이번독립GPU검증은그파일을읽지않고실제865체크포인트와저장된processor를명시적으로사용해통과했다. 결측profile을추측해서만들지않았다.

## 재실행

```bash
env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_NO_CACHE=1 PYTHONDONTWRITEBYTECODE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run --no-project --python /home/eslab/miniconda3/envs/lerobot/bin/python \
python project/scripts/tools/check_smolvla_lora_sp_port.py \
  --output-dir var/research/<fresh-path> --routing-rule paper --steps 4
```

공개 코드 선택 규칙은`--routing-rule upstream`으로 별도 실행한다.4회갱신한실행검증체크포인트는기본삭제된다. `--keep-checkpoint`로명시한새실험만남긴다. 기존출력경로를덮어쓰지않는다.

참고: [논문](https://arxiv.org/abs/2603.07404), [공식 저장소](https://github.com/dhkim-furiosa/LoRA-SP).
