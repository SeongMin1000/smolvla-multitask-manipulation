# Panda 세 칸 언어 지시 실험

세 지시는 각각 왼쪽, 가운데, 오른쪽 칸을 가리킨다. 좌우 기준은 기존 외부 카메라 영상이다. 같은 배치 번호의 세 에피소드는 동일한 카메라 관측, 블록, 목표구역, 로봇 상태에서 시작한다. 빨간 블록은 4 × 4 × 2 cm, 칸 중심 간격은 8 cm, 검은 선 두께는 5 mm다. 테두리는 충돌체가 없는 시각 표식이다.

## 로컬 실행

저장 여유가 있는 경로로 OUT을 지정한다. 각 실행은 새 출력 디렉터리에 저장한다. 다음 명령은 리포지터리 루트에서 실행한다.

```bash
export PYTHONPATH="$PWD/src"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export NUMBA_CACHE_DIR=/tmp/panda-three-slots-numba
SIM_PYTHON=/home/eslab/miniconda3/envs/flowvla/bin/python
MOD=lerobot.grad_project.simulation.three_slot_experiment
OUT=var/custom_goal_pair/my_three_slot_run

# 배치 1개마다 3개 시연 생성. 512 × 512, 20 Hz
"$SIM_PYTHON" -m "$MOD" collect --layouts 1 --output "$OUT/train"
"$SIM_PYTHON" -m "$MOD" export --source "$OUT/train" --output "$OUT/lerobot"

# 별도 평가 위치에서 스크립트와 물리 성공 판정 확인
"$SIM_PYTHON" -m "$MOD" check-expert --layouts 10 --output "$OUT/expert_eval"

# 세 칸 데이터로 학습한 두 체크포인트로 같은 미공개 배치 평가
"$SIM_PYTHON" -m "$MOD" compare --off "$OFF_CHECKPOINT" --on "$ON_CHECKPOINT" \
  --layouts 10 --horizon 500 --replan 10 --device cuda --output "$OUT/paired_eval"
```

기존 Panda 런의 외부 카메라(agentview)와 손목 카메라(robot0_eye_in_hand)가 각각 camera1, camera2로 들어간다. 데이터는 실행 직전의 두 영상, 8차원 상태, 7차원 OSC 행동, 영문 지시문으로 구성한다. 학습에서 50스텝 청크를 쓰려면 SmolVLA의 chunk_size를 50으로 설정한다. compare는 각 체크포인트의 전·후처리기와 예측 청크를 쓰고 기본적으로 10개 행동마다 다시 관측한다.

## 배치와 궤적

목표 중심은 (-0.10, 0.00) m 주변의 X·Y ±10 cm, 회전은 0°다. 블록은 (+0.115, 0.00) m 중심의 반경 2 cm 원판에서 뽑는다. 학습과 평가에는 같은 범위의 1 mm 위치 격자를 무작위로 분할한 서로소 좌표 집합을 사용한다. --offset으로 같은 분할 내 다음 배치 번호부터 실행할 수 있다. 같은 분할·배치 번호는 같은 지터와 목표를 재현한다.

스크립트는 블록을 집어 들고 목표 중앙으로 접근하면서 아래로 이동한다. 중앙 상공을 지나는 순간부터 가운데 지시는 수직 하강하고, 양쪽 지시는 같은 시간에 옆 칸으로 내려간다. 집게를 열면서 상승해 시작 자세로 복귀한다. 리셋 직후의 물리 안정화 스텝은 학습 프레임에서 제외한다. 학습용으로 세 시연을 저장하기 전에 공통 구간의 영상·상태·명령 및 첫 분기 관측의 해시가 같은지 검사한다. 세 시연 모두 완주하고 분기 수평 오차가 8 mm 미만이어야 한 묶음이 저장된다. HDF5에는 분기 프레임, 단계, 블록 위치가 남는다. LeRobot 변환본의 meta/three_slot_layouts.json은 에피소드와 배치 번호를 연결한다.

## 채점과 비교

- 파지는 두 손끝으로 블록을 잡은 상태에서 중심이 원래 놓이는 높이보다 2 cm를 넘었는지 본다.
- 배치 성공은 지시한 칸의 테두리 안에 블록 전체가 들어가고, 손끝이 떨어지고, 작업판이 블록을 지지하며, 블록 기울기가 10° 이내이고 프레임 간 이동이 1 mm 미만인 상태가 10프레임 연속 유지된 경우다. 평가는 최종 상태 기준이다.
- 완주 성공은 파지·배치에 더해 시작 말단 자세로 복귀한 경우다. 복귀 허용범위는 위치 15 mm, 각도 5°다. 모델 평가는 처음 완주한 시점 또는 타임아웃에 끝난다.
- episodes.csv는 최종 블록 중심과 칸 중심의 3D 거리, 수평 거리, 영상 오른쪽을 양수로 한 좌우 오차(mm), 실제로 들어간 칸, 복귀 오차를 기록한다. 실패는 미파지, 잘못된 인접·비인접 칸, 테두리 밖 또는 걸침, 미방출·미지지, 불안정 배치, 복귀 실패로 나눈다.
- summary.json은 지시별 완주율·배치율·오차와 목적지별 횟수를, paired.json은 ON/OFF의 동일 배치·지시별 결과를 담는다. 지시 구분에는 실제로 고른 칸의 분포를 함께 본다. 3D 오차 하나에는 파지·낙하 실패도 포함된다.
- K=3 학습 비교 시 같은 초기 가중치, 같은 배치별 Left/Center/Right 표본, 배치 크기, 학습률 일정, 업데이트 수, 손실 가중치를 쓴다. OFF는 세 작업 손실의 통상 결합, ON은 동일한 세 작업 그래디언트에 PCGrad를 적용한다. 이 도구의 compare는 학습된 가중치를 평가한다.
