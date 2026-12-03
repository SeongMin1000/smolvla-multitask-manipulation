# LeRobot 소스 변경·추가·경로 감사 보고서

- 감사일: 2026-08-06
- 기준 소스: `lerobot84.zip`
- 비교 기준: 압축본 내부 Git `HEAD`
- 보조 근거: `hybrid_cv_act_package.zip`, 기존 `PROJECT_COMPLETE_HISTORY_2026-07-28.md`, 이후 대화 기록
- 목적: 지금까지의 변경을 복원하고, 현재 실행에 쓰이는 파일과 과거·백업 파일을 구분하며, 경로와 설정을 일관되게 정리할 수 있는 기준선을 만든다.

## 1. 결론

정리 가능하다. 현재 압축본에는 원본 Git 메타데이터가 보존되어 있어서 **공식 LeRobot 기준으로 수정된 추적 파일 12개**를 정확히 판별할 수 있다. Git에 아직 추가하지 않은 파일도 전수 분류하면 **활성 커스텀 코드 17개**, **설정·자산 11개**, **소스 백업 11개**, **디버그 캡처 384개**다.

다만 “여태껏 존재했던 모든 중간 편집본”을 100% 복원할 수 있다는 뜻은 아니다. 저장하지 않고 덮어쓴 편집, 삭제한 파일, 실제 로봇 PC에만 남은 최신 변경은 압축본이나 대화 기록이 없으면 확정할 수 없다. 따라서 이 문서는 다음처럼 근거를 구분한다.

| 등급 | 의미 |
|---|---|
| A | 현재 압축본의 Git 상태·파일 내용·해시로 확정 |
| B | 현재 코드와 보존된 백업 파일의 직접 비교로 확정 |
| C | 2026-07-28 프로젝트 이력 문서와 대화 기록으로 확인 |
| D | 압축본 이후 대화에서만 논의·시험됨; 현재 파일 반영 여부는 미확정 |

가장 중요한 결과는 다음 다섯 가지다.

1. 현재 소스는 **LeRobot 0.5.2** 기반의 커스텀 포크다.
2. 공식 코드에 섞인 변경은 입력 영상 처리, 비동기 추론 디버그, 로봇 동작 안전 제한, 캘리브레이션, 테스트다.
3. 프로젝트 전용 기능 13개가 `src/lerobot/async_inference/`에 평평하게 섞여 있어 공식 모듈과 경계가 불명확하다.
4. 활성 런타임 JSON이 둘이고 백업도 넷이라, “어느 포즈가 정답인지”가 소스만으로 확정되지 않는다.
5. 즉시 고쳐야 할 문법 오류 1개와, 실제 동작 전 확인해야 할 안전·LoRA·기록 정합성 문제가 있다.

## 2. 기준 스냅샷 식별 정보

| 항목 | 값 | 근거 |
|---|---|---|
| LeRobot 버전 | `0.5.2` | `pyproject.toml`, `PKG-INFO` |
| Git 브랜치 | `main` | 압축본 `.git` |
| 기준 커밋 | `536b9621b2d8b0193be71508140701a18f79c953` | `HEAD`, `origin/main` |
| 기준 커밋 제목 | `Fix pi0fast model id in docs (#3855)` | Git 로그 |
| 원격 저장소 | `https://github.com/huggingface/lerobot.git` | Git remote |
| `lerobot84.zip` SHA-256 | `2365f9734b4e5fc6035815069f3f104efe10b18d5ae1932efd5b1bfcfd094998` | 직접 계산 |
| `hybrid_cv_act_package.zip` SHA-256 | `3ffa8f0433bc074204a01cfc74fcb3ac2ee00da597cda5f5285c8df519f5f0d3` | 직접 계산 |
| 압축본 항목 수 | 2,141 | ZIP 목록 |
| 압축 해제 크기 | 약 331 MiB | 파일시스템 측정 |

`lerobot84`의 `84`는 LeRobot 버전이 아니다.

## 3. Git이 확정해 주는 수정 파일 12개

전체 diff는 **367줄 추가, 64줄 삭제**다.

| 파일 | 증감 | 실제 변경 | 목적·영향 | 상태 |
|---|---:|---|---|---|
| `.gitignore` | `+8/-32` | 프로젝트 디버그·캘리브레이션·백업·추적 출력 무시 규칙 추가 | 생성물의 Git 오염 방지 | 유지하되 생성물은 저장소 밖으로 이동 권장 |
| `src/lerobot/async_inference/configs.py` | `+15/-0` | observation 디버그 저장 경로·개수 설정 추가, 정책 설정으로 전달 | 클라이언트가 서버로 보내는 실제 카메라 배열 점검 | 유지 가능 |
| `src/lerobot/async_inference/helpers.py` | `+61/-23` | HWC→CHW 변환, 선택적 리사이즈, SmolVLA 원본 비율 보존, float 이미지 이중 `/255` 방지, 값 범위 검증, 파일 로그 기본 비활성화 | 입력 영상 왜곡·이중 정규화 해결 | 핵심 수정 |
| `src/lerobot/async_inference/policy_server.py` | `+15/-0` | SmolVLA만 사전 고정 리사이즈 생략, 첫 입력 영상 shape/dtype/min/max 기록 | 모델 processor가 비율 보존 리사이즈를 담당 | 핵심 수정; LoRA 로딩 별도 확인 필요 |
| `src/lerobot/async_inference/robot_client.py` | `+39/-0` | 서버 전송 직전 카메라 배열 PNG·metadata JSON 저장 | 카메라 키·회전·크기 검증 | 진단용; 운영 기본값은 꺼두는 편이 안전 |
| `src/lerobot/robots/so_follower/config_so_follower.py` | `+6/-0` | `max_tracking_error`, `tracking_error_grace_steps` 추가 | 모터 추종 실패 watchdog 설정 | 핵심 안전 수정 |
| `src/lerobot/robots/so_follower/so_follower.py` | `+78/-7` | follower wrist-roll 캘리브레이션 범위를 `1350..3110`으로 변경, 개별 관절 clamp 대신 전체 벡터 공통 비율 제한, 추종 실패 시 현재 자세 hold 후 예외 | 팔 뒤집힘·명령 급변·stall 방지 | 핵심 안전 수정; 제한 대상 재검토 필요 |
| `src/lerobot/robots/utils.py` | `+55/-0` | `ensure_synchronized_goal_position` 추가 | 모든 관절 목표 변화량에 하나의 공통 축척 적용 | 핵심 안전 수정 |
| `src/lerobot/teleoperators/so_leader/so_leader.py` | `+1/-1` | leader wrist-roll 최소 raw 값을 `0`에서 `110`으로 변경 | 리더 캘리브레이션 보정 | 장비 의존 수정 |
| `src/lerobot/utils/utils.py` | `+4/-1` | 로그 파일을 5 MiB, 2개 백업의 회전 로그로 변경 | 무한 로그 증가 방지 | 유지 가능 |
| `tests/async_inference/test_helpers.py` | `+42/-0` | float 이미지 이중 정규화 방지·geometry 보존 테스트 | 입력 수정 회귀 방지 | 유지 |
| `tests/robots/test_so100_follower.py` | `+43/-0` | 공통 축척과 추종 stall hold/abort 테스트 | 안전 수정 회귀 방지 | 유지 |

### 3.1 안전 제한의 현재 실제 동작

현재 구현은 `goal_pos`에 들어온 **모든 모터**를 공통 축척 대상으로 삼는다. 따라서 `wrist_roll`과 `gripper`도 제외되지 않는다. 이후 대화에서는 “팔 뒤집힘을 만들지 않는 두 축은 제외하자”는 방향이 나왔지만, 이는 현재 압축본에는 반영되지 않은 D등급 항목이다.

현재 실행 스크립트 기본값도 다음과 같다.

| 설정 | 압축본 기본값 | 이후 대화의 시험값 | 판정 |
|---|---:|---:|---|
| `MAX_RELATIVE_TARGET` | `1.0` | `0.75`, `5.0` 등 | 시험값은 소스 기본값에 미반영 |
| `ACTIONS_PER_CHUNK` | `10` | `20` | 미반영 |
| `CHUNK_SIZE_THRESHOLD` | `0.5` | `0.6` | 미반영 |
| `AGGREGATE_FN_NAME` | `latest_only` | 주로 동일 | 반영 |
| `MAX_TRACKING_ERROR` | `5.0` | 동일 계열 | 반영 |
| `TRACKING_ERROR_GRACE_STEPS` | `2` | 동일 계열 | 반영 |

## 4. 새로 추가된 활성 커스텀 코드 17개

이 파일들은 Git 기준으로 모두 untracked다. 즉 현재 동작에 중요해도 커밋·버전 이력 보호를 받지 못한다.

| 파일 | 역할 | 현재 분류 | 비고 |
|---|---|---|---|
| `merge_grasp_v2_datasets.py` | 여러 grasp-v2 데이터셋 병합 | 도구, 현재 고장 | 14행 문법 오류로 실행 불가 |
| `scripts/grad_project.sh` | 캘리브레이션·기록·추론 등의 통합 메뉴 | 운영 도구 | 이전 ACT 계열과 현재 흐름이 함께 남아 있음 |
| `scripts/run_smolvla_red_observe_inference.sh` | 로봇 PC SmolVLA observe→추론 실행 | 현재 주 실행기 | 모델·장비·서버·안전 기본값이 한 파일에 집중됨 |
| `scripts/run_smolvla_red_policy_server.sh` | GPU PC 비동기 정책 서버 실행 | 현재 주 실행기 | 모델 경로는 클라이언트가 전달 |
| `src/lerobot/async_inference/hybrid_cv_act_client.py` | OpenCV+ACT 하이브리드 FSM | 레거시 | grasp 성공 검증 없이 시간 경과 후 배치 완료로 처리 |
| `src/lerobot/async_inference/hybrid_cv_diffusion_client.py` | OpenCV+Diffusion 하이브리드 FSM | 레거시 | ACT 버전과 같은 구조적 한계 |
| `src/lerobot/async_inference/hybrid_detect_once.py` | 이미 열린 top 카메라 프레임에서 블록 1회 검출 | 유틸리티 | 카메라 중복 open 회피 |
| `src/lerobot/async_inference/hybrid_goto_both_pose.py` | follower·leader를 같은 저장 포즈로 이동 | 현재 보조 도구 | observe 복귀에 사용 |
| `src/lerobot/async_inference/hybrid_paths.py` | 프로젝트 root·runtime·detector 경로 계산 | 현재 핵심 | 경로 통합의 출발점이나 전 파일이 사용하지는 않음 |
| `src/lerobot/async_inference/hybrid_record_color_sequence.py` | 지정 색 순서 데이터 기록 | 기록 도구 | 클래스 기본 순서는 현재 목표 순서와 다름 |
| `src/lerobot/async_inference/hybrid_record_grasp_zone.py` | 영역별 grasp 데이터 기록 | 기록 도구 | grasp-v2 데이터 생성 계열 |
| `src/lerobot/async_inference/hybrid_save_pose.py` | observe/drop/pregrasp 포즈 저장 | 설정 도구 | 백업 경로를 받지만 실제 백업 생성·반환은 안 됨 |
| `src/lerobot/async_inference/opencv_block_detector.py` | top-view 블록 검출 v4 | 현재 perception 핵심 | ECC, LAB/HSV, workspace, watershed 포함 |
| `src/lerobot/async_inference/opencv_calibrate.py` | detector 배경·색·영역 보정 | 현재 보조 도구 | `/dev/cam_top` 기본값 포함 |
| `src/lerobot/async_inference/opencv_target_verifier.py` | 고정 슬롯별 배치 완료 판정 | 독립 실험 도구 | 현재 추론/FSM 어디에서도 import되지 않음 |
| `src/lerobot/async_inference/safe_config_io.py` | JSON 원자적 저장 | 현재 보조 모듈 | `fsync`+`os.replace`; 백업 기능은 없음 |
| `src/lerobot/async_inference/smolvla_record_observe_return.py` | SmolVLA 전체 pick/place 기록 후 observe 복귀 | 현재 기록 핵심 | 성공 시만 저장, 실패·timeout·Esc 시 discard |

### 4.1 색 순서

프로젝트의 확정 목표 순서는 **red → yellow → wood → green → blue**다. 래퍼 실행에서는 이 순서를 넘기지만, `hybrid_record_color_sequence.py` 클래스 자체 기본값은 아직 **red → wood → yellow → green → blue**다. 모듈을 직접 실행하면 잘못된 순서가 될 수 있다.

### 4.2 현재 SmolVLA 기록기

2026-07-28 초기 설계보다 발전한 end-to-end 자동 기록기다.

- pick, place, release, 짧은 hold까지 데이터에 포함
- 작업 완료·gripper open 상태에서 오른쪽 화살표를 눌러야 저장
- 왼쪽 화살표는 버퍼와 임시 카메라 파일을 완전히 폐기한 뒤 observe 복귀
- timeout은 저장하지 않고 폐기
- `Esc`도 저장하지 않고 정지하며 자동 이동하지 않음
- observe 복귀 구간은 데이터셋에 포함하지 않음

## 5. 설정·자산 11개

| 파일 | 역할 | 판정 |
|---|---|---|
| `assets/opencv/top_background.png` | detector 기준 배경 | 활성 자산 |
| `configs/opencv_detector.json` | detector 파라미터·workspace·색 기준 | 활성 설정 |
| `grasp_v2_splits.json` | grasp 데이터 분할 정보 | 데이터 도구 설정 |
| `hybrid_runtime.json` | 현재 실행 스크립트가 참조하는 런타임 포즈 | 활성 설정이지만 값 확정 필요 |
| `hybrid_runtime_smolvla.json` | 별도 SmolVLA 포즈 설정 | 현재 코드에서 참조되지 않음 |
| `hybrid_runtime.before_clear_pregrasp.json` | 이전 런타임 백업 | 보관 이력 |
| `hybrid_runtime.before_fix_gripper_open.json` | 이전 런타임 백업 | 보관 이력 |
| `hybrid_runtime.before_observe_open.json` | 이전 런타임 백업 | 후보 포즈 포함 |
| `hybrid_runtime.before_wide_paper_20260714_205413.json` | 이전 런타임 백업 | 후보 포즈 포함 |
| `target_empty_reference.png` | 빈 target 기준 이미지 | verifier 자산 |
| `target_verifier.json` | 슬롯·색·임계값 설정 | verifier 설정; 현재 FSM 미연결 |

모든 런타임 JSON에는 pregrasp 8점과 `drop_center`가 있다. 문제는 observe 포즈와 gripper open 값이 서로 다르다는 점이다.

| 파일 | observe 핵심 값 `(pan, lift, elbow, flex, roll, gripper)` | open |
|---|---|---:|
| `hybrid_runtime.before_clear_pregrasp.json` | `(-12.967, -100.879, 49.275, 83.341, -9.670, 0.991)` | `0.991` |
| `hybrid_runtime.before_fix_gripper_open.json` | `(-2.066, -100.791, 28.967, 99.341, -14.330, 59.445)` | `25.429` |
| `hybrid_runtime.before_observe_open.json` | `(-7.692, -101.055, 20.879, 99.516, -1.495, 0.396)` | `22.259` |
| `hybrid_runtime.before_wide_paper_20260714_205413.json` | 위 행과 동일 | `22.259` |
| `hybrid_runtime.json` | `(-0.967, -87.429, 16.659, 95.473, -7.033, 26.852)` | `26.852` |
| `hybrid_runtime_smolvla.json` | `(-8.530, -100.257, 20.886, 97.380, -1.856, 27.244)` | `27.000` |

현재 `run_smolvla_red_observe_inference.sh`가 읽는 것은 `hybrid_runtime.json`이다. 반면 이후 대화에서 다시 언급한 안전 observe 포즈는 `pan=-7.692`, `lift=-101.055` 계열에 가깝다. 실제 로봇에서 검증하기 전에는 어느 쪽을 정답으로 합치면 안 된다.

## 6. 보존된 소스 백업 11개

| 파일 | 의미 |
|---|---|
| `scripts/run_smolvla_red_observe_inference.sh.bak_before_synchronized_safety_20260804_153829` | 동기화 안전 제한 전 실행기 |
| `scripts/run_smolvla_red_observe_inference.sh.pre_smolvla_input_fix_20260802_185227` | SmolVLA 입력 수정 전 실행기 |
| `src/lerobot/async_inference/helpers.py.pre_aspect_fix` | 비율 보존 수정 전 helper |
| `src/lerobot/async_inference/helpers.py.pre_smolvla_input_fix_20260802_185227` | SmolVLA 입력 수정 전 helper; 위 파일과 내용 동일 |
| `src/lerobot/async_inference/policy_server.py.pre_smolvla_input_fix_20260802_185227` | 입력 수정 전 서버 |
| `src/lerobot/async_inference/opencv_target_verifier.py.bak_before_single_slot_fix` | 단일 슬롯 수정 전 verifier |
| `src/lerobot/async_inference/opencv_target_verifier.py.bak_before_slot_fix` | 슬롯 수정 전 verifier |
| `src/lerobot/robots/so_follower/config_so_follower.py.bak_before_synchronized_safety_20260804_153829` | 안전 설정 전 follower config |
| `src/lerobot/robots/so_follower/so_follower.py.bak_before_synchronized_safety_20260804_153829` | 동기화 안전 제한 전 follower |
| `src/lerobot/robots/utils.py.bak_before_synchronized_safety_20260804_153829` | 안전 helper 추가 전 robots utils |
| `tests/robots/test_so100_follower.py.bak_before_synchronized_safety_20260804_153829` | 안전 테스트 추가 전 테스트 |

이 파일들은 Git commit을 대신하는 수동 스냅샷이다. 정리할 때 삭제하기 전에 현재 소스를 커밋하고, 필요한 이력은 Git tag/commit으로 옮겨야 한다.

## 7. 생성물·저장소 비대화

Git에 아직 추가되지 않은 파일은 총 423개다.

| 분류 | 개수 | 설명 |
|---|---:|---|
| `debug/` | 384 | 96회 캡처 × `top.png`, `wrist.png`, `belly.png`, `metadata.json` |
| 활성 코드 | 17 | 4절 파일 |
| 설정·자산 | 11 | 5절 파일 |
| 소스 백업 | 11 | 6절 파일 |

추가로 `.gitignore`에 의해 숨겨진 파일도 401개다.

- `src/` 계열 363개: 대부분 `__pycache__`
- calibration 이미지 25개
- 로그 10개
- output 이미지 2개
- test 계열 생성물 1개

디버그·로그·output·백업을 저장소 root에 계속 두면 “현재 소스가 무엇인지” 판단하기 어려워진다. 소스와 생성물을 물리적으로 분리해야 한다.

## 8. 초기 `hybrid_cv_act_package.zip`과 현재 소스 관계

2026-07-09 초기 패키지에는 Python 소스 4개가 있었다.

- `hybrid_cv_act_client.py`
- `hybrid_detect_once.py`
- `hybrid_save_pose.py`
- `opencv_block_detector.py`

현재 `lerobot84.zip`의 네 파일은 모두 초기 패키지와 내용이 달라졌다. 초기 패키지에는 cwd 기준 `top_detector_calib.json` 경로와 옛 detector CLI `--calib`를 사용하는 스크립트가 남아 있지만, 현재 detector는 `--config` 체계다.

따라서 초기 패키지의 `install_hybrid_files.sh`를 현재 저장소 위에 다시 실행하면 최신 파일을 과거 버전으로 덮어쓸 위험이 있다. 이 ZIP은 **설치 패키지가 아니라 역사 자료**로만 보관해야 한다.

## 9. 경로·설정 일관성 감사

`/home/eslab/...` 같은 사용자 절대 경로가 현재 활성 커스텀 코드에 대량으로 박혀 있지는 않다. 대신 다음과 같은 **기준 혼용**이 문제다.

| 문제 | 현재 예 | 위험 | 정리 방향 |
|---|---|---|---|
| root 기본값 고정 | 세 shell script의 `$HOME/lerobot` | 설치 경로가 다르면 실패 | 스크립트 자신의 위치에서 repo root 계산, `LEROBOT_ROOT`는 override만 허용 |
| 경로 resolver 미통일 | `hybrid_paths.py`는 repo 기준, `safe_config_io.py`의 raw relative path는 cwd 기준 | 실행 위치에 따라 다른 파일을 읽음 | 모든 프로젝트 경로를 하나의 resolver에서 생성 |
| runtime 환경변수 이름 혼용 | Python은 `LEROBOT_RUNTIME_CONFIG`, SmolVLA 스크립트는 `RUNTIME_CONFIG` | 같은 설정을 두 이름으로 관리 | 하나로 통일하고 과거 이름은 deprecation alias |
| 활성 runtime 중복 | `hybrid_runtime.json`, `hybrid_runtime_smolvla.json` | 잘못된 observe 포즈 사용 | 하나의 canonical runtime만 유지, 장비별 override 분리 |
| root 파일과 하위 폴더 혼재 | detector는 `configs/`, runtime/verifier는 root | 파일 위치 추측이 필요 | 모두 `project/config/`로 이동 |
| 자산 위치 혼재 | `assets/opencv/top_background.png`, root의 `target_empty_reference.png` | config 이동 시 참조 깨짐 | 모두 `project/assets/opencv/`로 이동, config 기준 상대 경로 사용 |
| 장비 기본값 고정 | `/dev/so101_*`, `/dev/cam_*` | 다른 PC·udev 이름에서 실패 | `.env` 또는 단일 project config로 모음 |
| 네트워크 기본값 고정 | `100.85.69.64:8080` | GPU PC 주소 변경 시 실패 | `project.env`에서만 관리 |
| 모델 ID 고정 | `eslab1234/smolvla_red_full_126ep_lora_r64_20k_v1` | 새 모델 시험값과 소스가 어긋남 | 명시적 experiment profile 파일로 이동 |
| HF cache 구조 고정 | `~/.cache/huggingface/lerobot/$HF_USER` | cache 위치 변경 시 병합 도구 실패 | LeRobot/HF API 또는 `HF_LEROBOT_HOME` 사용 |
| 생성물 경로가 repo 내부 | `debug/client_camera_inputs` | 압축·백업 크기 급증 | 기본값을 repo 밖의 `var/` 또는 XDG state/cache로 이동 |

## 10. 즉시 해결해야 할 문제

### P0 — 실행 자체를 막는 문제

1. `merge_grasp_v2_datasets.py` 14행에 닫는 괄호가 하나 더 있어 Python 문법 오류가 난다.

### P1 — 실제 로봇 실행 전 확정해야 하는 문제

1. **observe 포즈 기준 파일이 불명확하다.** 현재 실행기는 `hybrid_runtime.json`을 쓰지만 이후 합의 후보 값은 다른 백업과 더 가깝다.
2. **공통 안전 축척이 wrist-roll과 gripper까지 제한한다.** 제외가 의도라면 코드·테스트를 함께 바꿔야 한다.
3. **LoRA adapter-only 저장소 로딩 경로가 불명확하다.** 비동기 `policy_server.py`는 단순히 `policy_class.from_pretrained(...)`를 호출한다. 반면 저장소의 rollout 경로는 `PeftConfig`와 `PeftModel.from_pretrained`를 명시적으로 사용한다. Hub 저장소가 full/merged weights를 포함하면 동작할 수 있지만 adapter만 있다면 비동기 서버에서 실패할 가능성이 있다. 실제 모델 저장소 내용을 확인해야 확정할 수 있다.
4. **기록 action과 물리적으로 전송된 action이 어긋날 수 있다.** 기록기는 teleop의 요청 action을 저장하지만 follower 안전 제한이 실제 전송값을 바꿀 수 있다. 학습 데이터에는 실제 전송·실행된 값이 들어가는지 검증해야 한다.

### P2 — 기능과 유지보수 문제

1. `opencv_target_verifier.py`는 독립 실행만 되고 현재 추론/FSM에 연결되지 않았다.
2. `target_verifier.json`의 `min_component_slot_overlap`은 현재 Python 코드에서 읽지 않는 미사용 키다.
3. `hybrid_runtime_smolvla.json`은 현재 참조되지 않는 orphan 설정이다.
4. `hybrid_save_pose.py`는 백업이 생긴 것처럼 출력할 수 있는 구조지만 실제 writer는 backup을 만들지 않고 `None`을 반환한다.
5. `opencv_target_verifier.py`에는 중복된 설정 코드와 정리되지 않은 주석이 남아 있다.
6. 레거시 ACT/Diffusion FSM은 grasp 성공 확인 없이 시간이 지나면 placed count를 올린다.

## 11. 정적 검증 결과

| 검증 | 결과 |
|---|---|
| Python AST/compile 검사 | `merge_grasp_v2_datasets.py`만 문법 오류, 나머지 검사 대상 통과 |
| 현재 shell script 3개 `bash -n` | 통과 |
| 주요 JSON 5개 파싱 | 통과 |
| `pytest` | 환경에 설치되지 않아 실행 못 함 |
| `ruff`, `shellcheck` | 환경에 설치되지 않아 실행 못 함 |
| 실제 로봇·카메라·GPU 통합 시험 | 수행하지 않음 |

`compileall`은 검사 과정에서 `__pycache__`만 생성했으며 원본 소스는 변경하지 않았다.

## 12. 권장 최종 구조

공식 LeRobot 수정과 졸업과제 전용 코드를 분리하는 것이 핵심이다.

```text
lerobot/
├── src/lerobot/
│   ├── async_inference/              # upstream + 꼭 필요한 공통 수정만
│   ├── robots/                       # follower 안전 수정
│   └── grad_project/                 # 졸업과제 전용 패키지
│       ├── control/
│       ├── inference/
│       ├── perception/
│       ├── recording/
│       ├── tools/
│       └── paths.py
├── project/
│   ├── config/
│   │   ├── runtime.json              # 단 하나의 canonical 값
│   │   ├── detector.json
│   │   ├── target_verifier.json
│   │   └── project.env.example
│   ├── assets/opencv/
│   ├── scripts/
│   │   ├── robot/
│   │   ├── gpu/
│   │   └── tools/
│   └── docs/
│       ├── SOURCE_CHANGELOG.md
│       └── CURRENT_CONFIG.md
├── tests/grad_project/
└── var/                               # Git 제외
    ├── backups/
    ├── debug/
    ├── logs/
    └── outputs/
```

## 13. 안전한 정리 순서

1. **현 상태 동결**: 이 ZIP 해시와 Git 상태를 `audit/2026-08-06` tag 또는 보존 branch로 남긴다.
2. **P0 수정**: 데이터 병합 스크립트 문법 오류를 고치고 최소 dry-run 검증을 추가한다.
3. **실제 장비 기준값 확정**: observe pose, open gripper, 안전 축척 제외 관절, chunk 기본값을 로봇에서 확인한다.
4. **변경을 작은 commit으로 분리**:
   - `fix(async): preserve SmolVLA image geometry`
   - `feat(robot): synchronized target safety and watchdog`
   - `feat(project): add perception and recording tools`
   - `chore(project): centralize paths and configs`
5. **프로젝트 전용 패키지 이동**: `async_inference/`의 `hybrid_*`, `opencv_*`, recorder를 `lerobot.grad_project`로 옮기고 import를 갱신한다.
6. **경로 단일화**: root 자동 탐지 + 하나의 runtime 환경변수 + config-relative assets 규칙으로 통일한다.
7. **레거시 격리**: ACT/Diffusion client와 7월 9일 패키지는 `archive/legacy_act/` 문서 이력으로만 남긴다.
8. **생성물 이동**: debug/log/output/manual backups를 `var/` 또는 저장소 밖으로 옮긴다.
9. **회귀 검증**: unit tests, shell 검사, JSON schema, 카메라 shape, LoRA load smoke test, 무토크/저속 실제 로봇 시험 순서로 검증한다.

## 14. 시기별 변경 지도

| 시기 | 확인된 변화 | 근거 |
|---|---|---|
| 2026-07-09 | 초기 OpenCV+ACT 패키지, cwd 기반 detector 설정, 별도 실행 스크립트 | 초기 ZIP, A/B |
| 2026-07-14~15 | 8개 pregrasp·drop/observe 설정, 경로 resolver, 안전 JSON 저장, detector 설정 체계, carry 중 drop pose의 gripper 제거 | 파일·백업·기존 이력, B/C |
| 2026-07-26 전후 | follower elbow 교체·재보정 이력, follower wrist-roll 범위 축소, leader 최소값 보정 | 코드·기존 이력, A/C |
| 2026-07-28 전후 | SmolVLA 기록 파이프라인, 성공/실패 discard 규칙, observe 복귀 분리 | 현재 recorder·기존 이력, A/C |
| 2026-07-30~08-02 | SmolVLA 런타임 분기, 640×480 비율 보존, 이중 정규화 수정, 입력 디버그 | 코드·백업, A/B |
| 2026-08-04 | 동기화 목표 제한, 추종 watchdog, 카메라 전송본 캡처 | 코드·백업·debug timestamp, A/B |
| 2026-08-05~06 | chunk 20, threshold 0.6, relative target 여러 값, wrist/gripper 제외 방향 등 추가 시험·논의 | 대화만, D |

## 15. 이번 감사가 하지 않은 것

- 원본 소스나 설정을 수정하지 않았다.
- 실제 로봇 PC의 현재 checkout이 이 ZIP과 동일하다고 가정하지 않았다.
- 대화에서 나온 시험값을 자동으로 “최종값”으로 채택하지 않았다.
- 디버그 이미지나 수동 백업을 삭제하지 않았다.
- 모델 Hub 저장소를 열어 LoRA 파일 구성을 확인하지 않았다.

## 16. 다음 작업의 완료 기준

정리가 끝났다고 볼 수 있는 기준은 다음과 같다.

- `git status`에서 필요한 소스·설정이 모두 추적되고 생성물만 무시됨
- 활성 runtime 파일이 하나이며 현재 로봇 검증값과 일치함
- 프로젝트 전용 모듈이 `lerobot.grad_project` 아래에 모임
- 모든 실행기가 어느 작업 디렉터리에서 실행해도 같은 config를 읽음
- 모델 ID·장비 경로·서버 주소·실험 파라미터가 한 profile에서 관리됨
- adapter-only/full/merged 모델 각각의 로딩 규칙이 문서화됨
- 기록 action과 실제 전송 action의 정합성이 테스트로 고정됨
- 초기 패키지와 수동 `.bak` 파일은 Git 이력으로 대체됨

---

이 문서는 2026-08-06에 전달된 압축본을 기준으로 한 **복구 가능한 가장 정확한 소스 기준선**이다. 실제 정리 작업은 이 기준선을 보존한 새 branch에서 수행해야 한다.


## 2026-10-21 후속 감사: 별도 TF-CAG 오프라인 소스

- 사용자가 이번 실험은 별도 소스로 보존하도록 명시했다. `src/lerobot/grad_project/inference/tfcag.py`와 `tfcag_experiment.py`, CLI `project/scripts/tools/evaluate_smolvla_tfcag.py`, 검사 `tests/grad_project/test_tfcag.py`를 추가했다. 기존 SmolVLA/서버/클라이언트 소스 및 체크포인트는 수정하지 않았다.
- 원논문 https://arxiv.org/abs/2602.17659 Eq.4의 액션 공간 적용: `a_null + omega*(a_cond-a_null)`. 동일575 체크포인트·영상·관절·초기 노이즈에서 지시문/빈 지시문으로 완성한 청크를 혼합한다. Flow velocity에 CFG를 적용한 구현과 구분하며, 학습된 VA prior나 언어 null에 대한 학습을 가정하지 않는다.
- 강도0/1은 null/기존 예측을 정확히 보존한다. 1.25/1.5/2.0을 사전에 고정하고1.5를 주 비교로 기록했다. 모든 강도·색상·데이터 출처를 보존하며, 실제 블록 위치·성공률·폐루프 rollout으로 해석하지 않는다. 로봇 연결·모터 명령·학습·업로드는 없다.
- 검증: 혼합 endpoint/외삽/비정상 입력 검사8개 통과, 추가한4개 파일 ruff check/format 통과. GPU smoke56개 관측에서 기존 저장575 예측과 최대 차이0, 센서 입력·노이즈 일치, 가중치 SHA 불변을 확인했다. 전체 실험 상태와 결과는 `var/research/smolvla_575_tfcag_pilot_20261021/`의 status/manifest/COMPLETE로 확인한다. 전역 하드웨어 회귀 검사는 이번 독립 오프라인 코드에 적용하지 않았다.

## 2026-10-21 후속 감사: 지시문별 시연 행동 FM 손실 진단

- 별도 소스 `src/lerobot/grad_project/tools/instruction_loss_probe.py`, CLI `project/scripts/tools/probe_smolvla_instruction_loss.py`, 검사 `tests/grad_project/test_instruction_loss_probe.py`를 추가했다. 기존 SmolVLA/학습기/서버/클라이언트 코드는 수정하지 않는다.
- 기존 고정 관측에서 생성 노이즈 때문에 중복되던 관측만 제거하고, recorded opening 이후 입력은 제외한다. 올바른/반대 지시문에 동일 영상·state·정답50행동·FM noise/time을 제공한다. 체크포인트 전체 동결·inference_mode로 계산하며 optimizer나 로봇 연결은 없다.
- 팔5축·그리퍼·전체6축, 놓기 직전15명령 및 하강 중 first5,5/15/30/40/50 horizon을 별도 집계한다. 일반 FM 분포4draw와 release anchor의 고정t=0.1/0.5/0.9×4noise를 분리한다. 각 모델 자체 processor를 사용하므로 지시문 간 paired difference를 먼저 해석하고 모델 사이 raw loss를 같은 척도로 간주하지 않는다.
- 검증: 시간·episode/axis padding 마스크, 반복 관측 제거, margin 부호, episode→color 평균 계산10개 검사와 추가3파일ruff check/format 통과.575 smoke16관측에서 native loss 일치·반복 실행 일치·동일 지시문 대조 최대 차이는 모두0이었다. 전체 결과와 완료 여부는 `var/research/instruction_loss_alignment_20261021/{status.json,validation.json,COMPLETE}`로 확인한다.
- FM velocity MSE는 행동 likelihood나 실물 작업 성공률이 아니다. 반대 지시문 장면의 OOD 가능성, noisy target에 정답 행동이 일부 포함되는 FM 구조, 재사용한 평가 데이터 및 부모 모델의 학습 노출을 한계로 남긴다. 작은 margin을 실제 혼동이나 과거 실패의 확정 원인으로 해석하지 않는다.

## 2026-10-22 후속 감사: LoRA-SP 이식 가능성 검증

- 사용자 요청에 따라 `lerobot.grad_project.training` 아래 공유 bank 모듈·실행 검증기와 별도 CLI/13개 검사를 추가했다. 기존 정책/학습기/추론 서버/모터 코드는 수정하지 않았다. 공식 소스는 commit `dfbf57d1fae902a3796e4d6b76823ce49331b9be`로 `var/research/lora_sp_port_preflight_20261022/upstream/`에 읽기 전용 감사 자료로 보존하고, 외부 모듈을 실행·설치하지 않았다.
- 공개 학습기 기본값은 AdaLoRA이고, 공개 signed-score threshold 규칙과 논문의 비음수/목표 에너지 도달 규칙은 다르다. 이를 `upstream`/`paper` 경로로 분리했다. 각 경로는 독립 최소 이식이며 저자 실험의 완전 재현이 아니다. 소규모 bank 선택 예와 parameter 폭 문제, 전처리 버전 차이는 보고서에 명시했다.
- 실제865 모델의272개 projection에 rank128 bank를 추가했다. 초기 액션 청크/native 손실 차이0, Task1·Task2 네 관측으로 각4회 smoke update 시 세 모듈 모두 finite/nonzero gradient, 동결 기본 가중치 불변, 어댑터 파라미터 변화, 단일 전체 `model.safetensors` 저장 후 strict 재로딩 예측 차이0을 확인했다. 최대 CUDA allocation은 paper8.59GiB/upstream8.35GiB(batch4)다.4step 임시 checkpoint만 확인 후 삭제했다.
- 입력별 가중치라 dense merge할 수 없으며 전용 로더가 필요하다. 기존 서버에 model path만 바꾸는 배포, 정식 trainer/resume, 본학습 및 편향 개선 평가는 이번 범위에 포함되지 않는다.13개 단위검사, 추가5개 Python의ruff/syntax, project Python compileall 및 config JSON 파싱은 통과했다. 전역 setup 검사는 기존 `active.env` 결측으로 실패했고, 독립 GPU 검증은 저장된 실제 checkpoint/processor를 명시해 통과했다. 장비·네트워크·실물 회귀 검사는 하지 않았다.
- 결과·정확한 소스 SHA·원본 SHA·두 규칙별 trace·일회용 checkpoint SHA와 재실행 명령: `var/research/lora_sp_port_preflight_20261022/{report.md,conclusion.json,paper_smoke,upstream_smoke}`. 본학습이 진행 중이라고 보고하지 않는다.

## 2026-10-22 후속 감사: 사용자 승인 LoRA-SP865 본학습 pilot

- 이식 검증 뒤 사용자가 학습 시작을 요청했다. 별도 `training/lora_sp_train.py`와 CLI `project/scripts/train/train_smolvla_lora_sp.py`를 추가했다. 기존 정책/학습기/서버/로봇 소스와 원본 모델은 변경하지 않는다. 이전 이식 검증 시점의 ‘본학습 없음’ 기록은 당시 범위이며, 이번10k 실행은 후속 승인에 따른 별도 실험이다.
- 기존865150k에서 새로 시작, 원래865 데이터 중 기존 고정56episode 제외809episode 사용, rank128 공유 bank의paper 경로만 학습. PCGrad/RWFM/후기 보정127 추가/업로드 없음. 부모와 정규화 통계는 평가episode에 노출되었으므로 unseen 검증이라고 하지 않는다. 배치16/micro4/workers4,500 warmup→1e-4→cosine1e-5/10k, 색상 증강만 사용. 데이터·학습기·processor SHA와 전체 recipe는 실행 전manifest에 저장한다.
- 1k/5k/10k에서 전체 정책과processors,optimizer/RNG state를 임시 경로에 저장한 후 atomic rename. 전용 loader와 동일 recipe/source로만 resume한다. 별도2step smoke는 실제 배치16 학습/112 고정관측×2noise 평가/저장 및 strict 모델·optimizer 재로딩 통과. 완료된checkpoint를 로드하는 검사이며, 실제 중간 중단 후 끝까지 일치하는GPU bitwise resume 검사를 했다고 주장하지 않는다. 재개 이후 sampler 일치와 padding-weighted FM gradient는 단위검사로 검증했다.
- 17개 검사 통과, 추가3파일ruff check/format 통과, project compileall/20개shell의bash syntax/config JSON26개 파싱 통과. 전역setup은 기존active.env 결측으로 계속 실패하나 실제865 경로/processor/데이터30FPS·6축·2카메라를 확인한 독립 실행은 통과. 카메라·모터·네트워크·실물 회귀 검사는 실행하지 않았다.
- 출력 `outputs/train/smolvla_865base_lora_sp_paper_rank128_10k_20261022`, 명령/PID환경 `var/research/lora_sp_launch_20261022/launch.json`. PID2868990, 첫10step 진행 확인. 완료 여부는COMPLETE/status/로그로 판단한다. Task별 고정FM 평가는 실행되지만 FK방향/긴청크/색상별20mm 빈도·실물 성공률은 아직 평가하지 않았고, 통제된 ordinary-LoRA/fullFT 비교도 없다.

## 2026-10-22 후속 감사: LoRA-SP 학습 완료 및 고정 관측 FK 비교

- 위10k 학습은16932.48초에 완료됐다. 사용자 후속 요청으로 별도 evaluator/CLI/검사5개를 추가하고 기존865 대1k/5k/10k를 동일1515관측·정확한 지시문·초기noise로 비교했다. 기존 정책/학습기/서버/모터 소스는 수정하지 않았다. 생성물은 `var/research/lora_sp_slot_bias_20261022/`에 분리했다.
- 열기 이후 명령을 제외하고5/15/30/40/50prefix,50명령이 모두 존재하는 공통anchor 및 열기직전15명령을 따로 계산했다. 기존 URDF/평면/슬롯/중앙 기준을 재사용했다. Task2는 슬롯 방향,Task1은 중앙 방향을 양수로 두며 전체평면RMSE와 혼동하지 않는다. 긴청크도 기록장면조건 예측일 뿐 다음영상/접촉/블록이동/비동기queue 재생은 없다.
- 원래Task2 common50 평균 슬롯 방향1.914120→1.824940mm(감소0.089180mm),평면7.159680→7.107410mm. 슬롯 방향≥10mm episode17/25→16/25,≥20mm0/25→0/25;평면≥20mm2/25→2/25. Red/Green 평균은 조금 감소,Wood는 거의불변,Yellow는증가. Task1 release15 평면6.981429→7.051168mm,중앙 방향2.471919→2.880795mm. 후기보정자료의큰슬롯방향오차사건도유지된다. 큰편향해소개선이나기법의독립기여를입증하지못했고실물성공률은평가하지않았다.
- 기존865 예측 이전결과와최대차이0;4개weightSHA와42개metadata/processor/geometry/dependencySHA불변. 원래Task2 40/50명령25episode집계를별도로재계산해최대1.78e-15mm차이,모든색상별tailcount재구성일치.어댑터의팔명령출력은실제로변화했다.5검사·3파일ruff/format·compileall·JSON26·shell20 syntax통과.전체setup은기존active.env결측으로실패하며장비·네트워크·모터검사는이번오프라인범위에서제외했다.
- 보고서/CSV/그림은모든checkpoint·색상·출처를보존한다. 부모/정규화통계의평가자료노출,단일seed,동일recipeordinary-LoRA/fullFT통제군부재,과거실물순위의미재현을한계로명시했다. 학습연장은자동실행하지않았다.

## 2026-10-22 후속 감사:575 기준 세 기법 총50k 학습과 동시 실행 실측

- 후속 사용자 승인:575 시작/원래865 구성/동일809ep 조건의 장기 비교, 이번 실행은 **각50000 total step**으로 제한. 새 `training/pcgrad_continue.py`, `lora_sp_long_train.py`, `resource_probe.py`, `long_experiment.py`, `tools/lora_sp_long_evaluate.py`, 검사 파일을 추가했다. 기존 정책/서버/로봇/역사적 학습기와 모델은 변경하지 않는다. PCGrad continuation은 고정 snapshot SHA `bc175cab02fb6a4d0a7c49296e071c06ada585f4e36661c6d6146356471df546`에서 분리했으며 backward·augmentation AST와 sampler,gradient 조합의 동등성을 검사했다. 차이는 경로/상한/로깅/저장·진단 hook이다.
- OFF/GLOBAL는 원래10k 체크포인트의 가중치/optimizer/scheduler/RNG를 복원해40000 추가, LoRA-SP는575부터50000 신규 학습.150k는 학습률 horizon만 유지하고 실행은50k에서 멈춘다. 모든모델 batch16/micro4/workers2/seed1000, 동일865 processors와배치·증강·FM RNG. 데이터는수정하지않고후기127/RWFM은추가하지않는다. 각 모델의trainable범위/LR/auxiliary 차이는manifest에명시했다.
- 실제40update probe에서micro4 OFF+LoRA-SP는OOM(최대24184MiB/여유67MiB),micro2 조합은두작업완료(최대20583MiB/최소여유3668MiB). 첫실패는새profile실행에한정되고원본체크포인트는보존됐다.두fullFT동시실행을검증한것이아니다.각작업의단독/동시속도기록상총시간단축근거가뚜렷하지않아,본학습은원래micro4를유지한 **OFF→GLOBAL→LoRA-SP 순차**로선택했다.
- 첫40개fresh575 LoRA-SP 데이터·증강·noise/time fingerprint가원래fullFT와정확히일치,첫FM차이2.62e-10.575 baseline+865 normalizer의56관측 재현차이0으로새평가기경로를검증했다.6개신규guard검사+기존4개누적검사=10통과,소스6파일ruff/format/compile 및JSON26/shell20syntax통과.전역setup은기존active.env결측으로실패하며장비·네트워크·모터회귀검사는이번오프라인범위에서제외했다.
- 출력 `outputs/train/smolvla_575base_original865_three_methods_50k_20261022`의launch/supervisor/sourceSHA/원본stateSHA/resourceprofile/status로진행을확인한다.감독PID3536482,OFF child3536487,10000이후실제업데이트를확인했다.ON과LoRA-SP는대기상태다.50k종료뒤30k/50k동일budget별1515관측FK평가와OFF대조표가자동실행된다.평가scene의부모/통계노출과실물폐루프미측정한계는유지한다.


## 2026-10-25 후속 감사:575 기준 세 기법50k 완료와 독립 검산

- 위 실행의 OFF/PCGrad/LoRA-SP 세 모델 모두 총50000스텝 및1515고정관측 자동평가 완료. 평가완료2026-10-25 04:05KST. 기존 ‘대기/학습 중’ 기록은 당시 상태이며 현재 COMPLETE/status가 완료를 확인한다.50k초과 추가학습은 실행하지 않았다. PCGrad14253/50000회 투영, 동일 배치·증강·noise/time/LR 조건 확인.
- 같은50k OFF/PCGrad/LoRA-SP 원래Task2 긴50 슬롯방향3.579219/3.697959/3.307400mm,놓기직전15 슬롯방향2.564570/2.349117/3.009493mm. Task1 놓기직전15 평면19.322911/17.179912/18.521967mm. 일부 이익은 있으나 작업·색상·구간 상충이 있어 Task2편향의 일관된 해결로 결론내리지 않는다.30k 및Clean/후기보정 자료도 모두 보존했다.
- 원시저장예측에서7모델350개원래Task2 40/50 집계 독립재계산 최대차이3.55e-15mm,색상별10/20mm tailcount 재구성일치. 기존575예측재현차이0,평가전후weight불변. Task2긴50 슬롯>=10mm 에피소드18/25,16/25,21/25;>=20mm8/25,7/25,8/25. 실제 블록실패빈도가 아니다.
- 평가출력 아래 result_report.txt/result_conclusion.json/30k50k요약CSV/색상비교PNG·PDF/탐색적기록에피소드bootstrapCSV/report_validation.json을 작성했다. 학습·정책·평가기 소스를 추가변경하지 않았다.단일seed·부모/통계노출·재사용관측·LoRA-SP레시피차이·과거실물순위미재현 한계를 명시했다.장비·네트워크·모터·폐루프·신규queue재생은 실행하지 않았다.


## 2026-10-25 후속 감사:저장20k·40k 평가와4시점추이

- 사용자승인으로새학습없이저장된OFF/PCGrad/LoRA-SP20k·40k를기존평가기에서동일1515관측/노이즈로평가완료. source변경없음,기존30k·50k와합쳐13모델의평균/색상/큰오차/추이CSV와보고서·그림을별도evaluation_20k_50k_curve에저장.평가manifest의과거865pilot template제한사항2문장을실제575부모/865통계/통제군조건으로명시정정했고사례·weightSHA·예측·소스는불변이다.
-40k PCGrad 원래Task2 긴50슬롯3.20107→2.86877mm(-10.38%),놓기직전2.06250→1.88548mm.대신Task1평면16.76309→17.74946mm(+5.88%).Task2 >=20mm슬롯5/25→3/25이나전체평면13/25→14/25.부분효과는있으며두작업/모든색상일관해소는아니다.사전5조건동시개선은8비교중0. OFF20→40k는두작업평균동시개선,40→50k는동시악화라지속적인Task1대Task2상충추세를확인한것은아니다.
- 신규7모델350개episode-horizon 독립FK재집계차이3.55e-15mm,baseline예측차이0/모든점수정확일치/weight불변/13모델tailcount재구성일치.탐색적기록episode bootstrap은seed재현성·확증검정이아니며Task1유지/악화를확정하지않는다.추가seed나50k초과학습·로봇·queue재생을자동시작하지않았다.


## 2026-10-25 후속 감사:새seed1003·1004의40k OFF/PCGrad 재현 승인 및 시작

- 사용자승인으로새감독모듈 training/pcgrad_seed40k.py와검사파일을추가했다.기존학습·모델·추론·로봇소스는변경하지않는다.원래575에서새로시작하는OFF/ON총4회각40k,seed1003/1004를사전고정했다.기존150k학습률horizon과batch16/micro4/workers2/원래865통계·809ep를유지한다.후기127/RWFM/LoRA-SP를추가하지않는다.
-14개검사통과(새8+기존6),소스2파일ruff/format,프로젝트compileall/JSON26/shell20syntax통과.기존active.env결측으로전역setup은실패하나명시적실제경로사용.기존40k평가를읽기전용으로로드하고aggregate를복사된synthetic-label자료로dry-run해확인했으며이는효능결과가아니다.장비·네트워크·모터검사는오프라인범위에서제외했다.
- 사용자서비스smolvla-575-pcgrad-40k-seeds1003-1004-20261025.service로순차감독시작,Restart=no.실데이터12step쌍사전검사뒤본학습,각쌍종료뒤1515고정장면FK평가/동일입력통제검사/세seed집계.오류시중단하고원본및출력보존.출력outputs/train/smolvla_575base_pcgrad_seeds1003_1004_40k_20261025의plan/launch/status로상태확인.아직신규seed효과결과는없다.
- 소스와데이터메타·processor·seedmanifest·evaluationcase SHA를고정.40k사전종료·동시5지표기준·모든색상/출처보고·freshseed별효과분리.50k결과에서40k를탐색선정한사실,평가관측/통계노출·실물미평가한계유지.원래source및가중치삭제/덮어쓰기없음.


## 2026-10-26 후속 감사:동일색상·파지후목표대조학습설계

- 사용자설계요청에따라별도var/research/same_color_goal_contrast_design_20261026에설계txt/JSON과실제데이터후보·검산CSV/JSON을작성했다. 신규학습소스/GPU학습/기존서비스변경없음. 원래865의809FMepisode/56exclusion/190placementaux후보를유지한다.
- 후보는Task1/Task2각95개(Red35/나머지각15);자동열기189개,Task1Yellow681누락. 아직영상검증된성공/목표는0개이므로190개유효배치라고주장하지않는다. 원래Task2색상범위와후기127범위를혼동하지않도록명시했다.
- 배치8일반+4쌍,정답FM유지,목표교체/동일관측지시문교체대조,중복정답·겹치는목표마스크,context전용특징/정답action누출방지,고정시각goalteacher후보/학습용head,새sampler용matchedOFF필요를설계했다. Sigma-agent전체재현/성능보장은아니다. 설계계수·40k는후보값이고본학습승인·실행으로취급하지않는다.
- episode중복/평가누출/작업색상집계/자동후보/메타SHA검산통과. 기존진행PCGradsourceSHA불변확인. 학습구현·gradient/VRAM/native패리티·영상성공검토는아직안했으며명확히미완료로기록했다.


## 2026-10-26 후속 감사: PCGrad 중단 및 목표대조 새 ON/OFF40k 시작

- 사용자명시지시로기존PCGradseed서비스중단. 완성1003OFF40k·중단GLOBAL7750진행/기존저장분·모든자료보존. 새사용자서비스smolvla-575-goal-contrast-40k-20261026.service로seed1010의575freshON40k→OFF40k→13checkpoint고정FK평가를순차시작. Restart=no/오류중단/소스와입력SHA핀/기존정책·추론·학습소스불변. 출력outputs/train/smolvla_575base_goal_contrast_pair40k_20261026의plan/launch/status가실제조건.
- 영상189개후보검토에서대부분열기명령후4frame만남아완전안착/적층안정목표를보증못함. 반례와폐기주석보존후목표를실제놓기직전도착keyframe(release-1)으로명시적수정. 현재놓기전15frame은release-16..release-2,운반은보수적frame40이후. 불명확한Red4개와열기누락681은aux만제외185개;원래865의809FMepisode·56exclusion·HIL변경없음. 후기127보정자료없음. 목표는성공라벨아님.
- 목표teacher는동결575Top시각특징,고정목표영역바깥gray마스크·공간4x4·고정직교256projection으로외부배경지름길완화. 현재입력그대로. 지역gripper/과거블록단서는남아효과판정은실제생성액션FK로함. 보조head는학습전용이고추론에미래영상/ID/작업별모델없음. 두arm동일embedding동결/355.43McoredenseFT/8일반+4색쌍/batch16micro4/FP32-BF16. lambda0/0.1만변경;0.1은학습시연초기gradient약5%크기로보정,평가자료선택없음.
- 실제GPU정확동등성·query정답액션/noise/time누출0·언어변경감응·실제공유정책gradient·실제청크변화·native저장재로딩0차이확인. 최종12step쌍의초기가중치/샘플/증강/노이즈/시간/LR/최초손실일치. peakallocated10.31/10.15GiB.15개검사·scopedruff/format·compileall/JSON26/shell20통과. 기존active.env결측지속,명시경로사용;장비/네트워크/모터미실행. 원래source수정없는독립구현5파일+검사1파일을CUSTOM_FILE_MANIFEST에등록.
- 본ON16:09KST첫optimizerstep확인. 새효능결과아직없음. 단일seed/기존평가관측재사용/부모·통계노출/실물없음/목표분류와행동개선구별을유지. 자세한증거는registry와numerical_preflight_final/validation.json,smoke_final/matched_controls.json에보존.


## 2026-10-28 후속 감사:목표대조40k결과/평가설정복구

- ON/OFF40k둘다완료·실제40000입력통제검사통과. 자동평가만legacy기준파일설정old_experiment누락으로학습후중단됐음. 별도evaluation_request의복사metadata에만기존reference경로추가,원래계획/실패로그/모델/학습·정책·평가소스보존한채13모델×1515동일관측재평가완료. 새결과var/research/goal_contrast_comparison_20261028,원래pipeline상태에복구경로명시. 재학습/로봇/업로드없음.
- 사전40k:Task2긴50양수슬롯2.14938→1.86436mm(−13.26%,절대0.285mm),놓기15슬롯1.46673→1.46362거의동일,놓기평면6.19673→6.52661악화. Task1놓기평면13.78816→13.92329약1%악화. 초록/나무긴구간개선이나Red평균악화,Green놓기직전도악화. 슬롯1cm16/25→14/25·2cm1/25→0/25지만전체평면2cm2/25→3/25;단일지표성공주장금지.
- 기존CleanTask2ON이OFF보다일부악화,부모대비Clean평면오차도커짐. 1k는5descriptive조건통과하지만Task2부모보다나쁜초기단계,10k평균개선에도2cm슬롯빈도악화,학습전체일관우위아님.40k사전endpoint유지. 양수방향오차는signedbias/자연어혼동의직접증명이아님;실물·재현성·엄밀unseen주장없음.
- 기존baseline예측차이0·13가중치SHA불변·원래source/inputSHA불변. 독립300episode-window/FK4지표차이0,15600tailcount·13모델array검산통과. 모든color/출처/곡선/실제threshold사례/조건부CI/보고서/PNG/PDF보존. 작은조건부episodeCI를학습seed검증이나동등성검증으로취급하지않음.

## 2026-10-28 후속 감사:관절명령 FK 위치손실

- 사용자명시요청으로별도position_loss/train/preflight/experiment모듈과수학·시점·패딩guard10개추가. 기존SmolVLA/기존trainer/추론소스불변. 같은575·원래865809episode·fixed865정규화·seed1010·batch16/micro4·기존학습범위와LR 유지, 위치손실ON하나40k상한. 완성된목표대조OFF를재사용; 새fullOFF학습없음. 새출력outputs/train/smolvla_575base_position_loss40k_20261028. 업로드/로봇이동없음.
- 학습중flowvelocity에바로FK를적용하지않음: `x_t-t*v_pred`의학습용관절명령추정치를역정규화후미분가능TorchFK에입력. 본래FM전체유지,검토185placement의future-index별운송/열기직전범위에자기시연동일시점의table-planar위치MSE추가.10mm스케일,lambda0.0012/1000warmup은3개학습배치의action-expert그래디언트대비약5%median으로선택. 생성10step청크와학습추정치/실물블록/수초closedloop를동일시하지않음.
- 독립NumPyFK·finite-difference·native선택gradient/정규화/모델저장재로드검사통과,aux-only갱신이실제native청크변경.21관련tests·ruff통과.66projectPython메모리compile/26JSON/20shellsyntax통과.전역설정checker는기존active.env누락으로실패;명시적plan경로사용. 하드웨어검사없음.
- 독립OFF12step이이전OFF와완전동일숫자일거라는가정은틀림:같은초기core/입력/noise/LR·첫FM차이0이지만후속FM최대0.0015714차이. 원래FM만반복한full-gradientrelativeL2≈0.006199,위치OFF≈0.006300으로비슷한수치변동확인. 관측한수치변동을숨기거나효과로해석하지않고원본plan/초기preflight보존·전파검사강화·shadow결과기록. 실제저수준원인을확정한것은아님.한seed의미세한성능차이는재현성입증아님.
- 동일56관측×BASE575/control/preflight업데이트정책의평가wiring검증통과:기준575예측차이0,모든weightSHA불변. 사용자서비스smolvla-575-position-loss-40k-20261028.service로ON40k→13checkpoint고정평가시작·active/running확인;12:23KST120update까지정상,본학습효과는아직미평가. 기존OFF및모든이전모델보존.
- 추가read-only런타임회귀진단PASS15/SKIP3/FAIL0;실행중policyserver/양단캡처/실제motortrace가없어해당검사skip. 회귀·mockmotor테스트는기본calibration캐시쓰기권한으로4개setup오류가났으나HF_LEROBOT_CALIBRATION을/tmp/position-loss-test-calibration으로분리해재실행10개모두통과;소스변경/실제장치접속없음. 신규관련21tests와합계31개통과.

## 2026-10-29 후속 감사:위치손실40k결과검토

- ON40k및13모델동일1515예측조건평가완료(2026-10-28 22:17:22KST). 실제40000입력통제검사통과. 사용자검토요청에따라read-only독립수치검산·색상/전체곡선/크게틀린시연/조건부CI/보고서/PNG·PDF작성. 새결과var/research/position_loss_review_20261029,run/result_review_20261029.json참조. 기존학습·평가코드/모델/정의불변,새학습·업로드·로봇없음.
- 고정40k핵심평균모두OFF보다큼:Task1놓기평면13.788→14.379mm,Task2긴슬롯2.149→2.354/평면7.458→7.974,놓기슬롯1.467→1.647/평면6.197→6.519. 빨강·초록양수방향감소하지만나무·파랑증가,빨강long/초록release전체평면은악화. 슬롯2cm사례1→0만으로성공주장불가:슬롯1cm16→17,전체평면2cm2→3. CleanTask2도악화,후기보정127일부개선은분리보고. 현재설정의유효성근거미확보.
- 13weightSHA불변·91array shape/finite·이전OFF/575예측차이0·2275selectedepisode-window 독립5지표오차<=1.42e-14mm·2080색상thresholdcount검산통과. 기존열림threshold포함last15와엄격pre-trigger15보조민감도모두같은방향.1k유리한일부조건/10k20k부분개선으로primary40k결론변경안함. 조건부episodeCI를seed재현성통계로사용하지않음. 학습용중간추정치위치손실이native10step생성에일관개선으로연결되지않았다는관측이며확정된실패원인분석은아님.

## 2026-10-29 후속 감사:학습추정치/native생성단계진단

- 사용자승인범위의read-only275조건OFF/ON40k 진단완료. 별도tools/position_flow_probe와4unitguards추가,기존정책·학습·추론소스불변. 학습/optimizer/가중치갱신/로봇없음. 학습pair40과평가235조건,동일noise/time/영상/state/지시문. 새var/research/position_flow_probe_20261029에보고서·CSV·trace·PNG/PDF보존.
- 원래Task2놓기장면의teacher평균6.555→6.202mm개선에도native최종6.197→6.519mm악화.추론계산초반ON좋으나후반우위상실.단teacher의중·저noise위치MSE도일부악화,Task1학습표본은개선/평가표본은악화라단일원인확정불가. low-t추정오차계수t와위치MSE의국소t²감쇠는가능한손실설계문제이지검증된원인아님. episode조건부CI도주요차이에서0포함,추가장기학습자동시작없음.
- passive추적/정답action제거/마지막nativeupdate/역정규화차이0,모든가중치SHA유지. BF16scalar update와FP32cleanestimate미세차이분리,FP32Euler보조도주결론동일. 원래추가Task1/Task2예측기존파일차이0;CleanTask2일부command차이존재(OFFmax0.58398/ON0.38745)로해당subgroupbitwise재현주장제외·보고서에별도명시. sourcehash유지/ruff/새4+기존position10검사통과. denoising계산반복을실제팔의하강시간/누적rollout으로해석하지않음.


## 2026-10-29 후속 감사:저노이즈 위치벌점 1천 스텝 A/B 파일럿

- 사용자승인으로완성positionON40k의동일가중치·AdamW누적상태·전체RNG를복원한A/B각1000추가업데이트시작. A기존손실/B위치항에만clamp((0.5/t)^2,1,16)시간가중치;lambda0.0012·데이터·FM·배치·학습범위·기존LR일정유지. 실제상한41000,40500/41000저장,추가연장자동화없음. 기존575재시작이나기존OFF와직접통제비교가아님. denoising시간을실제하강시간으로해석하지않음.
- 새isolatedposition_late_pilot및6guards추가,16관련tests/scopedruff통과. 실제8update조건일치검사통과·첫FM차이0·B가중치실적용평균2.3011·유한gradient·VRAM10.1463GiB.4nativeexport×56평가wiring통과,575예측차이0/원본가중치불변. 모든기존frozen소스/모델유지.
- outputs/train/smolvla_position_late_pilot_20261029에사전검사·정확한실행argv·모든상태보존. 사용자서비스smolvla-position-late-pilot-20261029.service 16:01:09KST시작/active검증,Restart=no/KillMode=control-group. A→B→동일배치검사→6checkpoint×1515고정조건native청크평가자동화. Task2방향/전체위치/색상별1·2cm사례와Task1/Clean유지동시확인. 효과결과아직없음. 단일seed·재사용장면·명령FK·실물/누적feedback부재한계유지.


## 2026-10-29 후속 감사:저노이즈 위치가중치 파일럿 결과

- A/B각1000추가학습및6모델×1515고정조건평가완료. 같은초기ON40k·AdamW누적상태·1000입력/noise/time/LR/마스크통제통과,B가중치실적용평균2.38544. 기존가중치/소스변경없음. 새학습연장없음.
- 최종A→B:원래Task2긴50슬롯2.91449→2.97373mm/전체평면8.37334→8.46704,놓기15슬롯2.06573→2.13907/전체평면6.09530→6.16838;Task1/Clean놓기평면도B더큼. 원래시작40k대비놓기전체오차는A/B둘다감소하나슬롯방향은증가. 색상일부약0.06mm양수방향감소도평면오차악화동반. 긴25시연슬롯1cm13/25·평면2cm5/25로A/B동일.500스텝부분이점도작고혼합됨. 이번설정의이득근거미확보.
- var/research/position_late_pilot_review_20261029에한글보고서/전체체크포인트/색상/시연tailCSV저장. 독립360macro×3metric재집계차이<=7.11e-15mm,7200색상threshold검산,BASE40k기존ON40k예측전체그룹차이0,모든핀해시유지. 짧은단일seed·녹화장면명령FK결과를실물성능/원인확정으로확장하지않음.


## 2026-10-30 후속 감사:575/865자체열기시점/색상별궤적

- 사용자승인read-only캐시예측진단완료. 별도release_event_audit+7tests추가,기존정책/학습/평가기준/가중치변경없음. var/research/release_event_audit_20261030에30pagePDF/30PNG/색상·조건·누락열기·공통열기대응·rawXYZ·한글보고서저장. 새추론/학습/실물없음.
- r-47시작50청크/연속3판정은r뒤열기를확정할수없는우측관측제약확인,GT140조건event47검증. last15관측별청크로넓혀자체열기시점측정해도원래자료에서865가575보다작은위치오차:Clean3.4533→2.8883mm,원래추가4.3453→3.1190. 양모델공통열기조건만으로도같은방향. cm단위실물문제/순위재현에는실패했으며평가창하나가원인이라고확정하지않음.
- 놓기뒤팔빼기/상승이청크후반cm이동을포함,전체청크끝을블록놓기좌표로대체하면잘못분류가능. 전체노이즈/색상/원래·후기자료/정밀도/25·35·45판정민감도분리보존.17,340행독립sliding-window일치/11관련검사/ruff통과/입력해시유지. 오프라인지표에서개선미확인과실물효과부재를구분;이번감사가기법의효과를입증한것도아님.


## 2026-10-30 후속 감사:실제정답/오답시연·관절편향대조

- PIMS이전승인작업재개,별도goal_control_audit+5tests추가.105고유시연의열기직전15명령에서다른Task2정상/실제Task1오답대조,자기자신은순위검사제외. 기존방향지표가모든색상/출처대조쌍에서오답에더큰값부여,AUC1.0. 원래자료정상방향3.134/오답65.582mm,전체평면구분AUC0.972(노랑일부겹침보존). 이것은실물성공률/모델정확도가아님.
- DLS명목관절변경280시퀀스/4200프레임으로10/20mm편향주입,그리퍼그대로,최대관절변경5.144도. 전부목표0.05mm이내(최대0.049881mm),독립FK차이1.67e-16m. 원래자료10→9.99880/20→19.99778mm,점진0→20mm는평균9.99773/마지막19.99780. 단위응답확인이지물리적실행가능성검증아님.
- 저장575/865의관측된열기위치목표최근접보조진단도수행;원래Task2의72/72·65/65가각각Task2목표에가까움. 일부슬롯방향흐름/정밀적층문제부재로확장하지않음. source/data/model기존파일보존,새학습/추론/로봇없음.
- 새5+기존7검사12통과/ruff통과/210순위행독립재검산일치/4200관절명령검산. var/research/goal_control_audit_20261030에한글보고서·source스냅샷·시연쌍점수·색상별AUC·주입NPZ·그림보존. 평가지표가기구학1~2cm오류를못잡는다는근거는없으나실물실패/순위재현검증은여전히미확립.


## 2026-10-30 후속 감사:실제최종10step청크역전파검증

- 사용자승인단기검증완료. final_chunk_preflight+5guards추가,기존policy/서버/trainer불변. publicpredict의no_grad를삭제하지않고동일내부_get_action_chunk로10회native생성후위치손실역전파. 기존추론차이0/정답action오염차이0/10단계모두비영점gradient,vision/fusion/expert/실제state_proj도연결. 모델export/새장기학습/로봇없음.
- 같은기존모방OFF40k에서A FM/B FM+최종위치손실각4회. 반복10학습장면/별도20장면,동일새AdamW1e-6·noise/time·입력·evalmode·micro1조건. 학습Task2RMSE5.115→A3.638/B3.268mm이나별도추가Task2 7.485→8.103/8.219,CleanTask2 6.578→7.141/7.382로개선근거없음. 방향지표도별도장면B우위없음. 구현가능성과성능효과를구분.
- 최초rawNPZ저장명이겹쳐train4예측이probe4에덮임(점수CSV/계산불변)발견. 최초output/source보존·atomicmergeguard추가·v2별도동일4회검증. 최종var/research/final_chunk_preflight_20261030_v2의180raw예측독립FK검산최대2.503e-5mm·15tests/ruff통과·모든입력해시유지. 반복초기는동일하지만업데이트후개별RMSEmax0.456mm변동,이를seed재현성/미세기법효과로주장안함. 한글보고서/그래프/원시예측보존,자동연장없음.


### Native final-chunk FK auxiliary40k — 2026-10-30

- User explicitly authorized long training. New isolated `final_chunk_train.py` / `final_chunk_experiment.py`; original policies, inference, frozen trainers/evaluator and existing models preserved. Run `outputs/train/smolvla_575base_final_chunk_fk40k_20261030`; service `smolvla-575-final-chunk-fk-40k-20261030.service`, Restart=no, KillMode=control-group. Original575285k start, cap40000; reuse existing matched ordinary goal-contrastOFF40k, not a continuation from the four-update preflight. No upload/robot.
- Original865 data revision/split, 809training/56excluded, HIL retained, corrected127 excluded; seed1010, batch16, FMmicro4, color-only augmentation, fixed865 normalizer, AdamW/LR/schedule identical to historicalOFF. Native355428576 trainables except frozen token embedding. Preserve historical150k LR horizon while stopping40k, to retain the existing comparison.
- Objective: nativeFM + lambda*mean-active-scene(mean-valid-future planar FK squared error/(10mm)^2). Lambda peak0.0012, ramp1000. Additional actual native10Euler/50command sampler runs with gradients in eval mode; all10steps/prefix cache connected. Supervise reviewed185 episodes, each matching future index from transport start through release-1; padding/opening excluded. Final-chunk means the completed generation, not only command50 or the entire multi-second rollout. No target action enters the sampler. FM remains native train-mode, backward first; auxiliary micro4 second; inference unchanged.
- Prior native-forward/target-taint maxdifference0, all10stages and vision/fusion/expert/state gradients verified. New loss-accumulation/RNG/mode tests + previous geometry/native tests20pass; scopedruff/format pass. Dedicated final-noise generator does not consume FM/augmentation RNG. OFF/ON12update controls match initial core/batches/augmented inputs/FMnoise/time/LR, firstFM difference0. BF16 postupdate control deviations retained; no bitwise reproduction or tiny-effect claim. Micro1 resource traces retained; chosen micro4 smoke matches main, 12.1112GiB peak, warm mean1.898s/update (short timing, ~21h extrapolation).
- Three native exports (BASE575 and12update OFF/ON) each56contexts passed frozen evaluator wiring; this smoke is execution proof, not efficacy. Main saves1k/5k/10k/20k/30k/40k plus optimizer/allRNG and source pins, checks Task1/Task2 fixedFM probes, then scores all13 baseline/OFF/ON checkpoint cases on fixed1515conditions. Color and1/2cm directional/planar tails retained. Status candidate/RUNNING; no main efficacy results yet. Recorded-observation commandFK does not measure closed-loop accumulation/physical success, and source/normalizer exposure, nominal URDF and single-seed limitations remain.


### Dataset-guided offline MuJoCo rebuild — 2026-10-30

- User authorized rebuilding the simulator while looking at actual dataset images. New isolated `src/lerobot/grad_project/simulation/`, `project/config/simulation/so101_dataset_v1.json`, Apache-2.0 CAD/mesh assets under `project/assets/simulation/so101/`, and `project/scripts/tools/run_so101_dataset_sim.sh`. Original `/mnt/sda1/smolvla_rl` assets and every original policy/trainer/processor/evaluator remain unchanged. Existing40k training continues. No hardware/network control, upload or new model training.
- Primary review output `var/sim/so101_rebuild_20261030/final_draft/`:24paired actual Top/Wrist observations from6extra placement episodes (625/685/705/745/805/826),4clear completed-Clean scenes, portable comparison.html, full native scene/config, and4expert replay videos/CSV/JSON. Original865 root retained. A separate555frame/185reviewed-training-episode color-track geometry diagnostic is preserved; poor occlusion/color correspondences and focal-bound solutions were not adopted as measured calibration.
- Cameras/workspace/colors were reconstructed from actual views. SelectedTop is a draft20x10cm target-corner plus training-demo nominal goal/estimated base-pixel fit; not independent camera metrology. Wrist fitted across24views with3fit and3geometry-check episodes, using robot/object/background masks and a fixed CAD grasp prior. Full photometric matching, historical motor zeros, exact initial grasp and contact identification remain unresolved. Candidate silhouette joint offsets were not adopted; active body offsets0.
- Native arm axes use degrees, gripper0..100 has a separate encoder-span/CAD-zero conversion. CAD MJCF joint/site transforms explicitly matched to the preserved URDF;24pose nominal site parity4.16e-13m before physical approximation. Native30Hz control uses20substeps at1/600s, named joints/actuators, free rigid4x4x2cm blocks, natural gravity/contact/release. Visual CAD retained; hand contact uses explicit pad/palm boxes. Elliptic Newton/impratio10/NoSlip3 suppresses soft-contact creep; no weld or repeated block attachment.
- Replay begins at the first5consecutive frames with closed-command<=5 and measured jaw10..30, initializes one in-hand block once, then advances physics only. Task1Red6255.833s/Task2Red7454.033s/Wood8055.400s/Green8264.733s; mean arm trackingRMSE1.627/1.733/1.229/1.382degrees respectively. Red transport/release is plausible; Wood/Green expert placement differs substantially from footage and often misses the existing tower. Therefore the simulator is an executable DRAFT and is NOT accepted for policy ranking or physical efficacy claims. Initial held state does not prove pickup ability.
- Important rejected calibration: pre-opening nominal block-center heights minus expected layer heights yielded a4.6826cm common candidate offset. This does NOT identify table height: release clearance, grasp offset and nominal CAD calibration are confounded. `rebuilt_v5` raised-plane replay worsened collisions/tracking; candidate rejected and zero-plane draft retained. Keep `support_plane_candidate_rejection.json`; do not repeat the provisional inference as a physical-height measurement. `calibrate_scene.py` now explicitly reports a conditional unidentified candidate.
- Decoder isolation: main lerobot environment TorchCodec supports original AV1; flowvla MuJoCo environment has an incompatible TorchCodec binary, and OpenCV AV1 decoding is unsupported. Final expert videos use the installed FFmpeg libdav1d decoder as a separate CPU RGB reference stream (`-vsync0` compatible with localFFmpeg); numeric state/action data stay in parquet. Video reference never enters model observations. Initial failed outputs/logs preserved; final_draft completes. Existing environments were not upgraded or overwritten.
- `rollout.py` adds a bounded native50command/10denoising-step loop with fresh rendered observations every35consumed commands; initial72physics-step/2.4s575smoke makes3predictions with3distinct Top and3distinct Wrist hashes and changing physical state, no GT observation/reset after initialization. This is synchronous integration proof, not historical async latency/weighted-queue reproduction or success-rate evaluation. Selected final-scene smoke and frozen config/scene hashes saved separately.
-9new geometry/units/support/contact/closed-loop tests plus existing mocked runtime tests:19pass with calibration cache redirected to/tmp (first mock test run hit the read-only home cache; no robot connection). Runtime regression checker15PASS/3SKIP/0FAIL;projectAST/JSON/shell andscopedruff/format checked. General setup checker still reports the pre-existing missingactive.env; offline simulator uses explicit configs. Hardware/network/motor tests not performed.


### MuJoCo observe / wrist-zero / RGB audit — 2026-11-02

- User requested inspection against the actual Top/Wrist scene, measured RGB and canonical observe startup. Current config now takes all six values from runtime.json poses.observe (-0.967033/-87.428571/16.659341/95.472527/-7.032967/45), clears initial_held_color, and initializes five free blocks from clean ep0 f0 detections. The original runtime.json, policies, trainers, model weights, source datasets and old frozen final_draft remain untouched. Hardware context snapshot corrected to current jaw45; historical Task1 jaw27 distinguished.
- Found prior default was a post-grasp Red state, not observe. Also found CAD wrist-roll zero inconsistent with the horizontal real jaws and observe wrist target orientation. Simulation-only -90degree mounting-zero prior adopted; other four offsets stay0 and raw motor state/action stay unchanged. Multiple recorded Top/Wrist poses and four observe references reviewed. Absolute zero/sign remain image-derived and camera/kinematic calibration are confounded; do not claim independently measured calibration. Old nominal-URDF coordinate parity does not establish historical physical accuracy, and old offline mm results were NOT recomputed using this visual prior.
- Corrected range handling: CAD offsets apply to joint/actuator bounds as well as qpos. Explicit logical simulation bounds include the original CAD range plus original865 action extrema+0.1degree, preventing existing wrist-flex95degree clipping of the saved95.47degree observe and recorded99.69degree commands. This is a simulation envelope, not measured physical joint stops. New tests check reversible units, bounds, dark navy/rear green detection and real default observe initialization without block attachment. One-second hold max arm drift0.109degree; block4x4x2cm and target20x10cm retained. Mass/friction/motor/contact priors still unidentified.
- Appearance now samples eroded visible block masks, purple arm, target border and tabletop in real RGB. Blue mask widened for dark navy/violet AWB and initial detection includes the rear green above y90. Tunable robot/motor colors and explicit illumination added. Material parameters fitted through actual rendered pixels on clean0/353; clean20/400 reported separately, not policy evaluation. Mean absolute median-channel discrepancy across8surface classes:32.98->4.08 on fitted scenes and37.00->15.54 on check scenes (0..255 RGB). Per-scene residuals preserved; this is not full image/texture/spectral calibration. Top/Wrist exposure/color casts differ. No BGR/RGB swap in render/sample path.
- Camera changes beyond wrist zero NOT adopted: moving-camera fit entered CAD hand and worsened other scenes; fixed-origin orientation/FOV and scalar wrist-zero candidates had mixed per-scene results. Their diagnostics are preserved. Target tilt/scale, spatial illumination, cables/texture, grasp offset and wood/green expert placement remain unresolved; simulator still DRAFT and cannot rank physical policy success.
- New launcher bash project/scripts/tools/open_so101_sim.sh rebuilds a fresh scene from the current explicit config before opening GUI, preventing stale frozen-scene settings. Viewer with --scene alone uses the matching frozen config.json. Old final_draft/videos stay reproducible. Current frozen observe scene and4observe comparisons,24placement comparisons, RGB swatches/full distributions and hold/source hashes are in var/sim/so101_scene_audit_20261102. GUI policy inference is separate.
-22offline/mocked tests pass; scopedruff/format, all project AST/27JSON/22shell syntax pass. Runtime checker15PASS/3SKIP/0FAIL; general setup still fails the pre-existing missingactive.env. No physical motor/camera, network/server or independent sim-to-real validation was performed. No new model training or upload.

- Follow-up expert replay on the corrected scene completed for625/745/805/826 with no GT reset after the single in-hand initialization. Arm tracking RMSE1.629/1.735/1.231/1.385degrees. Task2Red finalXYZ(.29421,-.01898,.00992)m;Wood(.30705,-.01030,.04970)m;Green(.30009,-.01027,.06955)m. Wood/Green now remain on their expected third/fourth layers (5/7cm center height), unlike the previous draft where they fell/missed. Red XY center discrepancy increased vs old draft; endpoint heights alone are not full-task success. Last-frame actual/sim poster and all videos/CSV/JSON retained. This validates a useful simulator correction, not model improvement, pickup ability or independently calibrated dynamics. Re-evaluate before policy comparisons; old zero-offset offline results remain untouched.


### Actual-camera interactive editor — 2026-11-02

- User clarified that actual Top/Wrist angles and field of view must be editable in the app, not just free-view orbit. Added camera_editor.py and viewer controls: T/W select; C toggles camera edit (pauses holding physics), arrows pan/tilt1degree, Q/E roll1degree, +/- FOV1degree, J/L local left/right2mm, U/O local up/down2mm, I/K local forward/back2mm, B restores selected camera startup values, S saves changed cameras. Events are queued from callback and applied under viewer lock to actual model.cam_pos/cam_quat/cam_fovy. Wrist stays attached in gripper-local coordinates. Robot pose/joints are untouched by camera editing.
- S merges only edited camera fields into current active config by default, re-reading latest JSON and retaining its exact backup under the generated scene camera_edit_backups directory. Atomic replacement; --save-config supports a separate target. Top OpenCV rvec/tvec/focal ray/project fields are kept consistent with native camera matrices. Frozen input scene/config remain reproducible. No camera values were automatically changed by implementing this UI.
- Fixed views now preview fresh640x480 model-camera RGB rendered by MuJoCo, letterboxed4:3 inside any window viewport. Free view remains native mouse orbit. HUD shows camera/FOV/edit/save status. Native UI panels initially hidden; Tab toggles them. This fixes display framing changes from arbitrary window aspect without changing camera parameters or image pixels fed to the model.
-4meaningful camera-edit tests plus previous22offline/mocked tests all26pass: actual camera changes without qpos movement, wrist attachment, atomic save/backup/reload plus OpenCV/native projection parity, and4:3 letterboxing. Scopedruff/format and project AST/JSON/shell passed. No physical hardware, external upload, training or model modification. First native-GUI smoke could not access sandboxed X11 display; escalation approval review timed out (not a safety finding). Real offscreen rendering and viewer control/save loop additionally exercised with a mocked GUI handle; native desktop verification remains separate.


### User-measured checker/paper workspace — 2026-11-02 (datum clarification pending)

- User confirmed checkerboard85x85cm under white paper, target INNER20x10cm (corrected initial2x1cm typo), paint2cm, blocks4x4x2cm, and25cm from a board edge to the WHITE target edge. The image-top gray region was clarified as actual floor. New workspace.py renders an85cm full checkerboard with an independent paper layer, non-colliding paint and flat support surrounding an explicit CAD mount contact exemption. All5initial blocks including rear Green now remain supported; old whole-rear support cutoff was too broad. Legacy build branch retained for old frozen recipes. No hardware, data/model/trainer modification.
- Important unresolved datum: initially interpreted lower edge as image-front, yielding front=target-center-x+5cm+25cm. This creates checker pattern where the reference photo shows floor above the paper. Explicit camera/board joint-fit diagnostics show a poor compromise if that edge is enforced. A second interpretation,25cm from ROBOT-SIDE board edge to the far white target edge, gives back=target-center-x-5cm-25cm and matches measured85cm plus the photo's floor boundary closely (target corners mean1.32px, estimated rear boundary3.97px). A self-contained explicit user question is pending; DO NOT silently adopt the robot-side candidate until answered. Current active measured draft retains initial image-front assumption; both candidates/backups/diagram retained for review.
- var/sim/so101_measured_workspace_20261102 contains original config backup, target inner/outer corner fit and raw image corners, checker motif diagnostics, initial front-datum scene, robot-side candidate and refined candidate, actual/sim comparison images, and datum_options.png.25cm always refers to white inner edge; corresponding nearest black outer edge gap23cm. Paper dimensions, board-to-robot registration and checker motif size/phase are image-derived rather than user-measured. Shadow-connected outer contour on clean20 excluded; its clear inner rectangle used. Checker motif approx3.4cm is image-fit only, clipped at measured85cm boundaries.
-31offline/mocked tests including both named datum directions, exact85cm/20x10/2cm geometry and white-vs-paint gap, clipped checker/paper extents and all-block support pass. Project AST/JSON/shell and scopedruff/format checked. Final active datum/camera selection awaits user clarification; no physical policy-ranking or full photometric/dynamics calibration claim.


### Measured workspace datum RESOLVED and applied — 2026-11-02

- User explicitly confirmed25cm is from the ROBOT-SIDE board edge (Top image upper side) to the first WHITE inner target edge. This supersedes the previous pending/image-front interpretation. Active project/config/simulation/so101_dataset_v1.json now uses target_datum_edge=robot_side and target_inner_edge_distance_m=0.25. Wrong image-front provisional config retained only as an audit artifact. Active measurement_source text corrected; candidate/awaiting labels removed from applied camera metadata.
- Applied measured85x85cm board under a separate image-derived paper sheet,20x10cm white inner region,2cm paint (outer24x14cm),4x4x2cm blocks. Checked actual MJCF: robot-side-to-white24.99999999996cm, to-nearest paint outer22.99999999996cm. Frame upper region now shows floor rather than the unintended rear checker strip. Top camera/initial block positions and checker motif fitted against clear original dataset views; no fabricated dynamic observation or GT state injection during physics.
- Final selected frozen scene/config: var/sim/so101_measured_workspace_20261102/final_scene; SELECTED.json and final_validation.json identify it.4paired real/actual-sim Top/Wrist observe figures saved as final_comparison_ep{0,20,353,400}.jpg. Top target-corner means1.443/1.204/1.487/1.933px, image geometry diagnostics only. Paper extent,3.4cm checker motif/phase, nominal robot registration, wrist camera and contact/motor/mass values remain unmeasured/approximate. No physical policy-ranking claim.
-31tests passed AFTER adopting the confirmed robot-side config; scopedruff/format and all project AST/JSON/shell checked. Two-second native hold max arm drift0.109degree; all5free blocks remained supported at centerZ0.00994m. Old scenes/models/datasets/runtime pose preserved; no hardware, model training or upload. Existing launcher opens the updated active config and camera editing/save still available.


### Native-model simulation launcher and measured-scene smoke — 2026-11-02

- User asked how to load a model and test the newly matched scene. Added project/scripts/tools/run_so101_model_sim.sh: default575checkpoint285000, checkpoint-native pre/postprocessor and normalizer, Task2,30simulation-seconds, native50command chunks with synchronous35command refresh. Environment variables SIM_MODEL/SIM_PROCESSOR/SIM_TASK/SIM_SECONDS/SIM_REFRESH/SIM_OUTPUT_DIR select exact inputs. New unique output retains frozen scene/config, inference recipe/launch hashes, video and actual physics command/state/block traces. SIM_PREPARE_ONLY=1 validates paths/stat files and snapshots without loading a model or using GPU. Existing rollout/training/model sources untouched; no hardware/server/learning/upload.
- Important distinction: historical integration smoke used the fixed865comparison processor. New launcher defaults processor to selected checkpoint itself; it does not silently substitute865stats when testing575. Explicit cross-processor override is recorded. Native575saved config mentions camera3 but its saved rename map and actual present inputs are Top/Wrist; native prepare_images handles absent image keys without inventing a third camera.
- Sandbox NVIDIA devices were absent; do not misreport a broken host driver. Read-only GPU check outside sandbox found RTX3090 with23606MiB free. Authorized reversible GPU integration smoke then completed using the actual new measured85x85/robot-side25cm scene: native575Task2,72physics steps2.4s,3calls at0/35/70, all3unique Top and Wrist hashes. Query states independently match trace before-states and all trace transitions are continuous; no GT resets or attachment after initialization.72frame30FPS1280x480 video decoded through final frame. Same active config hash601c1998... and frozen scene hash98c42839...; no changes to checkpoint or processor.
- Artifacts: var/sim/native575_measured_scene_prepare_20261102 (prepare-only) and var/sim/native575_measured_scene_smoke_20261102 (actual GPU result/verification/video/trace). This is connection/physics feedback verification from observe with five free blocks, NOT pickup/stacking efficacy, historical latency/weighted queue parity, or a physical success-rate validation. First next run should inspect30seconds, then verify expert/contact behavior before model ranking. Existing rollout bounds remain0..30s per invocation.
- Launcher shell and embedded Python AST/path/native-processor snapshot checks passed; actual native GPU inference is the substantive execution check. Prior31core simulator/editor/workspace/runtime tests already passed; no core changes in this launcher addition.

### Nearby visible blocks and native575 demo — 2026-11-02

- Applied user-requested easy fixed initial block layout only: X19cm, Y-16/-8/0/8/16cm (Red/Yellow/Wood/Green/Blue), yaw0, five free bodies. Top/Wrist camera matrices, measured workspace, observe and model/processor unchanged. Previous active config and frozen candidate preserved in var/sim/so101_near_blocks_20261102.
- Actual rendered segmentation shows all5blocks visible (1246..1355pixels), projected corners have20px image margin; radius19..24.84cm; edges separated4cm, goal-paint gap2.407cm. Upright gripper endpoint IK within configured simulated joint bounds passed at10/6/1.01cm for each block, and2s support check passed. Endpoint feasibility is not a collision-free trajectory or measured physical reach calibration. Workspace pytest5passed; no new source files/tests required for reversible configuration-only change.
- GPU native575Task2 simulation completed30s/900steps/26calls with no scripted action, reset or block attachment in the loop.900frame video decoded, trace continuity and all query states matched. Video shows approach toward Red followed by a miss/lateral drift; all blocks stayed at initial XY with no lift. This is a failed pickup in this approximate scene, not physical performance evidence. Saved video, trace, frozen recipe/scene, contact sheet and verification under var/sim/native575_near_blocks_20261102. Active config hash2ceb3d53..., scene6bc207b2.... No hardware, training, dataset modification or upload.


### Native865 on the same nearby layout — 2026-11-02

- User authorized testing865 next. Ran original865150k snapshot eb236b515e2cc0e1e8d479d455aa733ec9eaaca9 with its checkpoint-native processors, not822/PCGrad/LoRA or new continuation weights. Same frozen config2ceb3d53... and scene6bc207b2... as prior575, Task2 prompt, observe/free5-block initialization, seed1030 generation noise, native50chunk/35synchronous refresh,30simulation-seconds. No source/config/model edits or physical hardware/training. This compares each checkpoint's native pipeline, not shared-normalizer weight-only ablation.
-900steps and900decoded30FPSframes;26fresh predictions; continuous trace and all query states verified. Video shows approach/contact with Red, rotation/sliding, then empty-hand motion. Red max XY displacement2.224cm; center maxZ1.118cm (only about1.2mm above its resting center), finalXYZ(21.2005,-15.6888,0.99388)cm. No sustained lift or placement; other4blocks unchanged.575had no block XY movement, but this single uncalibrated sim attempt cannot establish physical improvement or Task2 descent-slot-bias performance.
- Artifacts: var/sim/native865_near_blocks_20261102/{launch.json,inference_recipe.json,scene/,rollout/rollout.mp4,rollout/trace.json,rollout/result.json,verification.json,contact_sheet.jpg,last_frame.jpg}. No GT reset or automatic attachment during rollout; mass/contact/camera/motor priors still approximate. No additional tests needed for unchanged source; actual GPU execution/video/trace checks are the verification.


### Native865 pickup failure diagnosis — 2026-11-02

- User asked why HIL-trained865 grasps worse in simulation than on the physical arm. Read-only replay of all saved900commands in the exact frozen scene reproduced all six state components exactly(max error0). Inspected every physics substep, rather than video alone; no config/code/model change or new inference. Evidence under var/sim/native865_near_blocks_20261102/grasp_diagnosis/{report.json,records.json,contacts.json}.
- Red had144robot contact records at5.8767..6.5983seconds, exclusively moving_pad. Fixed_pad never contacted Red and no substep had simultaneous two-pad contact. Jaw commands decreased from approximately30.04 at first contact to8.94 at final contact, then1.43 by7s. Thus this attempt closes while pushing with one finger, not a demonstrated stable two-finger grasp followed by frictional slip. No evidence to attribute it primarily to inadequate friction or missing HIL.
- Approximate configured CAD grasp-center minimum3D distance3.208cm at5.667s (XY1.727cm, centerZ3.697cm vs blockZ0.994cm). This TCP is a prior, not independently calibrated physical metrology; do not present that offset as measured physical error. Joint tracking RMSE first5axes0.406/0.687/0.705/0.391/0.430degrees from previous verification.
- Root cause remains unresolved between synthetic visual observation shift, CAD/encoder/grasp-center correspondence and contact/controller mismatch; current wrist mounting offset is image-derived, jaw conversion/pad boxes/motor dynamics priors remain unmeasured, and historical asynchronous weighted queue/limiter is absent. Real-camera HIL examples do not calibrate a synthetic simulator. Next discriminating check is replay of a known successful real pickup with matching recorded observations/initial block pose, before policy-ranking or retraining; do not count existing post-grasp expert carry replay as pickup validation.


### Shadow casting disabled for current scene — 2026-11-02

- User requested removal of excessive simulated shadows. Added optional lighting.cast_shadows to scene.py overhead light; defaults true when absent to preserve prior recipes. Active so101_dataset_v1.json explicitly false. Ambient/diffuse colors, both cameras, geometry, block placement, model and contact/controller values unchanged. Fresh GUI/model scene builds use this setting; already-open viewers and old frozen videos retain previous scene.
- Backups of config/source and frozen ON/OFF scene pairs in var/sim/so101_no_shadows_20261102. Rendered observe Top and865pre-close Wrist comparisons demonstrate removal of cast shadows (surface face shading remains). Verified actual model.light_castshadow1->0, identical camera/geometry/friction/actuator/joint-limit arrays, and bit-identical qpos/states across210replayed865commands. Full new model inference not performed; image changes can change predicted actions and no grasp improvement claimed. Previous RGB fit predates shadow removal.
-17existing simulator/workspace tests passed; project Python AST and all config JSON/shell syntax passed. No hardware, learning, upload or new source files.


### Live MuJoCo native policy viewer — 2026-11-02

- User requested running models directly in the MuJoCo app instead of watching saved videos. Existing open_so101_sim.sh now supports --model865/575 or an explicit local checkpoint directory, --processor override, --task1/2, --refresh(default35), --seconds(default/max300). Default remains inspection-only without a model. F5loads pinned575285k, F6loads pinned original865150k; Space starts/pauses, R resets,1/2 changes task and resets; T/W/3 switches actual Top/Wrist/free view. Camera edit pauses and invalidates pending predictions. Model loading starts paused; HUD shows model/task/time/load/predict/error status. No MP4 is written or required.
- New live_policy.py shares NativePredictor with saved-video rollout.py: exact native processors, seed1030, FP32weights/BF16compute,50commands, original unnormalizer. PolicyWorker uses one background GPU executor; rendering/observations/physics stay on viewer thread. LiveRollout freezes simulation time while loading/predicting, checks finite50x6 output, preserves pause, restarts RNG on new episode and discards pre-reset/task/camera-change futures. This is synchronous refresh with responsive UI, not historical async latency/weighted-queue emulation. F5/F6 discards the previous episode/model; no automatic block attachment or GT resets in active episode. Fresh shadow-off config and near-block arrangement retained.
- ActualGPU865check:70steps exactly match saved shadow-on runner(max state difference0); pause stops physics, reset toTask1 restarts noise;70steps also ran in current shadow-off scene. No video written; var/sim/live_policy_smoke_20261102/{verification.json,live_frame.jpg,scene/}. Actual desktop GUI launched with --model865 and left paused for user; X11confirmed MuJoCo1280x720 window0x340000f. Optional live_policy.json stores selected model/processor metadata, not video.
-38simulator/editor/workspace/lifecycle/runtime/mocked-hardware tests pass; scopedruff/format, project compilation,27JSON/23shell checks pass. Runtime diagnostic15PASS/3SKIP/0FAIL, hardware/network traces skipped. General setup retains prior missingactive.env failure; explicit local simulator requires no physical profile. No physical robot, training, original model/data modification or upload. Simulator remains an uncalibrated diagnostic environment, not a physical policy ranking.


### Top view horizontal leveling — 2026-11-02

- User noticed a slight tilt in live Top view. Applied minimum orientation rotation0.9748368degrees aligning camera-right with worldY, rather than a roll-only correction that leaves different slopes at different depths. Top position/FOV/focal/principal point kept byte-value identical; wrist, world geometry, robot state, blocks and shadow-off untouched. CameraEditor atomic save retains exact backup and updates OpenCV pose fields consistently. Corrected its tiny XML serialization position/FOV roundoff back to original exact config values before final adoption.
- Projected white target back/front slopes were-0.167/-0.298degrees and paper front-0.497degrees; all now horizontal (projected endpoint height differences<1e-8px). Actual before/after renders reviewed; var/sim/so101_top_level_20261102 contains backups, frozen scenes, comparison.jpg, top_leveled.png and verification.json. This is user-requested visual leveling, not independent real-camera extrinsic calibration.
-9camera/workspace tests passed after change. Prior live865viewer session had already closed; launched fresh --model865 viewer with updated Top, initially paused. No policy inference run, model/source/physics change or physical hardware use for this camera edit.


### Fixed-base rear/paper registration and Top recentering — 2026-11-02

- User clarified the rear end of the fixed robot base must meet the robot-side paper edge, and reported excess right-hand framing after leveling. Previous paper rearX0.00407248m lay2.643719cm ahead of the fixed base_so101_v2 housing rearX-0.02236471m. This is a CAD housing footprint reference (mounting bracket excluded), not measured hardware metrology.
- Applied board/paper registration translationX-2.643719cm, retaining board85x85cm, white target20x10cm,2cm paint, and exactly25cm from robot-side board/paper edge to first WHITE edge. Target centerX now0.27763529m; nominal slot/stack goals and five easy initial block positions translated with the workspace. Robot CAD root, all joint angles/offsets and wrist camera unchanged. Do not compare old scene success or offline nominal FK results as if registration were unchanged.
- Retained leveled orientation/FOV and shadowOFF; Top camera translated with board inX, cameraY and board/paper centerY aligned to goalY-0.00526864m. Rear paper/board edge now projects toX12.6173 and627.3827px (equal side margins), target centerX320px. Base rear and paper edge coincide within1e-10m. Actual original observe frame and before/after simulation reviewed; corrected base front extent also visually closer to real reference. Image/CAD fit remains approximate.
- Artifacts: var/sim/so101_base_paper_alignment_20261102/{config_before.json,before/,candidate_config.json,candidate_v2/,candidate_top.png,candidate_wrist.png,candidate_comparison.jpg,validation.json}. Candidate directory from first build retained; a floating-point boundary difference2e-17m was corrected by deriving paper rear directly from measured_bounds before successful build, no source change. Active JSON replaced atomically only after checking no concurrent edit.
- All5blocks remain fully visible (>1000geom pixels each,20px corner margin), radius16.36..22.88cm, supported after2s. Upright gripper endpoint IK passed at10/6/1.01cm for each, not collision-free trajectory or physical reach proof.21simulator/camera/workspace tests passed. No model inference/training, original model/data/source modifications or physical hardware use.


### Known-success real pickup replay (no policy) — 2026-11-02

- User explicitly authorized replaying successful real pickup commands. Selected original865 dataset Clean Task2 episode353, first Red pickup. OriginalFrames read all1974state/action rows, replay uses first360(12s) from actual recorded frame0. FFmpeg libdav1d decoded actual Top/Wrist frames0/90/110/121/140/160/210/250/315/340; manually verified real grip and airborne transport, not just episode success metadata. Initial real Top matches previous extraction exactly (see report). No GPU policy or new weights used.
- Frozen active base-aligned/shadow-off/leveled config, state0 from recorded data. Five FREE blocks inferred once from real f0Top rectangles using table-plane ray intersections at topZ2cm; centerZ1.01cm, observed yaw. This replaces easy initial row only in a separate diagnostic scene; no attachment/in-hand start, no GT reset during main replay, no policy observations. Initial object3D/camera calibration still not independently measured. Actual action timestamps at30Hz/20substeps; sim before-state compared with recorded observation at SAME frame, avoiding after-state/off-by-one conflation.
- Real Red is grasped/lifted; simulation has0Red-robot contact records over7200physics substeps,0two-pad frames, no XY movement and maxcenterZ1.01cm(initial height only). During125..160, real gripper feedback median21.510(normalized0..100) while sim0.0313 under near-zero closing commands: simulator closes empty. Five-axis state RMSE1.831/2.388/2.423/1.339/1.126degrees. This exposes simulator/command-state/object alignment failure with NO learned policy in loop, so it cannot support claims865/HIL lost real-world ability.
- Additional SEPARATE static check sets exact recorded joint states90..121, removing motor tracking error: fixed-pad surface gap from image-inferred Red >=2.924cm; at121 fixedgap3.029cm while moving-pad overlaps0.238cm. Not all fingers are separated in this static check. This narrows mismatch to combined scene/kinematic/jaw/contact correspondence beyond controller lag alone; it does not uniquely identify wrist-zero versus camera/object/table registration. No correction automatically fitted/adopted from this single case.
- Artifacts: var/sim/expert_pickup_replay_20261102/{active_config_snapshot.json,recorded_commands_states.npz,source.json,scene/,report.json,replay_trace.json,contacts.json,real_pickup_contact_sheet.jpg,replay_contact_sheet.jpg,comparison_f121.jpg,exact_recorded_state_check.json,exact_state_comparison_f121.jpg}. Individual selected real/sim Top/Wrist PNGs retained. No MP4 required or written. Source state/actions re-read and exactly matched; active config byte-identical after diagnosis. No runtime/source/model/data modification, training/upload or physical robot use.


- Follow-up pickup diagnosis: static f110/121 wrist-zero sensitivity at-90/0/+90degrees with all other parameters fixed. Atf121 fixed/moving-pad gaps respectively3.029/-0.238cm,1.560/3.429cm,0.311/5.385cm. Removing or reversing the visual wrist correction alone does not align both simulated pads with the image-inferred block. Negative gap denotes overlap only, not successful contact dynamics. No candidate adopted; active config byte-identical. Hypotheses JSON/Top comparison in expert_pickup_replay_20261102/wrist_zero_hypotheses.*. This does not uniquely resolve joint-zero versus jaw/contact shape versus object/camera/table registration.


### Multi-pickup calibration with separate episode checks — 2026-11-02

- User authorized verifying joint/camera/scene correspondence across successful real pickups. Frozen split BEFORE fitting: calibration Clean episodes0/20/353 (15grasps), separate check48/372/400 (15grasps), all5colors. Data from pinned original865 root; first5command gripper>5to<=5 crossings,close-2 measured states for geometric fitting. Selected actual Top/Wrist closure and+35frames manually reviewed for pickup. No policy forecasts, learning, remote upload or physical robot. Original active config preserved byte-for-byte.
- Source-image annotation audit caught3bad initial detections: ep48Wood (background instead of real block), ep48Blue andep400Blue (background). Corrected by visually localizing actual blocks and extracting contours in source-image crops; raw detections and uncorrected diagnostic report retained. A trial ROI65 correction was rejected because truncating the arm made its base win the Blue contour; restored all original valid detections. This is diagnostic input quality correction, NOT model vision failure or changing labels to improve policy results. Existing real first images match prior extraction exactly (verification.json). Object3Dposes remain inferred from a nominal2cm top-face plane, not independently measured.
- Fit camera from measured20x10inner/24x14outer target corners on calibration0/353 only, focal fixed574.905px, mean corner discrepancy1.164px; held-out400corners not used. Bounded robust multistart FK fit uses15calibration points with CAD grasp-center prior(0.012,0.0005,-0.087)m. Offset-only candidate degrees[1.212788,9.096430,-2.239136,0.752329,-86.028875] vs active[0,0,0,0,-90]. Separate-episode nominal grasp-point discrepancy mean42.877->15.656mm; proxy metric only. Additional offsets+free-point candidate (wrist held fixed to avoid exact rotation/local-point gauge) has lower fit error but poorer physical pickup, and is NOT adopted. Physical joint zeros are not uniquely identified by these image-derived constraints.
-120local open-loop pickup probes=4cases×30grasps, each initialized once atclose-45 and replayed throughclose+60; all5free image-inferred initial blocks, no target attachment/GT reset/weld during a probe. Stable pickup criterion:10consecutive frames centerZ>4cm with>=8pad-touch frames and block center drift<2cm in gripper-local coordinates; counted stable lifts also have two-pad contacts. Active baseline calibration/check3/15,2/15; camera-only3/15,2/15; offsets-only14/15,11/15; offsets+point5/15,3/15. No non-target robot contacts in these local probes. Do not equate these counts with full-task completion or learned-model improvement.
- Follow-up UNINTERRUPTED replay from real frame0: complete held-out48(45.1s),372(66.8s),400(68.7s), with no intermediate object/state resets or attachments. Pickup-stage counts baseline1/5+1/5+0/5=2/15; offset-only4/5+4/5+3/5=11/15. Residual misses:48Wood,372Blue,400Red/Yellow. Previously failed353Red also replays from frame0 to6.07s with pickup, reaching centerZ8.969cm and59two-pad frames vs baseline no contact. No claim that final placement/stacking is correct or stable.
- Artifacts: var/sim/multi_pickup_calibration_20261102/{plan.json,observations.json,reviewed_initial_positions.jpg,fit_review.jpg,check_review.jpg,kinematic_fit.json,pickup_probes.json,full_replays.json,full_check_results.csv,summary.json,verification.json,comparison.jpg}; exact full traces in compressedNPZ; source arrays, original RGB snapshots and frozen4candidate scene/configs retained. offsets_only/config.json is an OFFLINE CALIBRATION CANDIDATE; current user GUI/default JSON NOT changed. No new repository source or test code; verification re-read all full traces/actions, recomputed counts, checked finite states/no constraints and identical jaw/contact/motor/table parameters across cases. Wrist camera/jaw/contact dynamics still approximate;4/15check pickups remain unreproduced, so do not rank physical policies yet.


### Continued simulator calibration and native865 checks — 2026-11-02

- User authorized continuing adjustment/testing. Artifacts: var/sim/pickup_refinement_20261102/{summary.json,verification.json,model_before_after.jpg}. No new source/script files, policy training, physical robot use, remote writes, model/source-data changes or default JSON overwrite. The original active config remains SHA2566c6f32b9c529da6b6eccc830fec27fd65069e838ba5bd328b522d529de455f8b.
- Metadata correction: the original root is named865_original_task2_data_20261017 but contains MIXED tasks. Episodes0/20/30/48 areTask1;353/372/380/400/415Task2. Prior pickup counts across these sets must not be described as allTask2. Calibration0/20/353 includes15grasps of both tasks.
- Seven scalar motor recipes tested on15fit-only local pickups:80/4=14,40/4=15,80/8=14,80/12=13,80/20=13,120/8=12,40/8=14(kp/kv). Kp40/Kv4 slows jaw response and reduces some recorded-state error, but full previous checks remain11/15 and fresh checks13/15, equal80/4; failures change. Retain80/4 rather than claim motor correction is generally better. Full continuous calibration replay40/4 gets15/15 pickups; placement remains imperfect.
- NEW3episode checks30(Task1),380/415(Task2): frozen existing offsets/gains before image extraction. All initial centers visually reviewed; ep415Blue proposal wrongly selected clothing and was replaced by visible top-face corner annotation before simulation. Original source pixels/saved arrays retained; all15real pickups reviewed atclose+35. Full frame0 continuous action replays baseline1+1+2=4/15; original joint-only calibration5+3+5=13/15;Kp40also13/15. Combining previous check48/372/400 yields baseline6/30 versus calibrated24/30, Task1 2/10->9/10,Task2 4/20->15/20. Pickup criterion unchanged(10frames above4cm,8pad-touch,local drift<2cm); does NOT establish correct slots or stack completion. Initial3Dblockposes remain image-inferred, not measured.
- Native865(original150k) compared with its own processors, seed1030, same5near-block scene, Task2, synchronous35/50refresh for30s: active-old mapping no lift, calibrated joint-only redlift reaching10.5cm;Kp40redlift10.1cm. No GT observations/resets/attachments in policy loop. Longer90sTask1/2 tested80/4and40/4; incomplete task progression. Matched90sTask2noise seeds1030/1031/1032: original joint-only lifts/releases1/1,1/1,0/0. Replay seed1030exactly matches earlier90s test(max array difference0). Video not required/saved; selected Top+Wrist JPGs and full finite NPZ traces kept.
- Wrist-only camera fits to manually visible measured target corners0/353(check20/400) improve border pixels but worsen hand silhouette, rejected. Unbounded planar fit degenerates toward camera19cm above wrist/focal1100; bounded mount fit still worsens silhouette. A wrist-roll scalar diagnostic initially gave falsezero because Float32 pose copies swallowed numerical finite differences; explicitly superseded by Float64 fit(+8.95deg), not adopted. No source/model precision change.
- Additional joint+wrist geometric fit:15fit-only grasp-center3Dpoints +13visible observe-wrist target corners, cameras/physics fixed. Three residual scales10/20/40px; fit-only pickup10/14/14of15. Select20onfit-only tie and smaller calibration corner error(92.4->41.8px); candidate offsets[-.847164,8.248310,-.188289,-1.560760,-73.813239]deg. Uninterrupted checks decrease to10/15old+12/15new=22/30, so not recommended as best physical registration. Native865same3Task2seeds improves pickup/release proxies1/1,2/2,1/1; second block is separately placed, NOT a verified stack, and no5block task completed. Retain as exploratory candidate; these few repeats do not establish model efficacy or correct real twin geometry.
- Recommended inspectable config: var/sim/pickup_refinement_20261102/recommended/config.json. Same physical mapping as prior offsets-only candidate[1.212788,9.096430,-2.239136,.752329,-86.028875],Kp80/Kv4 and original wrist camera; corrected metadata only. Alternate joint+wrist config in joint_wrist_fit/pixelscale20/config.json. Original user leveled Top/default config preserved.18new replay traces re-read, success counts independently recomputed, source commands matched exactly, all arrays finite;6paired model traces2700steps/78calls verified. Still use simulator for calibration diagnostics, not physical policy ranking or inference about HIL/interference efficacy.


### Board-size correction to80x80cm — 2026-11-02

2026-11-03 user explicitly approved current Top and requested named separate preservation. Saved full recipe project/config/simulation/so101_top_camera_locked_20261103.json and Top-only .camera.json from target_toward_robot8mm_20261103_005035 (no subsequent shift-view saves). Preserved actual Top numeric pose/FOV exactly; marked lock metadata/documentation requiring explicit user instruction for changes. Active simulation JSON promoted to same approved scene including corrected target24.2cm datum; prior active bytes backed up in var/sim/so101_top_camera_locked_20261103_backups/. Frozen XML generated in matching var/sim directory. Other historical candidates preserved; no GUI/hardware action. Workspace test now checks configured datum rather than obsolete hardcoded25cm; separate datum fixture retains25cm coverage.

Interactive alignment overlay follow-up: added0..100percent actual-frame opacity slider(default30percent), clickable top-right OVERLAY toggle plus existing O key, matching bottom crop blend and saved overlay.png/display metadata. Pure blend endpoint/30percent tests pass4alignment tests; headless save smoke generated real/sim overlay; desktop GUI not launched. No camera/geometry changes.

2026-11-03: Added align_top_camera.py for user visual adjustment of forward/height/pitch against actual frame,50percent overlay and isotropic2x bottom-checker crop. Optional snap-to-known exposed checker grid intersections creates real-pixel/XYZ pairs for joint3parameter robust fit, supplementing saved target corners. Fixed FOV/geometry, no robot action; original/frozen configs preserved. Saved candidate includes exact config/XML/annotations/diagnostics/clean render. Synthetic3parameter recovery/exposed-grid/crop-scale tests and existing corner tests passed7total; headless real rendering/save smoke under var/sim/top_alignment_smoke_20261103/. Desktop interaction not launched/tested by agent.

Latest user width correction81->80.5cm: cell0.805/24.2m, white width79.5cm/depth14cells, depth of checker remains80cm. Retained rear first-cell35percent by adjusting X motif origin, scaled lateral motif origin about board center to retain phase. Active/recommended plus separate latest-manual-camera candidate rebuilt with backups in checker805mm_<timestamp>. Targets and each recipe's cameras/joints retained. Compiled all three scenes and checked width/cell count/paper depth/first-cell ratio.

Added --evaluate-only to fit_top_corners: frozen current camera projection vs real-frame clicks, skipped landmarks allowed, no optimization/config mutation/candidate scene. Outputs signed XY and Euclidean pixel errors with overlay and evaluated-config snapshot. Synthetic3-4-5pixel error test verifies no refit/mutation; exercised CLI headlessly using prior user annotations against latest manual candidate. GUI remains user-operated.

Top-corner user-run diagnosis: top_corner_fit_01 clicks corresponded to BLACK outer target corners but default fitting interpreted WHITE inner20x10cm. This caused paper rear check errors~108px. Added explicit --target-edge inner/outer and remapping for reused points, plus warning for check error>20px. Refit same clicks as outer24x14cm to top_corner_fit_01_outer; target errors0.52..1.22px, paper rear checks17.02/10.69px. Original/user scene and active camera retained. Rendered real_sim.png/Top preview offline; MuJoCo/OpenCV projection parity<4e-10px. Remaining paper alignment/pose and scene appearance discrepancies are not resolved by this correction. Three synthetic fitter tests pass; no desktop GUI launched.

Added fit_top_corners.py for user-operated real-frame landmark picking and fixed-FOV Top extrinsic fitting. Paper/WHITE inner target corners derive from current geometry. Default target fitting because clean353frame0 lacks visible paper outer corners; optional paper fitting; remaining points are checks. Custom/reused points JSON supported. Outputs candidate config/XML, original clicks and before/after pixel residual overlay/report; never overwrites input config. Synthetic pose recovery and independent-check perturbation/degeneracy tests added. No GUI or actual real-frame camera fit executed by agent.

White-paper follow-up: user supplied79.5cm width and14checker-cell depth. Active/recommended paper bounds now use width0.795m and depth14*(0.81/24.2)=0.468595041322m; retained rear/base registration and lateral centering. Fresh scenes and backups under var/sim/paper_795mm_14cells_<timestamp>/. No camera/joint/target changes or GUI launch; compiled both models and checked rendered-geometry dimensions.

Latest checker comparison supersedes3.2cm hypothesis: user supplied24.2cells across assumed81cm width. Applied square_m=0.81/24.2 and width_m=0.81/board_half_y_m=0.405 to active and recommended configs. Depth remains80cm; paper bounds, motif origin/phase, targets, cameras and joint parameters retained. Backups/fresh XML under var/sim/checker_81cm_24p2_20261102_223421/. Compiled both models and verified80cm depth/81cm width/24.2cell ratio. No GUI or model run.

Follow-up checker-cell comparison: user requested scaling the former3.4cm motif by80/85. Active project JSON and workspace_80cm recommended recipe now use0.032m cells; origin/phase, camera/joint parameters and physical board/target dimensions remain unchanged. This is an unmeasured proportional hypothesis for dataset-frame visual comparison. Before-config backups and fresh default/recommended XML scenes are retained under var/sim/checker_32mm_<timestamp>/. No GUI or policy inference launched.

User corrected85x85cm to80x80cm. Active simulation JSON updated atomically, old bytes retained in var/sim/workspace_80cm_20261102/active_before_80cm.json. Preserve robot-side rearX=-.0223647122m, goal center/25cm-to-white datum,20x10cm inner+2cm paint,4x4x2cm blocks, cameras, native initial state and each recipe's joint conversion. Board front retracts5cm and both lateral edges2.5cm; update redundant half-extents/center. Prior paper side extents were inferred from board, now clipped within80cm; paper size itself still not independently measured. Old frozen85cm simulation/model results retained and NOT relabeled as80cm results. New calibrated inspectable recipe: var/sim/workspace_80cm_20261102/recommended/config.json; default project JSON also uses80cm but preserves its own prior motor/camera choices. GUI launched originally with --task2;1/2 changes task+resets, so no claim about unknown prior keypresses.21workspace/simulation/camera tests pass with existing dimensional expectations updated to80cm. Actual new calibrated scene geometry checked80cm extents,25cm white-edge and5freeblocks supported after2s; Top screenshot in same root. JSON parsing/project compilation/shell syntax and scoped whitespace checks passed. No model training or physical robot use.


### Native865 release-stage diagnosis on80cm scene — 2026-11-02

User observed grasp without proper placement. Read-only diagnosis; no simulator/policy source or physics changes. Original GUI process/window was no longer present when checked, and GUI saves no per-step trace, so reproduce frozen80cm startup config instead of claiming exact user episode telemetry. Original865150k/native processors,Task2,seed1030,synchronous35refresh,180sim seconds. Artifacts var/sim/release_diagnosis_80cm_20261102/{summary.json,trace.json,expert353_trace.json,release_comparison.jpg,matched_visual_probe/}.

- Model lifts red at~6.1s, descends but alternates close/open and revisits red; ground contact by~22.1s, red3.83cm from stack center at30s and11.36cm at90s, other4blocks never move through180s. Open commands>35track with mean absolute error0.149in native jaw0..100units: no general failure to physically open the simulated hinge. Contact/penetration approximation remains imperfect.
- Control: actual successful Task2ep353 first420commands replay fromframe0 in same80cm physics normally places/releases red. Atf315command36.74/sim34.09;f335command47.63/sim47.69; block supported near target, clear of pads. No forced attachment/GT resets. Thus grasp calibration was not a validation of native closed-loop placement, and broad goal-area release proxies from earlier trials are not correct stacking.
- Fixed-state RGB-source ablation: ep353frames269/295/315/335, exact same recorded joint state/task,3reset matched flow noise seeds,2x2real/synthetic Top/Wrist=48forwardpasses. Real frames decoded viaAV1FFmpeg at episode-local timestamps. Synthetic blocks from unmodified teacher-action replay, exact recorded arm state for static rendering only; do not call this a real closed-loop evaluation or independently measured object pose. At opening-transitionf315, first15predicted jaw command mean acrossseeds: realboth45.80,simboth28.75,realTop+simWrist34.69,simTop+realWrist43.26. Pre-openinghoverf269allconditions~21; lateralready-openf335all~47. These controls support a visual/pose mismatch affecting release-transition commands, especially wrist input, rather than a uniform normalization/motor failure. Single sourceepisode/fourstates cannot isolate camera versus lighting/material/object-pose or establish universal cause.
-180s trace and48chunks finite; native processor/checkpoint fixed; config hash unchanged. User-facing result should distinguish physical release ability, model command timing, and synthesized perception. Next focus: wrist/object/goal image correspondence across hover/contact/opening, preserving pickup registration; no arbitrary release FSM or model retraining justified by this diagnostic alone.


### Wrist-release calibration trial and grip-retention counterexample — 2026-11-02

User authorized adjusting/testing after the real/synthetic release-image discrepancy. Artifacts var/sim/wrist_release_fit_20261102/{summary.json,verification.json,opening_comparison.jpg,geometry_fit.json,color_fit.json,closed_loop/,transport_control/}. All work through terminal inline Python; no new source files, policy/environment source edits, training, physical robot or active/default config changes. Original80cm recommended config exact hash matches previous release diagnosis; active JSON remains1100f14660585cf0ef38072e63d5eeb1f76d92628338c33e1959b5b597de2619.

-20static pose pairs: fit0/20/353,check372/415; first red opening>35afterclose+20 and frame offsets-45/-20/0/+20. Native state exactly recorded for static rendering, free object poses from uninterrupted teacher-command replay; real AV1 decoded with FFmpeg. No policy input/reward used in image fit. Original wrist/Top/native mappings/physics frozen as baseline.
- Bounded wrist camera7parameter fit to red+hand masks(12fit views),891objective evaluations: fit score1.383->1.094,check1.552->1.632(worse). Delta local position[8.185,12.815,.936]mm, local rotation[-.0948,.0711,.1600]rad,FOV41.406deg. Global wrist-only RGB3x3+bias fit to semantic class medians reduces fit RGB RMSE34.18->13.27/255 andcheck31.58->13.13/255. Neither image correction materially restores opening: source353f315native meanfirst15 gripper actualimages45.67,baseline28.70,color28.79,geometry29.49,both29.30(two matched noise seeds). Source415f307actual50.74 vsbaseline28.71/newgeometry28.57.200matched static forward outputs retained/finite; no closed-loop claim for these. No color-response source feature installed because benefit not demonstrated.
- Native865150k/native processors,Task2,seed1030/1031/1032,180s,35/50synchronous refresh: baseline1030reused exact previous run, additional2baseline+3newgeometry runs(5x5400finite steps) all show one unique red pickup/goal-release proxy and maximum color contact stack length1. No progression to a verified2block stack or5block completion. New geometry/color not promoted to user defaults.
- Critically, check372static render lacks red because baseline replay already DROPPED it, not merely camera mismatch. Real first-red carry target changes0->~21.37aroundframe210 while measured real jaw remains~21-23, but simulated held jaw was~16, then opens past contact and loses red at~7s, long before intended openingframe343. Actual red remains gripped in source images. This is a grasp/contact/native-mapping/registration inconsistency that invalidates treating all static checks as pure camera calibration. Fit-only8contact-response cases(Kp40/80 x impratio10/100 x noslip3/10) improve some red image correspondence(.392->.463best) but no independent/full-policy confirmation, not adopted. Five jaw-zero deltas±.10rad have only small fit-image gains, not adopted.
- DIAGNOSTIC COUNTERFACTUAL ONLY on372: replay all original first5joint commands and original physics, hold gripper command0duringcarry(close+20toopening343) in comparison arm. Original atframe230red(0.0195,-.3282,.00994)m already on ground; counterfactual red(.1529,-.2958,.0946)m carried. At intended opening343counterfactual reaches(.2821,.0085,.0167), finally(.2773,.0085,.00994)m supported near target. No attachments or intermediate state reset; first5commands verified exact. This modified-command trial localizes premature simulated release and is explicitly NOT native policy success, a deployable release rule or evidence the real865policy fails.
- Next justified calibration target: reproduce actual block pose/two-pad contact/blocked native gripper feedback throughout recorded transport, including partial-opening carry commands, then validate original unmodified release. Camera/color tuning alone did not fix the requested behavior. Do not claim a unique physical calibration cause from the available image-inferred geometry.


### Unmodified grasp/transport/release calibration checks — 2026-11-02

User confirmed board rear and paper rear coincide; existing registration retained. Artifacts under var/sim/grasp_contact_fit_20261102/ preserve all frozen candidates, exact source actions/states, geometry, corner annotations, metrics and comparison plot. Tested80cm scene differs from the newer81cm/paper appearance edits; current user config files were not overwritten. No new repository source/test files or model training.

- CAD distal support hulls(497fixed/544moving vertices; support deficit<0.25mm) avoid the original whole-L convex gap bridge. Four fixed/moving hull combinations retain original masses/inertias/commands/cameras, but provide no consistent first-red replay improvement across0/353/372. Not adopted; hull geometry is in generated XML, not reproducible by the unchanged pad-box-only scene builder.
- Direct visible4cm-square corner fit removes the assumed nominal TCP correspondence. Five native joint-zero parameters fitted with fixed wrist/top cameras and approx5-10px manual corners, hidden vertices excluded and square symmetry minimized. Offsets[-.662986,7.226003,-6.422912,4.100879,-74.763401]deg reduce coordinate pixel RMS83.091->48.244px, yet first-red checks20/380/415degrade3/3->1/3. Reject: uncertain camera/world geometry cannot be treated as measured motor zeros.
- Seven jaw-zero shifts[-.15,-.10,-.05,0,.05,.10,.15]rad, unchanged encoder span,21fit replays. -.15rad increases first-red preopening retention2/3->3/3 and372final target-center distance41.34->0.58cm, but empty pads overlap9.70mm; CAD distal hull check independently overlaps9.44mm. Reject rather than claim improvement from impossible finger closure.
- Two span hypotheses1.8/1.454235rad preserve empty-close geometry.1.8rad fit retains3/3red versus2/3baseline but mean native gripper feedback RMSE8.88->9.55(worse). Eight full frame0-to-end replays compare baseline/1.8on fit372 and checks20/380/415. Checks13/15stable lifts both, preopening contact+height9/15baseline vs8/15candidate.372red improves;380red final placement and415green worsen. No consistent transport/placement validation, not adopted. Preopening probe is exactlysourceopening-45frames(1.5s), pad contact andcenterZ>3cm; does not prove retention until opening. Pickup definition10framesZ>4cm,>=8padframes,local drift<2cm; not successful placement/stacking.
-80static hand-only renders show left-ROI IoU identical for span/zero changes. Anatomical correction: LEFT finger is FIXED in this CAD wrist view, RIGHT moves and is clipped/occluded in many actual images. Earlier informal left-moving assumption superseded; this mask has no jaw-calibration information.
- Verification reloaded59finite NPZs and checked all59source-action prefixes against original data, source states for8full runs, independently recomputed full metrics and checked0equality constraints in6main models. No GT resets/attachments/forced opening or closing. No new native865rollout because no candidate passed physical replay checks. Existing user/default configuration retained; simulator grasp, carry and release equivalence remains unresolved, so no real policy/HIL ranking claim.


### Default-viewer joint-calibration mismatch — 2026-11-03

User reported grasp degraded again. Recent GUI snapshots viewer_20261103_121122_2121049 and viewer_20261103_121142_2121157 have identical config/XML/policy metadata and match active default: original pinned865150k with its own processors, refresh35,seed1030, but joint offsets[0,0,0,0,-90]. Previously improved pickup recipe remains separate with[1.212788,9.096430,-2.239136,.752329,-86.028875]. No evidence that weights changed or that old calibration was deleted; default launcher selects the uncorrected project JSON. This first5joint correction is distinct from the rejected jaw-zero/span candidates.

Controlled diagnostics under var/sim/grasp_config_regression_20261103_174738/: preserve current USER-LOCKED Top, wrist,80.5cmboard/paper/target registration, all motors/contact/jaw values and identical source-derived initial block poses. Only joint offsets differ. Original full command replay20/380/415(15grasps): current1+1+1=3/15 stable lifts, restored5+3+5=13/15. Same native preclose pose moves CAD gripperframe reference1.60-5.17cm(median3.49cm), not measured real position error. Native865Task2 synchronous35/50,60s,matchednoise1030/1031: current redlift0/1 versusrestored1/1;52queries/run,1800finite steps/run, no other color lifts. No claim of completed placement/stacking or statistical success rate. No physical robot, source edits, default overwrite or GUI restart. Restored-offset inspection config retains latest locked view at var/sim/grasp_config_regression_20261103_174738/restored_offsets/config.json; prior recommended config has an olderTop and should not be substituted wholesale. Confirmed setting mismatch materially explains regression; remaining camera/contact uncertainty persists.


### Active joint-offset restoration and placement follow-up — 2026-11-03

User requested restoration. Canonical project/config/simulation/so101_dataset_v1.json now uses[1.2127882262,9.0964303012,-2.2391357370,.7523288279,-86.0288747818]degrees. Only joint_offsets_deg and joint_offset_status changed; current locked Top/Wrist,80.5cmboard/paper/target, lighting, jaw conversion, contact and initial blocks retained exactly. Atomic JSON replacement after successful fresh MuJoCo compile/native-state check; backup var/sim/grasp_restore_20261103_182625/active_before.json. Active SHA25688bf31097d3c7180b3b17d4cfc07ddb3bf435ce77b497b1472dff4b4042e5132. Older frozen camera-only full config and prior recommended views remain historical, not active launch defaults.

Native original865Task2,ownprocessors,synchronous35/50refresh,noise1030/1031,180s each: both pick red at6.50/6.73s and enter goal XY while held above4cm at8.70/8.97s. Red first reaches ground at26.83/33.80s; the latter has a geometric in-goal release proxy but subsequently red is handled again. No yellow/wood/green/blue pickup in either180s run. Firstrun red shifts nearfront border(final target-center offset5.42cm); secondfinaloffset4.25cm with renewed contact. This is not stable stacking or completed placement. Open-command tracking(poststep command>35) RMSE.226/.480 native0-100units supports functioning simulated opening; partial jaw opening~29-31already releases at27/34s, so>35threshold must not be described as first actual release. Do not replace native behavior with forced release timing.

Artifacts: release_check/summary.json,release_stages.json,seed*.npz,calls and selected Top/Wrist JPGs under same root.10800finite steps/310modelcalls; first60scommands exactly reproduce preceding short comparisons(maxdiff0). No physical robot, model retraining, source edits, attachments or GT observations. Placement remains unresolved. Fresh default launcher now includes effective joint offsets; old open viewer requires restart to load config, Ronlyresets its loaded scene.


### Placement failure isolation after restored pickup offsets — 2026-11-03

User requested fixing continued release/regrasp behavior. Current default SHA256 remains88bf31097d3c7180b3b17d4cfc07ddb3bf435ce77b497b1472dff4b4042e5132: restored pickup offsets and user-locked Top retained. All new work uses generated candidates/terminal inline Python, no source changes/training/hardware/remote writes or GUI restart.

- `var/sim/release_control_audit_20261103/`: native865 ownprocessors,Task2,180s,35/50 synchronous refresh; matched seeds1030/1031/1032, no cap versus current robot-script synchronized1.75native-unit step cap(using actual `ensure_synchronized_goal_position`,previous-command reference). Six runs all lift only red; no yellow pickup. Cap modifies18.6–24.9percent of commands and removes large jumps, but does not solve progression. This tests a current-script control difference, not full historical asynchronous timing/mixing parity; do not conclude all controller effects excluded. No-cap1030/1031 reproduce prior placement traces.
- `var/sim/fixed_finger_camera_20261103/`: wrist6DOF fit solely to fixed-finger silhouette, Task2episodes353/372;415separate geometric check; FOV fixed40.1387deg, no object-pose fitting. Rigid delta translation[-1.098,3.349,-.660]mm, local rot[.0271,-.0166,.1679]rad. Crop silhouette IoU improves .794->.867(353),.774->.899(372),.762->.816(415). Candidate only changes wristcamera; Top/physics/native offsets unchanged. Native865180s x3matched seeds still only red pickups, despite all three having an in-goal release proxy at some time; no next-color progress. Candidate NOT adopted. Matched static probe54calls shows opening-transition meanfirst15jaw: ep353f315real45.67,baseline28.70,candidate25.48; ep415f307real50.74,baseline28.71,candidate23.44. Improving rigid finger image alignment did not restore opening behavior. Static images use earlier frozen Top/object replay;ep372object replay has known premature drop, so cannot isolate pure camera causes. Real/synthetic visual discrepancy remains established; specific geometry/contact/appearance cause remains unresolved.
- `var/sim/recorded_layout_native_20261103/`: current baseline camera/physics with original865Task2episode353/415initial native arm states and five blockposes inferred from initial image annotations using frozen original Top ray-plane calibration; these are estimates, not measured physical coordinates. Each layout x2seeds,180s; all lift red, no other color. Even endpoint red-center offsets1.17cm(ep353seed1031) and.42cm(ep415seed1031) do not produce yellow pickup. Not claimed to be good placements because ongoing contact/regrasp may persist. Initial-layout trials change initial arm state as well, no single-variable layout attribution. No subsequent GT resets, model action overrides, grasp attachments or forced release.
- Verification reloads13NPZs:70200finite simulation steps,2015native calls; independently recomputed all color pickup proxies match summaries. All13red lifts,zero other-color lifts. Every run is a diagnostic fixed setting, not13independent real success-rate trials. Source evidence and verification.json retained. Requested placement fix remains unachieved; do not silently promote unsuccessful candidates or blame real865/HIL ability. Default viewer remains on restored pickup configuration.


### Async latest_only50 / remaining0.8 / assumed120ms — 2026-11-03

User requested testing the real asynchronous style, recalling threshold0.8 and120ms; user clarified the120ms definition was not remembered. Implemented `simulation/async_policy.py` and viewer `--control async`. Launcher `open_so101_sim.sh` now defaults to async,50chunk,latest_only,remaining-threshold0.8,latency120; `--control sync --refresh 35` restores the old mode. Top/wrist/physics/joint offsets and canonical scene JSON unchanged. Old assistant-launched viewer was stopped; new paused865Task2viewer is `var/sim/viewer_20261103_190314_2171891`, explicit async metadata, desktop window verified. Space runs/pauses.

- Semantics follow current RobotClient/PolicyServer source: request threshold is remaining/50<=0.8(first request at40remaining after10consumed, not after40); observations timestamp max(last executed action,0); incoming actions <=last executed are dropped; latest_only replaces future actions. One-slot latest observation mailbox; duplicate predicted timestamps and native-state L2<1 filtered unless forced by empty queue. Physics continues during inference, including holding last target on empty queue. The real GPU worker runs in a background thread in the GUI. OfflinePolicyWorker computes immediately in wall time but the same controller withholds delivery in virtual time for controlled repeatability. No real sockets/network, no exact historical latency reconstruction.
- Nominal120ms is assumed lumped processing/transport from server start, quantized to4control ticks=133.33ms at30Hz. Mailbox waiting adds observation age; real GUI compute slower than this can further delay delivery without freezing physics. Server/network stages and jitter are not separately modeled. Related21tests pass, including direct equality against RobotClient._aggregate_action_queues for latest_only and a deliberately unfinished future while old commands continue. Shell syntax/compile/scoped whitespace checks pass. Ruff unavailable in installed runtime; no package installation attempted.
- Native865150k/ownprocessors/Task2/current fixed easy row/seeds1030,1031,1032,180s each. Artifacts `var/sim/async_latest50_threshold08_delay120_20261103/` plan/summary/verification, actions+fullqpos, requests/events/control ticks, actual rendered Top/Wrist samples. Three runs16200finite steps,2384predictions,2382receivedchunks, only4initial hold frames/run; no later queue starvation. Physics advanced on queued actions during pending predictions3161/3160/3196frames. All delivery delays4ticks; discarded executed-prefix actions3951/3956/3998. Observation age mean133.38/133.59/133.46ms. Timestamp monotonicity, threshold<=40, stale-prefix count, original scene hash, and independently recomputed per-color lift criteria verified.
- Red lifted3/3 at7.73/7.43/6.70s. Yellow lifted2/3 at152.23s(seed1030) and178.20s(seed1032); prior synchronous35baseline has yellow0/3. Seed1030finalimage confirms yellow physically held; red stands on its narrow edge, its4x4face normal is90deg from vertical. No stable in-goal release proxy for any color in the new runs, no verified2block stack or task completion. Seed1031red ends19.17cm fromgoal. Thus this setting changes progression and can reach yellow, but placement is NOT fixed and this is NOT consistent task success.
- Refresh frequency also changed: new792/792/800calls vs155per old35-step run. Do not attribute any progression difference solely to concurrency/latency; this compares the requested complete execution settings. The three trials are matched noise seeds in one fixed simulation, not3independent physical task trials. No model training, forced opening/attachment, GT observations/resets, camera correction or hardware motion.


### Correction: slow yellow transition follows red slipping, not normal placement — 2026-11-03

User noted152/178s to yellow is far slower than real865rollout. Re-examined saved async traces (no new policy runs/config changes): `async_latest50_threshold08_delay120_20261103/stall_diagnosis.json`, `red_contact_loss.json`, `held_block_slip.json`.

- Queue-empty target holds total4initialframes=.133s in all3runs, none thereafter. The152/178s figures are simulation task time, not blocked GPU/network wall time. Thus prolonged task duration in these recorded runs is not explained by waiting for missing actions. This does not assert the interactive GUI always sustains30wall-clockHz.
- Seed1030: red stable lift7.73s; held above4cm within goalXY from9.27s for about81s total; continuous red contact6.60–90.40s. At90.367s redcenterZ9.52cm, jawcommand19.20 versus actualjaw21.24; at90.40contact is lost, and90.50s blockcenterZ1.87cm. Maximum command in prior1s19.45, still more closed than actual grip~21.2. Block falls without an intentional larger opening, ends standing on its narrow edge. Yellow lifted152.23s, roughly62s after red was lost.
- Seed1032: red stable lift6.70s; held above4cm near goal8.80–76.13s(67.33s); at76.10redZ11.62cm,jawcommand18.68,feedback21.28,contacttrue;76.133contactlost;76.233redZ1.84cm. Prior1smaximumcommand19.22, still requesting closure. Yellow lifted178.20s, about102s after red loss. Red similarly ends on narrow edge. Relative block pose drifts toward finger tips while held; exact values retained in held_block_slip.json.
- Seed1031drops red earlier around8.17s, never reaches goal while held above4cm, no yellow pickup. Whole-run arm tracking absolute-error median.36/.39/.43deg and95thpercentile2.08/2.57/2.77deg; cannot infer perfect FK/physical accuracy from these tracking values.
- Earlier yellow2/3 observation remains a literal contact+lift count, but MUST NOT be described as normal red-placement-to-yellow progression or solved release. These are prolonged failed red handling with eventual uncommanded drop, followed much later by yellow. Native policy keeps generating closed/hovering motions; physical contact loss is another failure event. Specific reason for absent normal descent/release remains unresolved; visual/held-pose/physical correspondence is still suspect, not uniquely proven. No evidence real865/HIL capability was lost, no training recommendation based on these simulator failures.


### Frequent refresh interrupts native descent; threshold0.2 follow-up — 2026-11-03

User asked why real865never behaved like the stalled simulation. New evidence specifically implicates refresh frequency in prolonged hovering, without establishing a unique cause of all simulator failures. Artifacts `var/sim/async_latest50_threshold08_delay120_20261103/chunk_refresh_diagnosis/` and `var/sim/async_latest50_threshold02_delay120_20261103/`.

- Reconstructed6original observations at~15/30/60s in seeds1030/1032 by replaying saved native commands from reset; RGB SHA256 and native state exactly match original predictor calls. Advanced the identical CPU flow-noise generator to the same request number; regenerated applied chunk values match stored executed commands with maxdiff0. For each, replay to actual response arrival then execute remaining native chunk without further refresh for45commands(1.5s), versus recorded continuing-refresh trajectory from identical physics state. Actual used indices were5..8 or5..13, so only4or9actions from these chunks were consumed before replacement. All6uninterrupted continuations descend2.10–6.38cm(mean4.45cm); original refresh trajectories change height-0.46..+2.97cm(mean+0.77cm). None of these chunks yet commands full opening; this is local descent interference, not completed placement or proof that full50execution fixes the task. Supersedes any blanket claim the model never predicts descent.
- Full native865Task2 reruns: same frozen scene/physics/processors, seeds1030/1031/1032,180s,50chunk,latest_only,120ms nominal/4ticks response; ONLY remaining-threshold0.8->0.2. First request after40consumed/10remaining verified. First14control commands identical to0.8runs.16200finite steps;685prediction calls(226/221/238), holding8/6/4frames including initial4. New per-color traces and event logs retained; no GT resets or forced actions.
- Red stable lifts6.60/6.57/6.43s. First in-goal padfree stable release proxies21.00/19.67/22.33s. Release details show prior descent toblockcenter~1.8–2.6cm followed by opening commands~26–35; compare0.8seeds1030/1032losing red from9–12cm while still commanding closure at90.4/76.13s. Time holdingred above4cm near goal falls81.03->7.77s(seed1030),67.33->7.40s(seed1032); newseed1031also reaches goalandholds4.63s whereas0.8droppedbeforegoal. This is evidence threshold0.8contributes to the prolonged-hover failure, not just network waiting.
- Overall task NOT solved: yellow lifts0/3in0.2runs; after initial release the robot recontacts/pushes red or moves elsewhere. Final redgoaloffset2.69/6.53/11.38cm, so early release is not necessarily maintained. Do not equate0.2with completed stacking or identify exact historical threshold; user remembered35–40consumed, which corresponds remaining0.2–0.3in current source, but actual historicalCLI remains unconfirmed.
- Launcher default changed ONLY threshold to0.2 to preserve demonstrated descent/release improvement. Camera/geometry/checkpoint untouched; explicit `--chunk-size-threshold 0.8` restores prior trial. Next-color transition remains unresolved. No training, physical robot action or gripper force/contact edits.


### Missing taught Task2 hover in threshold0.2 runs — 2026-11-03

User observed red does not visit taught central hover. Read-only analysis of existing traces: `var/sim/async_latest50_threshold02_delay120_20261103/hover_pose_diagnosis.json`. Original865 Task2 episodes353/372/400 contain identical arm action target [-5.802197802,-14.813186813,-19.736263736,80.087912088,-23.384615385]deg at frames237/274/217. Current runtime shoulder_pan+1deg is a later corrected target and was NOT used as the865 reference. Recorded feedback nearest target has maximum joint discrepancies2.90/2.99/3.52deg.

Across saved Task2 threshold0.2 seeds1030/1031/1032, interval6s through first stable red release21/19.67/22.33s, minimum maximum absolute arm-joint discrepancy is16.59/7.55/17.01deg in executed commands;17.14/8.06/17.18deg in feedback. Gripper excluded. Thus the commanded trajectory itself misses the taught hover; motor tracking alone cannot explain this. These pose distances are not Cartesian position errors or success rates. Logs are offline trials, not proof of the currently user-controlled GUI state.

Recording `hybrid_record_task2_stack_v1.py` explicitly runs an automatic spline to runtime stack_hover after SPACE/ENTER. Native simulator inference sends the Task2 prompt and executes predicted chunks; no automatic hover macro is injected (same distinction applies to autonomous learned behavior). This architectural distinction explains why the prompt does not enforce an exact waypoint, but does NOT uniquely explain the real/sim discrepancy. Prior near-goal+height>4cm and stable release proxies did not certify taught-hover traversal or a correct stacking trajectory. Camera/held-object/state mismatch and execution timing remain candidates; do not claim Task1 switching or lost real865 capability. No model/config/controller changed in this diagnosis.


### User screenshot wrist-start alignment candidate — 2026-11-03

User supplied932x699 starting wrist screenshot with both fingers and requested camera alignment plus initial-gripper-angle audit. Artifacts `var/sim/wrist_start_alignment_20261103/`. Canonical initial state exactly matches runtime observe (wrist_roll-7.03297deg,jaw45 normalized); original865 ep353/372/400 initial wrist_roll~ -7.47/-7.74/-7.47 andjaw~44.66 support the stored pose, but supplied screenshot has no joint telemetry. Camera is attached to gripper body, left finger fixed/right moving. Current render crops right finger and target slopes opposite supplied screenshot.

Manual image-landmark fitting (four white target corners, fixed finger tip/lower notch, moving finger tip; approximate CAD correspondences via depth) cannot adequately align both target and fingers with only camera parameters at the recorded observe. Camera-only target-focused fit introduces implausible body visibility; camera-only both-finger fit residuals2D~33–109px. These rejected candidates were NOT adopted. Joint camera+initial wrist-roll/jaw visual candidate fits these7selected landmarks2.1–6.7px at640x480: FOV44.4766deg, camera translation delta[+3.20,-5.96,-1.88]mm in gripper frame, rotation-vector delta[.05055,.02668,.06091]rad; inferred starting wrist_roll+5.0336deg andjaw24.257 normalized. This is an image-fit hypothesis, NOT recovered real encoder values or a calibrated zero correction. No modification to runtime.json, global motor mappings, canonical initial state, canonical camera, physics, Top pose/FOV, dataset, or model.

Static fixed-left-finger half-image IoU check at original recorded states ep0/353/372 changes.201->.204,.455->.347,.465->.346; candidate does NOT improve the original865 captured views consistently. Thus do not promote it as better policy calibration based on this new screenshot alone. Top image byte-identical at same robot state when changing only wrist camera. Preview initial wrist rotation naturally changes the arm appearance in Top although Top camera itself is unchanged. Initial blocks retain easy test row, not screenshot block positions.

Separate no-model paused GUI launched with candidate_pose.json and save target set to same candidate (session83630,PID2193912); previous865 GUI untouched. W selects wrist. User asked asynchronously whether screenshot is automatic observe or manually adjusted; reply pending. Visual candidate is reviewable, main rollout configuration preserved; no native policy performance tested.


Follow-up: user confirmed supplied wrist screenshot is immediately after automatic observe, not a manual adjustment. Therefore do NOT adopt inferred native wrist_roll+5/jaw24 as the actual starting command. The pose-fitting candidate was explicitly marked rejected for rollout, and its separate no-model preview was stopped (session83630); original865GUI and canonical configuration remain untouched. Image fit indicates unresolved camera/CAD/encoder-to-angle correspondence, not proof of the numerical motor zero or jaw mapping error individually. Actual photo encoder telemetry/calibration and camera mount remain unmeasured. No global joint-offset correction inferred from a single screenshot.


### Provisional wrist-camera-only view adjustment applied — 2026-11-03

User explicitly requested changing wrist view after confirming reference is automatic observe. Applied only `cameras.wrist` in canonical so101_dataset_v1.json, backed up exact prior config at `var/sim/wrist_camera_only_20261103/canonical_before_exact.json`. Observe six native values, all joint/jaw mappings, Top camera, scene geometry, physics and model unchanged. Camera local position[-.0142615911,.0303834422,-.0544754184]m; FOV74.17937deg (previous40.13873); axes in verification.json. This is a provisional visual compromise, not precise calibration: both fingertips enter frame and target slope has the correct direction, but target is visibly smaller than user photo and motor housing/shape discrepancies remain. Approximate manual landmarks do not identify physical extrinsics. No claim of improved865 grasp/hover or original recorded-view accuracy.

Candidates are terminal-generated static diagnostics in the same artifact directory; selected slope.json preserves known observe, unlike rejected earlier pose fit. Verification: canonical JSON valid, only wrist camera differs; before/after initial state and qpos identical; Top RGB byte-identical at reset and after30 identical commands; physics qpos exactly identical after these30steps. Native closed-loop model not tested for efficacy. Restarted only previously identified865 Task2 GUI (oldPID2187130) with same async/latest50/threshold.2/assumed120ms settings; newPID2195529/session34883 begins paused. Actual model receives modified wrist rendering, not a display-only image.


### Wrist fixed-finger refit supersedes excessive wide view — 2026-11-03

User rejected74deg view and authorized correction prioritizing fixed finger/target over forcing both jaws into frame. Applied only cameras.wrist in canonical JSON; output `var/sim/wrist_fixed_finger_refit_20261103/`, exact backup canonical_before_exact.json. FOV74.179->42.594128deg; position[-.01692531478,.05340651417,-.02416199898]m relative gripper; axes in candidate.json. Original native observe [-.9670,-87.4286,16.6593,95.4725,-7.033,45], jaw mapping, all global joint offsets, Top and scene/physics retained.

2630 low-resolution renders fit manual approximate fixed-left-finger polygon plus4target corners from user932x699 screenshot; moving jaw was excluded. This removes prominent motor-housing visibility and restores target apparent size/slope substantially relative prior74deg view, but right finger remains outside frame. Static one-point right-tip diagnostic varying normalized jaw10..55 finds best27.924, still90.5px mismatch to manually selected real tip (vs214.6px at45). Do NOT infer a valid jaw calibration or adopt27.9 as real observe from this result; camera/CAD/real calibration correspondence remains unresolved. The narrowing diagnostic is NOT applied.

Before/after Top images identical at reset and after30 identical commands; native state and physics qpos identical. No model rollout efficacy tested. Restarted only identified existing865 viewerPID2196618 using same async/latest50/threshold.2/120ms, newPID2197464/session17904, Task2 paused. Canonical update and changed-only check recorded in verification.json. Previous74deg image is superseded, not a calibration success.


### Recorded initial-opening discrepancy and ep0-reference wrist fit — 2026-11-03

User again rejected wrist angle and supplied actual/sim images. Found an unjustified earlier assumption: automatic observe does NOT establish that the photographed run used current runtime jaw45. Cached original865 dataset episode0/20 initial recorded states havejaw27.207977; Task2 episodes353/372 havejaw44.65812. Real ep0 image resembles supplied two-finger view, while real ep353 initial image has only left finger. Exact user screenshot provenance/telemetry remains unidentified; do NOT claim it is ep0 or that user photo definitely hasjaw27.

Diagnostics: fixed-state45 both-finger camera-only fit cannot also match background (`var/sim/wrist_both_fingers_refit_20261103/`, not adopted). An automatic HSV multi-episode fit (`wrist_recorded_observe_refit_20261103`) was rejected: hue threshold120 excluded dark blue-purple finger pixels and included some target-border artifacts; reported IoUs are not reliable complete-finger alignment metrics. No claims based on those masks.

New selected candidate uses manually traced real ep0 finger outlines and two visible inner target corners with the exact recorded ep0state during fitting. Artifacts `var/sim/wrist_reference_ep0_refit_20261103/`, real_sim.jpg (left actual ep0, right synthetic; NOT user's attachment), before_after.jpg, fit.json andverification.json. Camera FOV44.74938deg; local position[-.0123185502,.0516393175,-.0314353363]m; axes in candidate.json. Both fingertips visible at roughly similar height and foreground outline closer; background target orientation still notably wrong. This is an approximate single-reference visual fit, not calibrated digital twin or improved865 rollout. Initial easy block row was NOT changed to source episode layout.

Applied cameras.wrist plus simulation initial_state[5]=27.207977 (reference-opening preset), and its source metadata. Native first5 observe, runtime.json itself, allglobal joint offsets/jaw mapping, Top camera and physics retained. Unlike previous updates, this DOES change initial opening; subsequent native trials are not camera-only ablations versus priorjaw45 runs. It is an honest native state27.208, not a hidden mesh/observation mismatch. User was explicitly told reference opening and photo-telemetry uncertainty before application. Backup canonical_before_exact.json. Top pixels unchanged at the SAME jaw state; naturally actual reset Top jaw appearance changes.30same-state same-command physics qpos exactly equal. No model rollout efficacy tested. Replaced only identified865GUI PID2197464, launching same Task2 async/latest50/.2/120ms paused.


### Residual wrist-view mismatch: CAD roll-zero diagnostic — 2026-11-03

User still sees different target/finger appearance after ep0 reference fit. Static candidates in `var/sim/wrist_roll_geometry_audit_20261103/` adjust ONLY copied CAD wrist-roll zero by0/8/12/16deg, preserving native observe values and camera-local extrinsics. This changes background target orientation while leaving attached-camera finger projection invariant, showing that remaining background mismatch cannot uniquely be assigned to camera rotation. +8..12deg visually moves target slope toward reference, but no uniquely identified real offset or generalization across poses is established. These candidates change gripper physical orientation and could affect pickup; NONE adopted. Canonical remains44.749deg wrist camera/initialjaw27.207977/oldglobal offsets.

Actual finger inner gray padding is not separately represented in visual CAD. A non-colliding gray-panel mockup placed at contact-box surfaces produced visibly floating panels and was rejected (`pad_visual_candidate.xml/png`). Collision boxes are approximations, not valid visual surface coordinates. No camera/motor/physics/source changes made in this audit. Do not present candidate improvements as native policy or real calibration evidence.


### User-reference wrist camera angle correction — 2026-11-03

Supersedes ep0-reference camera extrinsics only: active wrist FOV44.013234deg, local position[-0.015531627,0.051629995,-0.034561122]m; exact axes in canonical JSON. Fit used manual finger outlines and three visible target inner corners from the user's latest934x704 real screenshot, with current initial jaw27.207977 and all other native joints fixed. Goal tilt now follows the reference direction; right fingertip height still differs, CAD finger appearance and close test-block layout remain different. Approximate visual fit, not uniquely identified calibration or improved policy performance.

Only cameras.wrist changed. Initial state/global joint offsets, jaw mapping, locked Top and physics unchanged. Reset Top pixels and30identical-command qpos/final Top pixels were byte-identical. No model rollout evaluation. Artifacts and exact rollback: var/sim/wrist_user_angle_refit_20261103/{before_after.jpg,after.png,verification.json,canonical_before_exact.json}. Fresh launch required to load JSON.


### Skewed block self-alignment contact audit — 2026-11-03

User reports real jaws square a skewed block during closing but simulation does not. Source scene.py uses invisible fixed/moving pad boxes, sliding friction2 and condim4; block friction[1,.01,.001] yields effective pad-block sliding2/torsion.01 at equal priority (MuJoCo elementwise maximum). Contact solver softness does not constitute a deforming real pad. Motor force cap3.35Nm is an unidentified prior.

Artifacts: var/sim/skew_grasp_contact_audit_20261103/. Controlled fixture uses original865 ep20f124 gripper orientation, current box geometry,4x4x2cm/30g block, full closure with no VLA. Synthetic centered block yaw±20deg: rigid fixture retains22.8/23.3deg error, explicit pair sliding2->0.5 reduces9.6/9.2deg. Dynamic freejoint fixture welded to prescribed mocap mount (BLOCK NOT WELDED) repeats closure and50mm lift: current closure error19.2/18.4deg versus7.9/6.7deg with sliding0.5; all three tested yaw(-20,0,+20) lift approximately50mm with persistent bilateral contact in both settings. This supports friction-sensitive jamming/self-alignment mismatch, not sole cause of the user's exact UI failure or a calibrated replacement friction. Lower friction remains imperfect and could fail at other poses.

Valid results: clearance_results.json and dynamic_lift_results.json; interpretation.json describes protocol. Reject initial results.json because jaw touched floor. Reject lift_results.json because static model.body_pos relocation lacks valid moving-fixture velocity; superseded by dynamic fixture. No canonical/source/camera/GUI edits, no restart/model run, no real hardware. Need broader replay and actual pad geometry/force calibration before adopting contact changes. Official contact mixing reference: https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters .


### Broader contact-friction sweep — 2026-11-03

Authorized follow-up to skew alignment diagnosis. Artifacts: var/sim/grasp_friction_sweep_20261103/{plan.json,summary.json,summary.csv,replay_results.json,fixture_results.json}. Canonical camera/physics config and running GUI unchanged. No source edits, no policy retraining/inference.

Five full-scene cases: current auto contacts, explicit-pair2control, pair1, pair0.5, pair0.25. ONLY pad-block tangential friction changed; condim4/torsion0.01/solref0.0075,1 retained (existing mixed values). Pair2 yields bitwise-identical states and block positions to current for all6episodes. Six uninterrupted original865 recorded-command episodes20/48/353/372/380/415, all5colors (30attempts), same original camera-derived starting poses/yaw and true recorded initial robot state. Poses inferred with frozen offsets_only Top calibration, not current visually adjusted Top. Stable lift criterion: >=10consecutive30Hzframes with centerZ>3cm and bilateral pad contact, before first post-close commandgripper>25. This measures lift support, not completed real placement/stack success. Current26/30; friction1=18/30;0.5=17/30;0.25=17/30. Airborne-detach/floor flags remain proxies, not adjudicated release errors.

Controlled dynamic fixture:3recorded approach orientations(ep20,353,372), yaw-30/-20/-10/0/10/20/30, tangent offsets-5/0/+5mm=63conditions per friction,252runs. Gripper freejoint is driven through mocap weld; block is free and never attached/snapped. Height clearance set by all jaw angles to avoid floor collision; synthetic fixture is not exact user screenshot reproduction. Close for3s then smooth50mm lift and1s hold. Current2=62/63hold;1=35/63;0.5=32/63;0.25=34/63. For the18initial±20deg conditions, median remaining closure yaw19.0/18.9/9.5/4.4deg respectively. Lower friction improves alignment in some poses but severely regresses hold in others.

Among16segments with successful lifts and usable near-flat yaw in BOTH current and0.5 replay, median per-segment yaw error12.65->3.95deg; conditional subset, do not present as overall benefit. No uniform reduction adopted. Next investigate contact shape/depth, pad compliance and identified forces; do not add automatic block alignment or arbitrary success attachment. Actual real coefficients/torques/padding unidentified. Example videos ep353_green_current_vs_mu0p5.mp4 and ep372_red_current_vs_mu0p5.mp4 show same recorded commands; baseline at left,0.5right; top and wrist panels.


### Hard printed jaw geometry and contact compliance — 2026-11-03

User clarified the contacting material is HARD3Dprinter filament, not an attached compliant rubber/foam pad. Exact polymer/friction/real force calibration remain unknown. Original two collision boxes filled CAD inner-face steps by up to~2–4mm. Existing recorded-command replays also had numerical pad-block interpenetration p95=5.09mm,max5.54mm; do not interpret prior high lift counts as physical calibration.

Created9convex CAD pieces (4fixed,5moving) by slicing actual visual STL at longitudinal contact-face steps, transforming into body coordinates, clipping with2um boundary trims, convexifying, and reducing hull vertices to maximum outward facet residual<50um. This is approximate convex collision, fills holes/within-slice cavities, and is not exact full CAD surface collision. Derived assets and provenance/license lineage: project/assets/simulation/so101/contact_segments/. Original visual meshes, robot inertias/motors, joint offsets/mapping, cameras and default config retained. scene.py supports opt-in cad_segmented_meshes and explicit finger-block contact pairs, with no block attachments/automatic alignment.

Separate preset project/config/simulation/so101_cad_contact_hard.json uses friction2 unchanged, solref[.004,1], solimp[.99,.999,.001,.5,2]. These are numerical rigid-contact priors, NOT measured plastic compliance. All7cases evaluated on same6full recorded-command episodes(30grasps) plus63synthetic closure/lift conditions each. Original:26/30lifts,62/63fixtureholds,p95penetration5.09mm. CAD-only:22/30,62/63,4.00mm. CAD+solref.004/defaultimpedance:23/30,61/63,1.48mm. Chosen diagnostic hard-contact preset:20/30,61/63,0.271mm(max0.557). Initial±20deg closure yaw median19.0->19.95deg, so self-alignment NOT solved. Hard-friction1/0.5give16/30and15/30lifts; softer contacts allow excessive7–10mm overlap and are rejected. Kept original default and running GUI unchanged; new preset is a diagnostic comparator, not improved policy or confirmed real calibration.

Artifacts var/sim/pad_geometry_compliance_20261103/: summary.json/csv, mesh_geometry.json, cad_vs_collision.png, contact_geometry_comparison.jpg, replay/fixture outputs and verification.json. Builder-generated preset reproduces separately tested XML qpos exactly over all6full episodes. Default builder reproduces old physics; Top and Wrist reset RGB identical. Four focused tests passed (segmented geometry/camera/inertia/freefall, contactclock, grasp-release/noattachment, offsetlimits). AST and4simulationJSONchecks passed; ruff unavailable in current environment. No real hardware or nativeVLA policy run. Official contact stiffness meaning: https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters .


### Recorded actual-state grasp geometry diagnosis — 2026-11-03

User authorized checking next calibration priority after hard-filament contact audit. Compared original865 episodes20/48/353/372/380/415, five colors each, at close-2 / close+12 / close+35 using recorded observation.state, NOT target action. Original videos decoded with ffmpeg libdav1d; frame path/timestamp provenance retained. Seven real-grasp review montages show closing and lift; early episodes20/48 hold jaw native state~26, later353/372/380/415~21, while targets mostly0. Native gripper is normalized0..100, not degrees. Different grip depth/orientation/historical calibration may explain this; no identified normalization bug. Current CAD gap varies strongly by longitudinal contact depth; e.g.native26.5 gives42.3–47.7mm at sampled depths, native21 gives36.3–39.3mm. These rays are not global minimum aperture or measured real contact width.

Static actual-state poses in hard CAD geometry with current restored first-five offsets yield negative jaw-to-support vertex clearances in24/30preclose poses;22/30 exceed1mm, worst18.85mm, median4.84mm below support. Closing+12:16/30negative,14/30exceed1mm,worst13.78mm. Lift+35:0/30negative. Vertices checked against actual collidable table regions, mount exclusion, and lab floorZ=-25mm; not simply infinite Z0 plane. These are impossible PRESCRIBED STATIC configurations, NOT measured dynamic solver penetration or proof of actual real-floor contact.

Diagnostic nominal first-five offsets[0,0,0,0,-90] remove all negative clearances, but preclose minimum jaw height median21.92mm above support (block20mm);16/30are above20mm. Thus neither restoring nominal blindly nor adding softness resolves actual-state geometry. Recalibrate joint zero/base-support registration against multiple observed poses before more friction/force sweeps. Existing restored offsets trade grasp fit against geometry; root split among joint zero, base support and historical sensor calibration remains unidentifiable from this test alone.

Artifacts: var/sim/grasp_state_geometry_check_20261103/{summary.json,support_clearance.json,static_recorded_state_geometry.json,jaw_gap_table.json,frame_provenance.json,review_cases.json};3real/current/nominal preclose comparison panels and7real temporal montages. Simulation panels use frozen camera-inferred initial blocks, not reconstructed block movement at each frame; visual matches are qualitative only. No canonical config, camera, source implementation, GUI restart, new training or policy rollout. Existing default SHA256420fdf7f744b0d215533e28b80e16583e957e8e593261217e078c09c0748cd58 verified unchanged.

### User interactive friction0.5 trial — 2026-11-04

User requested applying ONLY finger-block sliding friction0.5 to the visible simulator. Viewer has no config hot reload. Preserved frozen active scene viewer_20261103_224732_2202765; added10explicit fixed/moving-pad x5block contact pairs with sliding0.5, torsional/rolling and mixed solref/solimp identical to previous automatic contacts. Compiled geometry, cameras, masses, initial qpos, actuator gains/force limits and geom friction verified unchanged. Force cap remains3.35Nm. No default JSON/source edits. Trial artifacts var/sim/manual_friction05_20261104/{scene.xml,config.json,verification.json,launch.json,viewer.log}. Metadata contact override is applied in frozen XML, not generic config rebuild. Stopped verified old viewer PID2202765; relaunched865Task2 async/latest_only50/remaining0.2/120ms paused, launcher2299795. Camera save targets trial config. User will manually run; no performance result claimed.


### Interactive wrist overlay editor — 2026-11-04

Added simulation/align_wrist_camera.py, project/assets/simulation/wrist_alignment.html and project/scripts/tools/open_wrist_alignment.sh. Local single-thread HTTP server127.0.0.1:8877 owns OSMesa renderer;7recorded preclose wrist images and exact observation.state. Camera-local startup translation3axes (0.1mm), XYZ angle offsets (0.1deg), vertical FOV and client overlay opacity. Switching references preserves camera controls. Static block layout is inferred INITIAL layout, not reconstructed post-action state. No image registration/warp, no robot pose edits, no policy inference; cannot identify motor/calibration errors from visual fit alone.

Source scene is frozen manual_friction05_return_20261104; current running simulator remains unchanged. Candidate saves only edited wrist camera plus audit metadata to var/sim/wrist_alignment_20261104/edits/candidate_config.json with timestamped backups; NOT automatic default/current-viewer update. UI also saves last_edit.json and saved_overlay50.png. Startup script defaults depend on preserved local diagnostic assets; supports CLI overrides. Tests:7scene render, changed pixels, exact reset, unchanged Top pixels/qpos, saved other config fields preserved, invalid inputs rejected; HTTP info/render smoke and browser launch successful. JSON and shell syntax checks run. No hardware/model tests because camera-only offline tool.


### Top browser alignment with initial layouts — 2026-11-05

User explicitly requested HTML Top controls, multiple references restricted to initial poses, and matching blocks. Extended existing align_wrist_camera.py/browser UI with optional camera and reference manifest; legacy wrist CLI preserved. New open_top_alignment_browser.sh runs localhost8878. Six references: original865 episodes0/20/48/353/372/400 frame0 RGB plus exact recorded state[0]. No post-grasp frames or common substituted observe pose. Thirty block centers/yaws inferred from previously reviewed/corrected frame0 color rectangles using startup Top projection at20.1mm top plane,4x4x2cm blocks; centerZ10.1mm. Positions remain fixed during camera edits, are camera-dependent image estimates, not independent calibration landmarks. Use target/paper/checker for calibration. Six initial50percent overlays visually checked; small silhouette differences remain.

Source latest wrist_candidate_applied_20261104 frozen scene/config preserves saved user wrist camera. Shared UI supports camera-local XYZ translations/rotations,FOV,opacity,scene switch,reset and separate save. Top save includes selected reference initial_state/initial_blocks and all reference layouts separately; updates OpenCV Top metadata through CameraEditor. Input defaults/current MuJoCo viewer untouched. Artifacts var/sim/top_browser_alignment_20261105/references.json,starting_config.json,six_initial_overlays.jpg,launch.json,server.log; user candidates under edits/. Tests:6initial renders; Top changes pixels but not wrist/qpos; candidate keeps wrist and selected initial layout; existing wrist render/save regression retains Top/initialstate; shell/AST syntax; HTTP info/render and browser open. No policy or physical robot tests.


### User base translation — 2026-11-05

User requested whole arm0.5cm to Top-view right in live simulator and Top browser editor. Applied worldY+0.005m to fixed base body (Top right approximately+Y), keeping baseX/Z, all local joints, cameras, blocks, motor gains/force limits and friction0.5 unchanged. Wrist world camera follows translated robot; local mount unchanged. Frozen scene/config and backups/verification under var/sim/base_right5mm_20261105/. Verified base/gripper/movingjaw world positions translate exactly[0,.005,0]; Top world pose and blocks remain identical. scene.build now supports finite3-vector robot_base_position_m (absent retains legacy CAD base). Canonical and Top editor starting config receive base position only; no unrelated camera adoption. Fresh builder verification passed.

Reopened865Task2async/latest50/threshold0.2/120ms viewer paused and Top8878 server with new scene; all6frame0 reference layouts retained. Existing wrist8877 tool not restarted. Top browser reopened; unsaved browser controls remain client-side in existing tab and are resubmitted on next interaction, newly opened tab starts baseline. Default contact box/motor geometry unchanged; support mount-clearance region retained.

2026-11-05 direction correction: user specified Top-view LEFT, superseding previous right shift. Base now world[0,-0.005,0]m:5mm left of original,10mm left of previous+Y5mm trial. Frozen scene/config/backups/verification in var/sim/base_left5mm_20261105/. Canonical and Top starting configs plus browser launcher updated. Verified all robot bodies translate[0,-.01,0] relative previous trial; local cameras, blocks, motor settings and friction retained. Viewer865Task2 and Top8878 restarted; render endpoint passed. Previous right-shift artifacts retained only as history.


### Joint-offset refit with latest camera/base — 2026-11-05

User confirmed no unsaved Top slider changes; froze currently applied Top, user-saved wrist, base[0,-.005,0], jaw mapping, motor/contact settings and friction0.5. Source var/sim/base_left5mm_20261105; no live/default edits. Refit first5 offsets on episodes0/20/35315preclose states; check48/372/40015states. These episodes have been used before; separate checks are NOT new unseen validation. Targets are frame0 image-derived block centers using current camera; assumes no pregrasp block movement. Fixed CAD local grasp point prior[.012,.0005,-.087] remains uncertain.

Compared current, nominal, robust XYZpoint-only and floor-constrained variants. Floor clearance uses convex-hull vertices of full visual fixed/moving fingerCAD, tested against collidable table regions including mount exclusion/floor; only close-2 snapshots. Constrained SLSQP minimizes XYproxy, penalizes grasp-pointZ outside4..20mm and weak0.2mm/deg prior, with minimum clearance1mm/3mm on FIT states. Both bounded solutions saturate wrist-roll=-70deg; not a physically identified zero. Point-only checkXY14.47->13.14mm but23/30below-floor>1mm vs22current. Clearance1mm checkXY12.88mm and0/30below-floor>1mm, but grasp-point height median~29.6mm and rollbound signal unresolved geometry/assumptions.

Same current-camera frame0block layouts/native recorded commands replayed uninterrupted for all6episodes at friction0.5: current16/30liftproxy, point-only17/30, clearance1mm6/30. Metric remains>=10consecutive frames(centerZ>3cm and bilateral pads) before actiongripper>25, not valid real grasp or placement proof. Candidate logical limits shifted with offsets to preserve native angle envelope. No candidate adopted. Need direct visible finger/contact correspondences and historical sensor/CAD zero correspondence rather than treating block-center proxy fit as true calibration. Artifacts var/sim/joint_refit_current_20261105/{plan.json,static_report.json,replay_report.json,summary.json,ep20_real_current_candidate.jpg,ep48_real_current_candidate.jpg,ep372_real_current_candidate.jpg};candidate configs/XML/traces retained.

### Observe-pose shoulder-only sensitivity — 2026-11-11

User requested verification of apparent initial-pose droop. Static exact recorded states from six episodes (0,20,48,353,372,400), frame0 plus 30 preclose frames, compared with fixed base_left5mm_20261105 XML/cameras/blocks. Shoulder offsets current9.09643,6,3,0 degrees; also historical point-only multi-joint candidate. No active configuration or viewer edits. At 30 pregrasp states, mean geometric grasp-reference Z changes 12.23 ->25.11->37.84->50.79mm as shoulder offset decreases. Mean block-center-proxy XYZ distances 13.57->22.96->35.03->47.85mm. These are geometric priors/camera-derived target estimates, NOT actual measured fingertip errors or task performance. Removing shoulder offset lifts initial pose but also raises pregrasp reference ~38.56mm; cannot justify shoulder-zero adoption from initial appearance. HSV purple-mask IoU exploratory only: includes blue blocks/background artifacts and camera-local finger appearance; not reliable evidence of actual joint zero. Visual review of top/wrist comparisons confirms unresolved camera/joint/geometry correspondence. Prior ep353 hold test 3s showed <=0.131deg per-joint deviation, ruling out substantial servo sag only for that tested condition. Exact cause and corrected offsets remain unresolved. Artifacts var/sim/observe_pose_validation_20261111/{index.html,manifest.json,report.json,pregrasp_comparison.jpg}; browser supports 36 scenes, 5 variants, both cameras and opacity. No new fit or policy run.

### Direct visual-correspondence feasibility and wrist-reference inconsistency — 2026-11-11

Rendered six Top pregrasp frames with projected joint anchors (ep0/20/48 red/yellow). Several elbow/wrist anchors lie outside image or are hidden by housings/cables; no guessed center clicks used to fit joint offsets. Before fitting, reviewed six original frame0 wrist images. Fixed left-finger silhouette upper tip differs: ep0 approximately(242,144), ep20/48(249,146), ep353(284,148), ep372(283,148), ep400(268,148). A 27-threshold sensitivity check gives ep0 X241..243 and ep372 X283..284: ~40px difference remains. Ep353 has a permissive-threshold connected-component outlier due to background contamination; do not treat its full threshold range as valid tip uncertainty. Original visible marked landmarks reviewed in fixed_finger_tip_review.jpg. These pixels are image silhouette measurements, not metric fingertip positions.

MuJoCo wrist camera and fixed jaw attach to the same gripper body. Projecting a fixed local point across all36 recorded states changes by <6e-13px per axis. Thus upstream joint offsets cannot explain a changed fixed-jaw image projection under that rigid mounting assumption. Camera mounting/intrinsics/crop/real geometry/compliance remain alternative explanations; historical physical mounting unverified. This finding does NOT establish the cause of Top-view initial droop. Mixed wrist references cannot be assumed to share one exact camera calibration. Saved diagnostic-only ep353_reference.json (frame0 plus5preclose states), matching user's screenshot; no active camera/joint config changes. Artifacts var/sim/direct_landmark_check_20261111/{candidate_frames.json,ep*_joint_centers.png,fixed_finger_tip_review.jpg,fixed_finger_pixels.json,rigid_camera_check.json,ep353_reference.json}. Next fit requires visible geometric correspondences in a consistent reference session, with occluded landmarks excluded.

### Three-stage Task2 placement diagnosis — 2026-11-11

User authorized all three checks: recorded-state pose reproduction, recorded-action physics replay, and model inference. Frozen base_left5mm scene/config; no active viewer/config edits. Confirmed metadata Task2 for episodes353 and372. First red only, replay ranges353:f119..355(close121,release311),372:f148..383(close150,release339). State-only render keeps blocks fixed and is explicitly arm-pose-only, not a block trajectory test. Original decoded initial comparison frames bit-identical to cached PNGs. No independent real 3D landmark measurements: geometry accuracy remains unresolved; visible residual differences present.

Action physics: ep353 red lifted to172.6mm, final(269.73,-17.70,9.94)mm inside target; ep372 maxredZ13.8mm, never lifted, final(61.38,-323.25,9.96)mm. Tracking FK between simulated execution and simulated recorded-state reproduction mean/max35314.46/29.85mm,37215.97/42.20mm; NOT physical real-world position error. Replay from frame0 control reproduces353 placement and372 grasp failure, so failure not solely caused by pregrasp reset.

Explicit 865 cached snapshot eb236b515e2cc0e1e8d479d455aa733ec9eaaca9, same processor, seed1030. Async offline worker latest_only50,remaining threshold0.2, assumed120ms response (4sim steps); actual historical latency unverified. 450steps per episode from pregrasp, no GT resets/weld:353 red eventually on floor in region;372 failsgrasp. Paired real-vs-render image predictions fix recorded state, task and noise. Four phases/episode,40step5armjoint mean MAE:3531.037deg real vs4.901sim;3721.262vs6.040. Sim object positions use recorded-action physics snapshots (not guaranteed true real held poses); image intervention includes geometry/object differences, not pure appearance.353 postliftf1561.018vs6.300deg; Top-only synthetic2.422, wrist-onlysynthetic2.574. Atf2331.271real,2.204Toponly,4.851wristonly,5.353both. Single-seed diagnostic, not success/generality evidence.

Additional postgrasp branch: replay353 fromframe0 through155, naturallyheldredZ80.7mm, cloneqpos/qvel/act/ctrl/qacc_warmstart/time; no attachment. Recorded commands branch200steps,model865450steps. Both red ultimately inside target on floor. First continuous1son-floor-in-region at5.233s recorded vs7.000s model. Final targetcenterXYdistance13.47vs13.10mm; atmatched6.667s model stillZ42.81mm,centerXYdistance27.69mm. Task2 full5stack not tested. Cannot claim model placement failure reproduced in353. Main conclusions: physical grasp mismatch remains in372; synthetic image changes predictions; successful held state can still be placed by865 in353. Do not attribute all user's live failures to one mechanism.

Host viewer startup args865 but latest live_policy.json selection path575 (mtime2026-11-05 15:03:40); lastselection record differs from startup. Do not assert live loaded model solely from argv. Our evaluation explicitly865. Artifacts var/sim/three_stage_placement_check_20261111/, six H264browser videos,index.html,plan/results/replayNPZ/pairedchunks, cameraablation, frame0control, postgraspbranch/timing. Existing Tokenizer/model pad_token_id128002 warning persists; no runtime exception, identical preprocessing in real/sim branches. No source modification.

### 372 grasp isolation and response-fit candidate — 2026-11-11

User requested fix failed372 before further model tests. Kept friction0.5, frozen cameras/base/block layout, no live changes. Full frame0 action replay372 has NO finger/block contacts through185; red remains at initial(28.075,-349.286,10.1)mm settlingZ9.94. Earlier pregrasp-reset replay nudged it; do not incorrectly claim full replay pushed it away. Actual command/state differences around140: elbow action~-59.43 vs observation~-55.69deg. Existing sim trajectory differs from observed follower trajectory. Recorded-state static pose overlaps old fixed_pad/block by~10–14mm at140..155 (geometry mismatch evidence, not physical deformation).

17variant coarse sensitivity plus9small lift/wrist variants: lift+1deg fixes372 but breaks353; global armkp10,kv4 lifts both but worsens measured joint tracking (~3–5deg), so not adopted. Historical point-onlyoffset candidate still fails372. No success-count-based offset adoption.

Fit independent first5 position-servo kp/kv to original action[t] -> native observation.state[t+1], pregrasp windows0..firstclose-25, sample every3frames afterframe5. Fit episodes0,20,353; check48,372,400 (previously inspected diagnostics, not pristine unseen data). Offsets, gripper servo, torquecaps, dof damping/friction fixed. scipy least_squares logparameters boundedkp5..200,kv.3..15,soft_l1fscale2,max_nfev25; terminated evaluation limit,225objectivecalls, NOT declared converged identification. kp=[9.0287,15.5111,9.1758,8.9097,8.7628],kv=[.36336,.98513,.51013,.3,.30000004]. Check3episode equal-weight 5jointMAE1.5724->.5072deg;3721.7896->.4505deg. This is native joint tracking, not millimetre calibration or task accuracy.

Full recorded-action firstred replay6episodes: baseline bilateral-lift>=10frames2/6(20,353);responsecandidate4/6(0,20,372,400), but353 regresses.372 candidate longest bilateral lift141frames, eventual region placement, maxpad penetration2.52mm; this alone not valid physical grasp proof. Kept current contacts and also transplanted9 CAD segments from historical hardcandidate to latest frozen scene, preserving visual geometry/cameras/base. Shape-only currentcompliance and hardcompliance(.004, solimp.99/.999) both fail372/353/48 while lifting0/20/400. Hard penetration~.04–.45mm. Thus motor response fit is supported by heldout joint trajectories but global calibration/grasp not solved. No runtime adoption; no865 rerun because prerequisite regression check failed.

Artifacts var/sim/grasp372_contact_fix_20261111/{baseline_approach_contacts.json,sweep.json,micro_sweep.json,servo_fit.json,servo_validation.json,contact_geometry_validation.json,servo_candidate.xml,servo_candidate_config.json,servo_cad.xml,servo_cad_hard.xml,ep*_trace.json,index.html,ep372_comparison_browser.mp4}. Frozen candidate config records perjointoverride separately; scene.build does NOT implement that diagnostic override, so use frozen XML only. Browser video real/current/responsefit/responsefit+hardCAD, originalframe110..383 rendered10fps; no source scripts created, inline experiments only. No canonical config/viewer modifications.


### 2026-11-11 — User-authorized servo candidate application and 865 closed-loop check
- Applied only five non-gripper actuator kp/kv overrides from `var/sim/grasp372_contact_fix_20261111/servo_candidate.xml` to a separate live scene `var/sim/servo_applied_20261111/scene.xml`; baseline retained. XML diff confirms five position elements only. Gripper 80/4, pair friction 0.5, cameras, offsets, contact boxes, torque caps and easy-row live layout unchanged. Frozen XML required; scene rebuild from global config would lose per-joint override.
- Restarted only previous baseline viewer; new viewer explicitly loads pinned 865 Task2, latest_only50, remaining threshold0.2, minimum120ms. `launch.json`, `live_policy.json`, previous logs preserved.
- Fresh matched baseline/candidate evaluation: seed1030, 450 steps (15s), fixed emulated120ms, reference blocks, actual pregrasp state353f119/372f148. New simulated observations every request; no GT state resets, held-object initialization or weld. Baseline exactly reproduces earlier results.
- 372 baseline/candidate max red center heights13.924/13.960mm; both fail to lift/transport. 353 baseline/candidate143.484/116.263mm; both put first red block on floor inside target, final XYZ mm baseline[295.632,10.031,9.939], candidate[268.808,10.776,9.890]. This is two diagnostic first-red trials, not five-block stacking success or real-world validation. Earlier recorded-action replay improvement does not establish model rollout improvement; full-frame0 replay and pregrasp-reset policy evaluation have different initial conditions.
- Videos, traces, events, XML changes, contact sheet and comparison HTML stored in `var/sim/servo_applied_20261111/`. Candidate left active for user's requested interactive inspection; no claim of a generally validated calibration.

### 2026-11-11 — Wrist/block rotation diagnosis
Replayed all450 saved865 commands for353 baseline/candidate; native states match saved traces exactly (max discrepancy0). Candidate roll mean absolute tracking error0.739deg, max3.599deg; at7s command-27.599deg actual-27.803deg. World-XY line between pad centers deviates19.209deg from nearest target axis; red block nearest-axis mismatch to this line7.086deg while contacting both pads. These are projected axes, not a full3D contact alignment metric. No large wrist tracking failure at that sampled descent. Baseline similarly tilted17.482deg at7s with0.094deg roll error.
Recorded actual353 state mapped statically into current geometry is also tilted: frame296 roll-21.802deg, projected grip deviation-18.040deg; frame310 -19.092deg. Existing paired real/sim top images353f296 visually show real gripper straighter than mapped simulation. This points to calibration/kinematic geometry or registration mismatch, not proof of model-only rotation error; exact offset correction not identified and no new offset applied. Supplied live screenshot's exact time/state is unavailable; diagnosis concerns saved353 rollout. Evidence under `var/sim/servo_applied_20261111/rotation_audit/`, including traces, projected angles, and paired images.

### 2026-11-11 — Provisional wrist-roll visual refit and live application
- User authorized calibration. Important correction: previously reported18–19deg is deviation from target axes, NOT measured real-vs-sim calibration error. Must not directly subtract18deg.
- Manually approximate visible finger/contact pairs in original Top images353f233/f296 (fit) and372f262/f324 (diagnostic check); fit projected simulated pad-center line angle with camera/other joints fixed. Pixels and uncertainty caveat saved in fit.json. This is approximate visual correspondence, not exact homologous CAD landmarks, not physical metrology. Unconstrained bounded fit delta+4.507deg; +5 rounded candidate prepared but NOT live-adopted.
- Full first-red recorded-command frame0 replay at friction0.5 for episodes0/20/48/353/372/400: +5 loses372 lift (141->0frames), +4 also loses372. +1,+2,+3 preserve previous binary lift outcomes(0/20/372/400 lift;48/353 fail). +3 chosen as provisional partial correction, not unique identified zero and not policy-performance optimization. Offset-86.0288748->-83.0288748deg; wrist joint/actuator bounds shifted+3deg to preserve native range; other offsets/cameras/servo gains/contact geometry fixed. Current scene remains experimental servo-fit.
- +3 projected visual line errors for four marked frames:3.819->2.547,2.315->0.051,6.616->4.915,5.985->3.977deg; annotation uncertainty means these are fit diagnostics, not precise accuracy claims. Inverse native/sim conversion verified; observe3second hold finite, small changes; all pair slidingfriction0.5.
- 865 closed-loop pregrasp-reset matched tests15seconds seed1030 latest_only50/remaining0.2/fixed120ms:353 liftsred111.114mm and final[276.497,-11.132,9.920]mm inside/onfloor;372 no pickup(max9.939mm),final[32.846,-338.967,9.939]mm. Same success/failure as previous servo candidate, no claimed overall grasp improvement.
- Applied separate frozen scene/config `var/sim/wrist_roll_refit_20261111/` via viewer restart865Task2, easy-row layout retained. Previous scene/config/logs kept. HTML real/before/after with opacity slider and model videos opened. +5 XML/config retained separately as rejected candidate. No runtime source or canonical camera config edits.

### 2026-11-11 — User-requested parallel placement orientation trial
User rejected residual tilted gripper and explicitly requested adjustment. Created `var/sim/wrist_parallel_trial_20261111/` with wrist-roll offset-83.0288748->-63.0288748deg(+20relative,+23fromservo baseline), preserving native joint/actuator envelopes by shifting bothrollbounds20deg. Other settings including camera extrinsics,0.5friction,servo-fit gains unchanged. This is geometric placement alignment trial, NOT identified real robot calibration and NOT automatic task-conditioned orientation control; global mapping affects approach too. Original variants preserved.
Static comparison at saved353step209: projected pad-center closing-axis deviation from target axes-19.145->0.417deg; copied same physical state/block placement with wrist rotated only, not claimed dynamic grasp success.
New 865 Task2 closed-loop runs seed1030,450steps,pregrasp119/148,latest_only50 remaining0.2 emulated120ms:353redmaxheight125.484mm,final[268.193,-2.228,9.939]mm inregion/onfloor; grip deviations6s5.4deg,7s2.4deg,10s-0.2deg,15s-2.9deg.372stillfails(max12.142mm). Inspected video contact sheet;353place direction markedlystraighter. No5block stack/realtransfer conclusion.
Applied trial to live viewer865Task2, originaleasyrowlayout, startup paused; comparisonHTML/videos opened. Previous +3config/logs retained. No magnet/block rotation snapping or addedpolicy-controllercode.

### 2026-11-11 — Post-release return/regrasp verification
User reports repeated regrasp after release. No config/control modifications made during diagnosis. Current paralleltrial(-63.0289rolloffset),865Task2,seed1030,latest_only50/remaining0.2/emulated120ms.
- 353pregrasp119 extended40s: after8s red stays floor9.939mm; leaves around15–16s, yellow approach20s, no red regrasp loop. Post8s receives43newchunks,0heldsteps,first5trackingMAE1.663deg. Initial commentary that model closes near release was narrowed after extended evidence: 353 has delay, not sustained red relift.
- Same default easy-row arrangement/observe as live viewer,50s: repeatedredbilaterallift intervals27.4–27.97,31.9–32.27,39.73–40.43,44.33–45.10s, afterinitial6.17–10.37lift. New model outputs explicitly closejaw(e.g20s5.89command/34.31actual,40s4.32/22.50); blockage gap atclosing is expected contact, not evidence of whole-arm lock. Video confirms repeated red manipulation without yellow transition.
- 3538sphysicsstate replay exactly matchesnative trace; replacing policy with recordedreturn341..430 for3s raises padmid32.496->180.698mm(max216.794),movesXYto[119.039,-142.225]mm. Shows return mechanically feasible in that state; not proof of allotherstates or autonomouspolicy success.
- Saved raw50actionchunks/inputstates,events,commands/states,contactflags,FKtarget/actualpadmid,blockpositions,videos under `var/sim/wrist_parallel_trial_20261111/return_audit/`, defaultsubset below`default_layout/`. Some353chunks reserve upward movement for tail10steps; executed indicesoften5..43 or5..8 before replacement. This is a candidate replanning contribution, not established causal explanation of defaultloop. No motor/friction/offset changes made to conceal this.


## 2026-11-11 Return failure wrist × chunk factorial
- Artifacts: `var/sim/return_factorial_20261111/` (plan, runs, metrics, traces, event logs, four 50s videos, HTML).
- 865 Task2, one fixed easy-row layout, observe start, seed 1030 reset per condition, friction 0.5, identical servo settings. Old wrist offset -86.0288748 versus current -63.0288748 degrees.
- Old/latest: first placement 15.633s, 8 subsequent bilateral red relifts; new/latest: 11.167s, 4 relifts. Neither approached/lifted yellow by 50s.
- Old/full50: no qualifying target placement, red outside target (final y=-143.7mm). New/full50: first placement 12.133s, zero qualifying relifts, but continued hovering/manipulating around red, no return above 10cm or yellow transition. Zero relifts does not mean resolved task progression.
- Full50 verified 27 complete chunks each, indices 0..49. It requests only after exhaustion and executes all indices after a 4-step delay; cadence and stale-prefix handling differ from latest_only, so this is not an isolated tail-retention ablation.
- Both old and new offsets exhibit failure; neither wrist correction alone nor dropping chunk tails is established as sole cause. One layout/seed cannot estimate general success rate. Live viewer/config unchanged.


## 2026-11-11 Actual observation return probe
- Artifacts: `var/sim/real_return_probe_20261111/`: provenance, exact RGB, state/pred/GT NPZ, results, FK plot and HTML. No source or live settings modified.
- Pinned 865 Task2, original865 Task2 ep353 frames311/326/341/356 and ep372 frames339/354/369/384. FFmpeg libdav1d RGB at episode timestamp + frame/30, both cameras, exact observation.state. Seeds1030/1031/1032 reset for every sample. 24 predictions of50 actions.
- All24 end-command pad-midpoint FK elevations positive; endpoint jaw44.65..48.24(native units, open). First5-joint displacement direction cosine versus recorded commands0.9144..0.99975. At release, ep353 predicted rise43.1..69.5mm vs recorded91.1mm, ep37256.2..80.1 vs86.9mm.
- Heights are commanded FK using current approximate calibration, not measured travel or physics rollout. Diagnostic on potentially seen training data, not generalization or full task success. Actual observations elicit return commands; rendering/state/layout contribution to simulation failure remains unresolved.


## 2026-11-11 Return camera swap, fixed recorded state
- Artifacts `var/sim/return_camera_swap_20261111/`:96 predicted chunks, exact RGB inputs, provenance/layout assumptions, results/summary, comparison plots/HTML. No live settings or source changes.
- Pinned865 Task2; ep353 frames311/326/341/356, ep372339/354/369/384; seeds1030/1031/1032. Four camera combinations with identical native observation.state and noise. Baseline reproduction max difference 0.0mm.
- Mean predicted endpoint FK elevation: both real138.83mm, sim Top only125.34mm, sim wrist only55.61mm, both sim24.77mm. At release Top-only reduced rise54.0→6.2mm(ep353),67.1→5.6mm(ep372); both sim approximately-8.5mm. Wrist effect larger over later frames.
- This isolates input image replacement from native state but does NOT isolate camera geometry, object pose, texture or lighting. Red assumed target center yaw0 on ground; other blocks initial-image estimates. Mixed inputs may be cross-camera inconsistent. Height is command FK proxy, not physical travel or success. Two episodes only.


## 2026-11-11 Post-release wrist camera visual candidate
- Artifacts `var/sim/return_wrist_fit_20261111/`:fit/history, candidate scene/config, exact renders, overlays/interactive HTML,48 prediction NPZ and results. Current viewer unchanged.
- Camera-only coordinate search of equal red/purple mask IoU on ep353 f326/356. Holdout ep372 all4frames. Fixed approximate block poses and all robot/physics parameters. Candidate mount delta[-3,-2.5,-1]mm, local XYZ rotation[-4,8,5.5]deg, fovy44.013→39.513. Fit loss0.569→0.290; all8 frame image losses improve.
- Same8states ×3seeds ×2Top conditions: realTop/candidateWrist endpoint elevation83.01mm versus old55.61mm; simTop/candidateWrist37.09 versus24.77mm; actual-both baseline138.83mm. Command FK proxy only, not physical return success. Partial improvement, candidate not adopted.
- Block red assumed center/yaw0; camera fit may absorb layout errors, is not identified physical calibration. No policy scores used to select camera parameters. Need independently constrain placed-block pose and initial/reaching views before adoption.


## 2026-11-11 Placed-red pose fit with fixed cameras
- Artifacts `var/sim/return_block_pose_20261111/`: later original Top images420/450/480, red-fit/layouts, overlays,96 predictions and interactive HTML. Live viewer unchanged.
- Fit projected4x4x2cm cuboid silhouette to unobscured red in frame450. Fixed Top camera and z10.1mm; XY/yaw only. ep353 delta[-3.470,-4.117]mm,yaw-3.049deg; ep372[-4.685,-6.229]mm,yaw-12.453deg(mod90). Fit IoU.9569/.9645; validation420/480 approximately.954-.964. Conditional camera-derived estimates, not measured true positions.
- Reused fixed old/candidate wrist cameras,8 recorded release-window states and3seeds, actual/simTop. Corrected layout end-command FK elevation oldcam/realtop41.45mm (prior55.61),oldcam/simtop23.21(prior24.77),candidate/realtop77.18(prior83.01),candidate/simtop36.52(prior37.09). No improvement from correcting estimated red layout.
- Later static placed pose assumed for earlier release window; no contact/micro-motion reconstruction. All numbers command FK, not physical rollout. No calibration promotion or source modification.


## 2026-11-11 Camera translation versus wrist joint visual fit
- Artifacts `var/sim/return_pose_distance_20261111/`: fit parameters/metrics, exact rendered input images,48 prediction NPZ/results, interactive comparison HTML. Live simulator/source unchanged.
- Baseline prior wrist camera candidate + corrected placed-red layouts. Independent fits using ep353f326/356 only, validate ep372. Objective equal wrist red/purple IoU plus0.5Top robot IoU. Candidate1 camera body-local translation[.5,3.5,5]mm; candidate2 rendered wrist_flex+2,wrist_roll+4.5deg. Native policy state and output evaluation FK held fixed. No dynamics test.
- Mean red IoU baseline.635/camera.680/joints.729; gripper.692/.699/.697;Top.468/.468/.465. Camera-block center distance simulation-only106.3/112.2/102.7mm, no real depth measurement available.
- 8states×3seeds×2candidates: predicted end-chunk FK rise baseline36.52mm,camera42.45,joints6.31. Per episode camera74.3/10.6mm,joints11.8/.9mm. Better silhouette is not evidence of correct physical mapping or better policy. Neither candidate adopted.


## 2026-11-11 Photometric and wrist region interventions
- Artifacts `var/sim/return_color_probe_20261111/` and `regions/`:RGB transforms, exact transformed/composite images, masks,144 prediction NPZ/results, comparison HTML. No source/live settings/model changes.
- Baseline previous wrist candidate + fitted red pose,8recorded states×3seeds. Photometry: global per-camera per-channel affine mapping fit semantic color medians on ep353f326/f356 only. Geometry unchanged. Mean predicted endpoint FK rise baseline36.52mm,Top-only38.04,wrist-only46.69,both46.73.
- Separate region interventions from uncorrected baseline: fixed simTop; replace wrist real/sim union-red region, union-purple minusred, or complement. 5x5sigma1 boundary feather;no warp. Mean rise red55.45mm,gripper88.19,background37.77. Per-episode gripper122.1/54.3mm, both above baseline.
- Gripper-region input is a diagnostic lead, not unique causal identification: masks include nearby pixels, hybrid seams/camera inconsistency, simultaneous geometry/color/texture changes. Never treat composites as deployment solution. All metrics command FK, not rollout success.


## 2026-11-11 Gripper appearance/outline decomposition
- Artifacts `var/sim/return_gripper_components_20261111/`: masks,48 unique input images,144 prediction NPZ, method/results/summary and HTML. Same8native states×3seeds, fixed simTop, base earlier wrist-camera candidate + corrected red layout. Live settings/source unchanged.
- Prior union-gripper mask partitioned into real/sim overlap,sim-only,real-only. Additional flat-real-silhouette and sim-purple color-statistics candidates. Color statistics fit ep353f326/356 only; images generated before policy evaluation. 5x5sigma1 feather. Full control pixel-exact previous composite, prediction endpoint differences0mm.
- Mean endpoint FK elevation: overlap real texture93.12mm,sim-only removal16.55,real-only addition39.52,flat-real-outline14.19,sim-color-only51.99,full-control88.19; baseline36.52. Overlap per-episode125.4/60.9mm, both increase.
- Evidence prioritizes spatial appearance/shading/texture of gripper interior over these tested outline changes. Not unique cause identification: mask leakage/boundary/cross-camera hybrid issues; flat outline removes valid texture. Command FK only, no actual closed-loop success. Synthetic real-pixel transfer is diagnostic, not deployable simulator correction.


## 2026-11-11 Native MuJoCo gripper material/lighting candidates
- Artifacts `var/sim/return_render_material_20261111/`: image-fit history,brightness guard,3frozen XMLs,config override warning,verification,raw renders,72prediction NPZ/results,summary/HTML. No real-pixel texture/composites or runtime postprocessing. Live settings/source unchanged.
- Fixed earlier wrist camera candidate and fitted red layouts. Material applied to2finger visual meshes only; world/head lighting global. Shadows remain off. Image fitting on ep353f326/356; no policy-selected parameters. Initial gripper-only fitting overexposed paper; final lighting selected with extra paper/red color error objective. Final RGB[.215319,.134953,.468202],specular.07,shininess.10,head ambient.65/diffuse.25/specular.5,worlddiffuse.2/specular.5,dir[0,-.175,-1].
- Compared same8recorded states×3seeds:material-only end-command elevation36.28mm,light-only31.25,both32.42 versusbaseline36.52. No improvement; no adoption. Real surface spatial appearance still not reproduced, does not prove all lighting/material approaches ineffective or validate prior composite as causal calibration.
- Exact equality checked for body pos/quat/mass,jnt ranges,geom size/friction,actuator gain/bias,camera pos/quat/fovy. Closed-loop simulation success not tested. Config alone cannot reproduce these frozen XML overrides.


## 2026-11-11 Native surface UV appearance candidate
- Artifacts `var/sim/return_surface_texture_20261111/`: visual-only OBJ meshes, constant/fitted/UV textures, frozen XML, fit/verification/provenance, exact input renders,48prediction NPZ/results,summary and comparison HTML. Live configuration and policy weights unchanged.
- Planar UV maps; smooth quadratic logRGB gain fit on ep353f326/356 overlap. Six coefficients per channel, clamp gain .5..2. No real pixels copied. Moving jaw had no overlap samples and stays constant. Original OBJ without normals caused faceting; final shared vertices + explicit source STL per-face normals fixes it. Initial fit retained after normal fix; therefore approximate photometric fit, not measured albedo.
- Same8states×3seeds. Mean endpoint FK rise constant35.31mm, surface49.91mm (prior STL36.52mm). Per-episode and negative counts in summary.json. Color-overlap pixel error decreases across8frames; modest command change does not reproduce real-observation138.83mm reference or establish closed-loop recovery. No rollout or adoption.
- Body mass/inertia/pose,joint ranges,friction,actuator gains,camera arrays equal within1e-8; 50-command physical replay maximum qpos difference0. Visual-only geometry changed.


## 2026-11-11 Three appearance candidates with closed-loop verification
- User requested all3: current surface rollout, both-finger refinement, red appearance. Artifacts `var/sim/return_threeway_20261111/`: frozen candidate XML/textures/config, appearance fit and candidate selection,48new static prediction NPZ,8x20s videos/traces/events/call hashes,2 synchronized4-panel H264 videos,HTML and metric definitions. No live viewer or policy changes.
- Both-finger32x32 UV logRGB ratio bins, Gaussian sigma1.2, prior25/bin,gain .5..2, fit ep353f311/326/341/356 bothTop/Wrist. Fixed/moving finger223248/1585 overlapping pixel samples, not independent observations. Compared prior blends and orientation by ep353 image error only. Unique texture paths used after discovering cache reuse with overwrite-in-place; final image-selection results regenerated. No policy-based candidate selection. Red only materialRGB [.511937,.127818,.148508] from [.435217,.131538,.132558]; no edge/face geometry change.
- Independent constant/surface/gripper/red conditions: same865,Task2, initial native recorded state ep353f326 and ep372f354 plus fitted placed-block layouts. Thereafter physical closed-loop state/images only. Seed1030,600steps30Hz, latest_only50,remaining-threshold.2,assumedlatency120ms. No attachment,GT resets,or observation replacement.
- ep353 red clearance at3.90/2.20/3.07/2.93s respectively; maximumyellow center lift1.30/6.76/6.97/6.94cm; .5s sustained >2cm lift absent/9.20/9.37/10.80s. ep372 all fail clearance/yellow approach within20s. Red-near closing-cycle proxy1/2/2/1, not verified regrasp counts. Videos checked at0/5/10/15/19s; full20s preserved. Two initial scenes, one seed each, no success-rate/generalization claim.
- Static end-command FK rise35.31/49.91/36.47/37.56mm; detailed appearance improved pixel matching but did not improve this command metric over prior surface. Heldout372 image overlap errors purple25.15->16.96,red16.87->15.32 acrossTop/Wrist. Static mean is not closed-loop performance.
- Physics/camera equality: body pose/mass/inertia,joint ranges,geom sizes/friction,pair friction,actuator gain/bias,camera pose/FOV all unchanged. Prior surface50-command replay verified zeroqpos difference. All8traces600steps,HTML local links exist,comparison videos20s verified. No candidate promoted.


## 2026-11-12 Reverse region interventions on failing ep372
- User authorized actual-image baseline -> individual simulated-region replacement. Artifacts `var/sim/return_reverse_regions_20261112/`: masks,exact input PNGs,120prediction NPZ,results/summary/provenance,interactive HTML. Same pinned865 Task2, four recorded states339/354/369/384,seeds1030/1031/1032. Camera candidate + corrected placed-red layout reproduces prior sim renders pixel-exact. Actual-input control repeats earlier predicted actions exactly(maxdifference0). No live settings changed.
- RealTop held fixed except explicitTop controls. Prior mutually-exclusive red/purple/background union masks reused, feather5x5sigma1. Moving finger has0visible sim pixels; actual image has no separately visible jaw and moving intervention is byte-identical, therefore not inferential evidence. Fixed finger covers visible union-purple. Interior controls use real/sim color intersection eroded17x17; unequal mask areas and seam effects limit geometric inference.
- Mean predicted endpoint FK rise(cm): real14.10,fixed-region9.89,fixed-interior13.37,red-region10.47,background13.74,wristwhole5.66,bothwhole1.02. Finalframe384: actual15.45,red-region1.84,red-interior15.35,fixed+red-1.53. These favor investigating outline/occlusion/relative geometry rather than texture-only, but do not uniquely identify physical calibration errors. See summary.json for all10conditions.
- Prior texture transplant on simulated baseline and current reverse intervention are not equivalent; nonlinear dependence on remaining actual/sim pixels. No rollout here; rise is static50th-command FK, not actual executed distance, return success or generalization. Fixed-block pose assumption/camera geometry and hybrid boundary artifacts remain confounds.


## 2026-11-12 Joint camera/red-layout silhouette fit for ep372
- User authorized matching wrist finger/block gap, apparent angle/size/occlusion. Artifacts `var/sim/return_relative_geometry_20261112/`: frozen XML/config/layout,fit/history,exact rendered inputs,metrics,24static predictions,baseline/fitted20s physical rollouts with traces/events/call hashes,H264 videos,interactive opacity overlayHTML. Live viewer unchanged.
- Fit ep372339/354, validate369/384; same-episode diagnostic, not generalization. Powell bounded image-only minimization (wristred/purple+Topred IoU mean with weak regularization), 160x120 fit;640x480 validation. Block dimensions,height,physics/joint transforms fixed. Camera local delta[6.173,9.901,6.624]mm, local rotvec[-1.575,-.008,-8.448]deg,FOVdelta-3.117deg;redworldXY[1.960,-.391]mm,yaw+.457deg. Camera y nearbound; nonunique calibration.
- Held frames fullresolution IoU wristred.638->.755,wristpurple.716->.762,Topred.491->.503. Remaining silhouette mismatch visible. Saved config alone does not reconstruct XML override.
- Static4frames x2Top conditions x3seeds=24new predictions. SimTop average endpointFK baseline1.025cm, candidate1.335cm approximately; exactsummary authoritative. Both20s runs same865Task2,seed1030,start372354,latest50remainingthreshold.2,assumedlatency120ms. All feedback fromphysics. No source changes or adoption. Both runs fail clearance/next-block approach in20s. Actual maximumTCP rise1.392cm baseline versus.426cm fitted; no improvement.
- Verified bodyposes,masses,inertias,joint ranges,geom sizes/friction,pair friction,actuator gains/bias exact unchanged. Block initialization and wrist camera changed explicitly.


## 2026-11-12 Wrist joint offsets + camera candidate
- User requested further adjustment. `var/sim/return_wrist_jointfit_20261112/`: fit/history,frozenXML/config/layout,8rendered states,24staticpredictionNPZ,20s ep372/353 rollouts,40s previous/new ep372 matched runs,traces/events,H264videos,opacity overlayHTML. No live promotion.
- Image-only Powell fit ep372339/354,validation369/384,3maskIoUs and upperpurple-tip penalty. Relative to priorcamera candidate cameraXYZ[-.641,5.712,-1.184]mm,rotvec[2.081,-1.829,6.536]deg,FOVdelta-.704deg; wristflexoffset+4.579,rolloffset-7.510deg. Final offsets[1.2128,9.0964,-2.2391,5.3315,-70.5387]. Same forward/inverse mapping used in actual rollout; native reset roundtrip <1e-4. Optimization ended at5iterationlimit; candidate not physicalcalibration.
- Validation IoU wristpurple.762->.885,red.755->.714,Toprobot.479->.470. Silhouette tradeoff remains. Body/mass/inertia,jointlimits,geomsize/friction,pairfriction,actuator gains unchanged. Static prediction FK held at originalmapping forcomparison; physicalrollout usesnewmapping.
- New20s ep372 maxTCP rise7.322cm but no clearance/yellowapproach;353clearance1.53s,yellowmaxlift5.71cm. Extended previous/new both40s start372354seed1030,latest50remaining.2latency120ms. Previousfirst20srepeats exactly. Exact40s outcomes in summary40.json.


### 2026-11-12 camera housing visual-only hypothesis
User requested camera/bracket visual addition. Frozen candidate var/sim/camera_housing_20261112/scene.xml adds approximate 40x26x16mm black housing, bracket and cable segments to gripper with zero mass/contact. Mount is image-inspired, not measured, and does not coincide with previously image-fitted optical camera origin; cannot claim faithful hardware reconstruction. Existing optical camera and physical settings unchanged. Eight recorded states have identical wrist pixels; 50 identical commands yield qpos maxdiff0. Existing body masses/inertias match by name. 865 Task2 ep372 f354 seed1030 latest_only50 remaining0.2 120ms40s: no yellow pickup, max TCP rise4.84cm vs prior7.32cm. Single layout/seed exploratory test fails to resolve return loop, does not rule out true hardware appearance influence. comparison.jpg, index.html and browser.mp4 available. Canonical/live simulator unchanged.


### 2026-11-12 recorded grasp-to-release replay audit
Artifacts var/sim/recorded_transport_audit_20261112/. Two original865 Task2 episodes353/372 first421frames. Frozen return_wrist_jointfit_20261112 XML/config, WITHOUT new camera housing. Initial blocks from top_browser_alignment_20261105 image-derived layouts. No policy. Real state[t] forced into static robot vs action[t] advances continuous simulation to t+1; actual videos extracted by episode metadata offset FFmpeg libdav1d. No dynamic resets/welds. Static blocks remain INITIAL, so static images only validate robot silhouette, not block placement. Dynamic353 lifts red to14.42cm center height and reaches target vicinity;372 red maxcenter1.163cm (initial1.01cm), never grasps. Recorded gripper mean21.39 vs sim0.52 native0-100 in372frames150:210, versus35321.62/22.57. First5joint transport/descent MAEs mostly below1.1deg; FK pad-midpoint discrepancies descent mean5.28/5.42mm, NOT measured physical TCP errors and sensitive to jaw opening. Same-state images still differ; cannot distinguish camera extrinsics, joint mapping, mesh geometry by image alone. One-frame temporal sensitivity saved. Automatic red centroid invalid under occlusion/background so excluded from conclusions. Browser videos and opacity overlay provided. Canonical/live config untouched.


### 2026-11-12 grasp mismatch correction candidate
var/sim/grasp_alignment_20261112/. Fixed optical cameras/physics; ep372 redXY/yaw bounded image fit using Top frame0 and Wrist105/120, validation135. Delta[-10.8738,-3.8633]mm yaw+5.2439deg; Top IoU.666->.858, wrist120.305->.498; image fit not groundtruth. Block-only still fails. Reverting recent wrist_flex+4.579deg with corrected block restores372 lift14.87cm; reverting onlyroll fails. Reverting flex with oldblock fails; fully revertingflex breaks353. Shared flexoffset sweep1.75/2.75 both replay353/372 carry and release to target;3.75/4.75 drop372 nearpickup. Selected provisional2.75deg vs prior5.3315, same for bothepisodes, existing353layout unchanged. Redmaxheight14.46/14.59cm; finalcenters353[.26042,-.01639,.00994],372[.26760,-.02032,.00994]. Confirmed by videos. Candidate_config/scene/layouts preserved; live/canonical not changed. No policy rollout or othercolor/generalization claim. This is simulation calibration on tested demonstrations, not model improvement.


### 2026-11-12 shared flex2.75 cross-check: NOT adopted
var/sim/grasp_crosscheck_20261112/: full recorded-action replay ep0/20/48Task1 and400Task2,5colors each, same image-derived initial blocks for both arms; only offset5.3315->2.75. No per-episode refit. Stablelift criterion centerZ>.04m and bothpadcontact10consecutive30Hzframes. Counts before->after ep0 4->3,ep20 4->4,ep48 3->2,ep400 5->5,total16/20->14/20. Regressed ep0red andep48wood. Target-center proxy45frames after opening10/20->8/20, not slot accuracy orstack success. Full videos leftbefore/rightafter retained. Same source dataset, not externaldataset; these episodes used in historicalcalibration so not cleanheldout. Shared candidate NOT adopted, canonical unchanged. Prior2episode improvement does not generalize.


### 2026-11-12 coordinate-source separation audit
Artifacts var/sim/coordinate_audit_20261112/. Current frozen return_wrist_jointfit used; no camera/kinematics default changed. Top known20x10cm inner target corners extracted from6frame0 images: per-episode mean1.84..2.73px. Plane-local image consistency only, not full3D intrinsics proof.36recorded poses compared5historic flex/roll settings with cameras fixed, no grasp-fitting. Narrow originalproject hue mask used for final robot_narrow_hue_iou; earlier broad-mask boundary metrics in robot_outline files are exploratory/unreliable and NOT conclusion evidence. Large visual mismatch remains, camera-only rollback helps some initial frames but worsens others; no unique joint calibration identified. Block initial stored bbox center was projected as20.1mm top-plane point though bbox includes sides. New independent projection of40x40x20mm cube silhouette to fixed Top changes29reviewed blockXY median7.51mm(range2.32..12.35),IoU.712->.892. ep48wood mask includesbackground, excluded and originalpose retained. Pixel fit not measuredphysicaltruth. Continuous action replays at unchangedflex5.3315: other4epstablelift0:4->3,20:4->4,48:3->5,400:5->5,total16->17/20.353/372 red still fail underblockonly. Thus positionapproximation contributes but is not entire cause. Videos0/48 and36pose browser comparisons saved. No newpolicy inference, no live/canonical changes.


### 2026-11-12 wrist camera orientation-only isolation: NOT adopted
User suspected wrist camera angle. Artifacts `var/sim/wrist_angle_only_20261112/`: frozen XML/config, fit/summary/verification JSON, 36 initial/pregrasp and8release rendered comparisons, opacity HTML and compact comparison JPGs. Baseline return_wrist_jointfit_20261112, no live/canonical changes. Fit ONLY camera quaternion, local right-multiplied rotvec[10.67173,-3.80031,-2.47254]deg; camera translation,FOV35.6927,joint mapping,block layouts fixed. Fit3initial episodes0/20/353 using3visible known target inner corners each; corner vertices manually selected from visually inspected V>85 contours. ep20 lower-right partly occluded, approximate landmark. Check48/372/400, historically used in calibration, not unseen data. Six initial corner mean166.84->48.91px; checks171.22->50.24px. However fixed finger moves markedly downward and visually worsens across initial/pregrasp/release. Not adopted: camera rotation alone cannot simultaneously align selected background corners and fingers under current fixed assumptions. Does NOT uniquely attribute remaining errors to camera translation,FOV,joints or CAD; no model inference or closed-loop improvement claim. Postgrasp static renders retain initial blocks, so compare robot/background ONLY. Verified physical model arrays unchanged, Top pixels maxdiff0 and50samecommands qposdiff0. Earlier narrow-hue silhouette metrics exclude much of blue-tinted real fingers, so these are not used for this conclusion; images inspected directly. Full settings/landmarks/provenance in fit.json, candidate XML authoritative for camera.


### 2026-11-12 wrist camera position/rotation/FOV fit with fixed joints
User authorized camera position/rotation/FOV calibration after orientation-only trial. Artifacts `var/sim/wrist_pose_fov_20261112/`, final candidate `multiview/{scene.xml,config.json,fit.json,summary.json,verification.json}` and 44-scene opacity HTML. No live/canonical changes. Frozen baseline return_wrist_jointfit_20261112; all joint offsets, physics and initial blocks fixed. Camera metadata in candidate config synchronized with actual XML, unlike historical base metadata.
Initial-only fits retained under root and refined: fit ep0/20/353 target3inner corners plus manually traced fixed-finger outline, checked48/372/400. Full-outline refined candidate initialcorner166.84->21.58px but releasevisibleedge10.00->15.52px. Thus not selected. Earlier V-only release detector confused dark redblock face at372339; invalid exploratory metrics archived separately. Final detector V<60 andB>=.9R, x360..620,y300..469,8pixelrun,robustline,inliers<4px,atleast25columns,abs(slope)<.2; images visually reviewed.
Final multiview fit uses same3initial episodes plus353311/356 target-edge correspondences. Powell successful termination; ONLY camera7parameters. Delta localposition[-.95796,-13.14144,12.23439]mm; local right-multiplied rotvec[11.33299,-4.01296,-1.90254]deg; FOV35.69273->45.16419deg. Parameters are visual-fit candidate, not independently measured camera metrology. Fixed-finger manual polygons/threshold-picked targetcorners approximate; annotations saved. Bounds not reached. Fit does not use policy outcome or adjust block positions.
Initial6cornermean166.84->22.84px; check3initial171.22->23.85px. Visible releaseedge8mean10.00->4.32px; 6checkframes7.14->4.96px. Different initialcorner vsreleasepoint-line measures must not be conflated. Initial fixed-finger full640maskIoU improves ep0/20/48/400 but worsens353 .9062->.8463 and372 .9073->.8518. Several early372releaseedge errors also worsen, though finalframe improves. Therefore not universal correction; no physical calibration or closed-loop success claim. Check data reused historically and inspected during diagnosis, not clean heldout.
36initial/pregrasp +8release poses rendered. Later static blocks stay initial; compare robot/background only, never block transport or success. Exact unchanged bodyposes/masses/inertias,jointlimits,geomposes/sizes/friction,pairfriction,actuatorparams verified; Top pixels identical and50samecommands qpos maxdiff0. No model inference this task. Final candidate preserved for review, live unchanged. Comparison HTML asset references220/220 exist.


### 2026-11-12 camera candidate closed-loop performance check: partial benefit, NOT promoted
User requested actual policy performance confirmation. Artifacts `var/sim/wrist_camera_performance_20261112/`: provenance/model/source hashes,12complete40s H264 videos,6full paired40s videos with HTML selector,perstep trace/qpos,all prediction chunks/requeststates/input hashes,queueevents,result summaries and posthoc contact review. Baseline return_wrist_jointfit_20261112 vs camera-only wrist_pose_fov_20261112/multiview; live/canonical unchanged. GPU3090 accessible outside sandbox, no driver changes. Same pinned865Task2, seeds1030/1031/1032 each, ep372state354 and353state326, same original post-release layouts. Starts AFTER red release, opengripper and red on target; not initial grasp/full5block evaluation. Each later observation rendered from evolving physics; no pose resets or recorded video feedback during rollout. 50actions latest_only, remainingthreshold.2, simulatedlumpedlatency120ms. No actualnetwork/hardware. Total12runs≈444wallseconds.
Pair checks all6: initialqpos/native state andfirstTop hash equal; onlyfirstWrist hash differs. Baseline372seed1030 full1200stepstate/command/TCP exactly reproduces savedjointfit_40s trace(maxdiff0). New TCP rise metric references pre-step initialTCP; old summary used slightly different origin, accounting7.32vs7.23cm.
Results: bothconditions clearance/yellowapproach/stableyellowlift3/6, all successeslayout353; layout372 all3fail both. 353yellowstablelift times before[12.0,13.9,9.5667]s,after[8.8667,9.4667,8.3]s;mean11.8222->8.8778s. Clearance mean1.4667->1.9667s (slower despite faster subsequentpickup). 372maxTCPrise mean7.4408->.8033cm, noyellowapproach. Hence not global improvement or resolution of originalstuckcase.
Prespecified liftcriterion yellowcenterZ>.04m andbothpadcontacts10consecutiveframes. Initialstackproxy locationheight/lowmovement/nopadcontact150frames flaggedafter353seed1031 at26.5667s. Additional contact validation reconstructed savedqpos/mj_forward, required red-yellowcontact and NOanyrobot-yellowcontact(dist<=.5mm), retained5.233s stableinterval. However robot recontacts yellow afterward; finalframeyellow hasbothpadsandredcontact. Thus temporary2blockstableplacement0/6->1/6, end-of-run unassistedstableplacement0/6both. Not fulltask success; no proof of sustained next-block progression. Other353episodes underbothsettings eventually remain at/drop/misplaceyellow. Videos visuallyreviewed representative timelines.
Only visual camera candidate evaluated; no policy retraining, physics/controlparameter changes or live promotion. Fasterpickup in3repeats andone transientstack are limited gains inone layout; anotherlayout worsens return motion. Fullpairedvideo durationsverified40.0s. Evaluation skill used as comparison/report guidance; hardwarelauncher/officialtime-limit tests not applicable to targeted simulator diagnostic.

## 2026-11-12 — Per-episode wrist-camera fitting and controlled 865 return comparison

User authorized separate wrist-camera calibration for historical episodes353/372 and a same-model/physics comparison of return from red release to yellow pickup. Applied the evaluate-experiment workflow as a targeted offline simulation diagnostic; no physical robot, official full-task success claim, retraining, or live/default scene mutation. `active.env` absent; pinned865 snapshot and explicit previous simulated runtime retained.

Artifacts: `var/sim/wrist_per_episode_20261112/` (`index.html`, 6complete paired40s videos, 20static real/sim overlay scenes, visual_metrics.json, full_resolution_finger_metrics.json, results.json, summary.json, provenance.json, baseline_reproduction.json, artifact_verification.json). Frozen baseline `return_wrist_jointfit_20261112`; previous pooled-camera comparison `wrist_camera_performance_20261112` retained as a historical third condition. Final fits are ep353/config.json+scene.xml and ep372/config.json+scene.xml; do not rebuild from config alone because baseline XML contains frozen actuator overrides.

Camera-only seven-parameter position/local-rotation/FOV fitting: initial target3corners + fixed-finger manual silhouette + target-edge correspondences at release311/356 for353 and339/384 for372. Release326/341 and354/369 checked separately; five pregrasp views per episode reviewed without fitting block pose. Historical frames have been reused before, NOT clean unseen validation. One camera per episode stays fixed throughout execution. Fixed-finger image-overlap guard was chosen before final rollouts to reject a camera candidate with large non-real housing intrusion; 160x120 objective penalty100*max(.90-IoU,0), retained candidate by image loss only. Seven parameters are still confounded with uncertain physical calibration; these fits do NOT prove historical camera mount movement. Initial blocks in pregrasp static images stay at initial positions, so those images are not evidence of transported-object accuracy.

Unconstrained fitting artifacts retained in `wrist_per_episode_20261112_unconstrained` and marked EXCLUDED. An erroneous overlapping fit job overwrote interim files; interrupted GPU run and all overlapping outputs archived in `wrist_per_episode_20261112_mixed_discarded` with EXCLUDED.json. Both fit processes were confirmed finished before a fresh guarded fit; final GPU runs assert hashes of all baseline/candidate XML/config files before every run. Only the fresh12 completed trials contribute to this report.

Final initial target mean point error: baseline353142.46px/372181.32px; pooled39.79/38.72; separate8.39/19.67. Release-edge mean distances baseline11.30/8.70px; pooled2.50/6.14; separate2.21/3.68. Full640x480 fixed-finger IoU baseline.9062/.9073; pooled.8463/.8518; separate.9004/.8970. These image-fit metrics are not millimetre geometry accuracy. Compiled body/joint/geom/contact/actuator arrays identical, Top pixels identical at same state, and50same-command physics steps qpos maxdifference0.

Final experiment: pinned865eb236b515e2cc0e1e8d479d455aa733ec9eaaca9, exactTask2 prompt, ep353frame326 andep372frame354 post-red-release initial states/layouts, seeds1030/1031/1032, before/separate12runs×40s(1200steps30Hz). Native50-action chunks/latest_only, remaining threshold.2, assumed lumped120ms response quantized4steps. Continuous simulated state/image feedback, no real-video substitution, no camera adjustment during execution. First paired states/Top hashes match, Wrist differs. All six baseline reruns reproduce previous saved trajectories EXACTLY (state/command/TCP maxdifference0). GPU runs finish successfully; all six paired videos verified40s.

Results353: clearance3/3 both; yellow bilateral-pad-contact+centerZ>4cm sustained10frames3/3 both, mean time11.822s->10.711s. Prior pooled camera mean8.878s, so per-episode calibration is slower than that comparator. New yellow lift times[9.533,11.3,11.3]s. No new unsupported red-yellow two-block stack held5s. Visual review shows early yellow loss in1030/1031 and unstable target interaction in1032.

Results372: clearance0/3->3/3; yellow lift0/3->2/3, successful times9.633/9.8s (mean9.717); seed1031 clears red but does not reach yellow pickup. Prior pooled camera0/3for both clearance and yellowlift. Mean maxTCP rise7.441cm(before),.803cm(pooled),14.602cm(separate). New stable two-block stacking0/3. Thus new per-episode camera recipe remedies the tested red-retreat failure in372 and improves next-block reach in2seeds, but does not establish successful stacking or full-task improvement. Across both scenes new yellowlift5/6vsbaseline3/6, unsupported two-block5s0/6both; previous pooled had1/6transient5.23s stack then robot recontact, not full-task success. No run ends with a stable unsupported stack. Keep final candidates separate from default/live configuration.

### Follow-up correction — physical placement versus alignment-gated stacking
User asked whether all stacking failed and whether placement itself works. Reinspection of saved trajectories found an important reporting distinction: original `yellow_stack_5s` includes centerXY<=2cm, which was omitted in the short final answer/HTML table label. New353seed1032 DOES place yellow on red with no robot contact for13.97s (19.57–33.50s), yellow lowest CAD corner>5mm above table and per-frame motion<1mm. Its centerXY separation2.415cm fails the preset alignment criterion. Robot later recontacts and disrupts the stack; yellow ends outside target. Thus “0/6aligned5s” must NOT be described as no physical5s support or no successful release. Updated HTML label/notice, stored placement_support_followup.json. This is a posthoc physical-support diagnostic, not retroactive replacement of the original criterion or a full five-block success claim. Of the six new runs, three lose yellow before target(3531030/1031,3721030), one never picks yellow(3721031), one achieves the above offset temporary stack(3531032), one transports yellow to target but ends with yellow outside the target(3721032). Earlier wording that all stable two-block stacking failed was too broad and is superseded by this distinction. Baseline/pooled physical-support-without-alignment counts have not been recomputed in this follow-up, so do not compare the new1/6physical-support count to their original alignment-gated counts.

### 2026-11-12 — Full five-block attempts from initial state, two300s runs
User asked whether any full five-block stacking attempt succeeds. Searched existing audits: no verified native865 complete5stack success found; previous recorded-action replays and post-red-release40s diagnostics must not be counted as full policy successes. Then ran fresh initial-frame0 episodes353/372 with image-inferred original5block layouts, recordedinitial observation.state, seed1032, same865checkpoint, exactTask2prompt, latest_only50chunk, remainingthreshold.2, assumed120ms delivery. Per-episode calibrated cameras frozen from wrist_per_episode_20261112; original XML physics/actuators retained, no live/default mutations. No preplaced red, no intervening resets, teleports, injected actions, or real-video observations. Each run9000steps30Hz=300s, whole H264video300.000s/3000frames verified. Total GPU runner wall529.75s plus startup. Artifacts `var/sim/five_stack_from_initial_20261112/`: protocol/model/filehashes, results, verification, index.html, perrun trace/qpos/chunks/requeststates/contactmatrices/events/inputhashes/fullvideo/reviewimages.
Success criterion removes old2cmXYgate: ascending contact chain of5distinct blocks, groundedroot center inside target, upperblocks not grounded, no robotcontact with anychainblock; samechain held150frames with eachblock movement<1mm/frame andangularspeed<.3rad/s. Contacttolerance.5mm, neighborcenterZrise>=1cm. No5stackor2stackcontactchain occurred in either run, so thresholdfinepoints do not alter outcome. No general success-rate inference from these two diagnostics.
353: red bilateral-pad stablelift5.3s, yellow20.9s, wood44.8s; no green/bluepickup. Red placed inside target, yellow placed adjacent on table rather than on red; wood turned upright on edge near targetboundary. At30s yellow/redcenters separated4.19cm andbothcenterZ~1cm; video confirms side-by-side. Final red[.263995,.035619,.009931],yellow[.279686,-.002697,.009954],wood[.218179,.076081,.019939]. Nativepolicy305calls. 372:redlift8.0s andplacedinside target, no othercolorpickup, repeatedly remainsnearred; other4blockpositions unchanged,354calls. Finalred[.285971,-.004430,.009939]. Both maxsupportedheight1; five-blocksuccess0/2. Visual timelines reviewed at13/30/46/60/120/299s for353 and10/20/30/60/120/299s for372. This initial-state failure does not invalidate prior post-release3531032 transientoffset2stack(~14s), because start state/layout/noise sequence differs.

### 2026-11-12 — Diagnose why initial-state372 does not transition to yellow
Read-only analysis of full300s traces under so101-diagnose-runtime. No configuration changes, new inference, or physics rollout. Artifacts appended in five_stack_from_initial_20261112: transition_diagnosis.json and queue_consumption_diagnosis.json. The latter reconstructs every executed command from receive-event stamps/chunks with exact maxerror0 for both episodes.
372 at15–40s has27new predictions and27distinct wrist-inputhashes, zeroheldcontrolsteps andzeroactuator-range-clipped rawcommands. First5joint command/state absolute medians[.346,.997,.843,2.129,.552]deg, p95all<=3.027deg; gripper nativeunits treated separately. Actual TCP XYZrange[.627,.748,.402]cm. Rawwholechunk shoulderpan only[-6.196,-3.345]deg, unlike353[-48.744,90.453]deg in sameclockwindow with actualtransition/yellowpickup. Thus no large yellowward pan hidden solely by commanddelivery/motorfailure; not proof motors/camera calibration perfect.
372 predicted40th-action staticFK TCP verticaldelta relative requeststate median+.329cm, max+.764cm;50th median+1.313cm,max+3.890cm. During15–40s no50thactions executed, onlyone45th andno46–50th. 60–300s285predictions, unique285wristframes, onlyoneheldtick, zero rawcommandclipping; onlyone50thaction executed. This supports testing whether repeated replanning truncates useful late upward motion, NOT established cause:353also drops tails yet transitions, FK target is not dynamically reachabletrajectory proof, and actual372predictedtail still lacks largepan. Recommend fixedfailedsnapshot sameinput/model/seed comparecurrentlatest_only vscomplete50actionconsumption before furthercamera/physics changes; ifnoescape, separatevisual/state mismatch using matched real-observation versus simulated-observation inference. Domain-shift/stage-recognition remains hypothesis, not verified internal model intent.

### 2026-11-12 — Task1 same-initial-scene placement/slot check
User requested Task1 to inspect per-color placement, hypothesizing inaccurate central transport causes Task2 transition failure. Applied evaluate-experiment skill; actual graduation-requirements precedence: teamfixedslots are not officialTask1requirement. No live/default/physics changes. Fresh865Task1 two180s runs ep353/372 seed1032 with exactly sameframe0 states/layouts, per-episode wristcamera, actuator/contact setup and latest_only50/.2remaining/120ms assumption as precedingTask2full300s. Changed taskprompt andtime limit only. Initialqpos andfirstobservedstate/Top+Wristhashes exactlyequal vsTask2. Both finish5400physics-control steps,180.000s videos. Wall178.72+174.20s excluding modelstartup. Nativeprediction233/220calls.
Artifacts var/sim/task1_initial_20261112/:protocol,results,slot_definition,slot_results,verification,index.html,task2_red_release_reference,actualTask1finalreferenceimages/provenance;perrunfullvideo,trace/qpos/chunks/requeststates/inputhashes/events,finalTop/Wrist,slotsoverlay,topdownfootprintplot,timeline review. Graphics added only afterrollout, notpolicyinputs. No sourcecode changed; temporary runners/report under/tmp.
Slot evidence: actual verifier config labels blue,green,wood,yellow,red combined with two_rows_3_2 code gives Topupperblue/green; lowerwood/yellow/red. Codecomments wrongly swapgreen/wood, ignored. Independently visuallyconfirmed against originalCleanTask1ep0/1/2finalframes, copiedfrommasked755dataset's preservedoriginalepisodes; timestamp/video paths recorded. Slotcells use currenttargetinnerrectangle x[.219635287782,.319635287782],y[-.105268642602,.094731357398], upperhalfx<.269635 andtwocolumns;lowerhalfthreecolumns. Cellcenter distance is geometricdiagnostic, not truehuman-demonstration endpoint. Entirefootprint computed from8corners oforiented4x4x2cm box. Stableplacementdiagnostic groundcontact,noanyrobotcontact,movement<1mm/framefor30frames; noofficialsuccessclaim. Initial unpickedblock distances are notplacement errors and excluded from displayederror scoring.
353:redlift5.133s, firststableplace10.4s xyz[.2745,.0404,.00994],centerinsideownredcell,flat andentiretargetincluded,2.91cmfromgeometriccellcenter. Yellowlift16.8s,place21.1s xyz[.3170,-.0087,.00994],centerinsideyellowcell butfrontfootprint1.78cm outsidewhiteinnerrectangle. Thenno wood/green/bluepickup ormovement. Robotlaterdisturbsred:finalred[.276428,.046770,.019939],uprightonitsedge yetfullyinsidetarget;finalyellow[.316636,.007163,.009939],1.75cmfrontoverhang. Geometriccellcenters distancesfinalred2.34cm/yellow2.53cm; bothcentersinsidecells isNOTpreciseplacementcompletion.
372:redlift7.533s,place12.3s xyz[.2962,.0222,.00994],flat/entiretargetinside butcenterin yellowcell,3.92cmfromredcellcenter; neverthelessprogressesandliftsyellow21.1s. Yellowplace25.067s xyz[.3128,-.0322,.00994],centeryellowcell,frontoverhang1.46cm. No wood/green/bluepickup ormovement. Laterredmovesinto uppergreenregion:final[.265350,.029833,.009939],4.31cmfromredcellcenter. Finalyellow[.306148,.007471,.009939],0.67cmfrontoverhang,1.72cmfromyellowcellcenter. No finalrobotcontactonanyblock. Visualtimelines10/20/30/60/120/179s corroborate placementandpersistenthover/interactionnearcompletedcolors. Thus0/2full5blockcompletions; not all slots properly placed. Task1red-to-yellow2/2vspriorTask21/2 in these pairedinitialconditions, butTask1thenstuckatyellowboth. Incorrectslotplacement alone insufficient to explainstuckbehavior (372misplacesredyettransitions). Doesnotruleoutvisual/poseendpointdistribution effects.
PriorTask2firstredstableplacement center-offset fromgeometricrectanglecenter1.10cm353/1.64cm372, savedasreference, notsuccessfulhovercriterion orvalidatedrealgoalmetrology. User's central-transport hypothesis remains unresolved; Task1 results do not establishcausality. No forcedreturnorretrainingperformed.

### Task1 transition follow-up diagnosis
User asked why placement and next-block transitions both fail. Saved task1_initial_20261112/transition_diagnosis.json from existing logs only. Afteryellowplacement at25–60s:35344predictions/44distinctwristframes,37240/40; first5command/state medianabs errors353[.538,1.217,1.309,1.708,.436]deg,372[.914,1.222,1.523,1.385,.474]deg. Rawwholechunk pan ranges353[-7.731,-1.172],372[-7.192,1.895]deg, with executedranges[-5.928,-2.118]/[-5.281,1.671]. Contact with yellow on46.3%/52.7%frames; red88.9%/22.0%, so actual reinteraction rather than a stopped inference loop. Grippertrackingp95~20/16.6nativeunits can arise from objectblockedclosure and is not interpreted as arm-wide stalledmotors. At60–180s eachstill156/147predictionsanddistinctimages. These establish persistent local predictedactions/recontact, not underlyingrootcause among visualdistribution, posegeometry, actualcontact or chunkreplacement. Runtime has fixed fullTask1instruction, no external color-completion/state-machine advancement; internal model semantic recognition not directly observed. No claimthat everypacket iscorrectorphysicalcalibrationperfect. Suggested nextcausal diagnostic: fixedpostreleasefailurestate, changeonlyyellowblockposition tovalidslot andrerun; optionalseparatearm-withdrawalconditiontoisolateeffectofpose. Suchmanualstateinterventionswouldnotcountasautonomoussuccess. No such interventions executed this turn.

## 2026-11-12 — Paired real/sim image substitution at recorded Task2 return states
User authorized diagnosing why real placement-to-observe transitions work but simulated ones fail. Artifacts: var/sim/return_image_swap_20261112/{index.html,provenance.json,results.json,summary.json,per_scene.json,verification.json}; runners /tmp/so101_return_image_swap{,_report}.py. Pinned865 checkpoint unchanged, Task2 exact instruction, recorded native states at353[311,326,341,356] /372[339,354,369,384], seeds1030/1031/1032, fourconditions RR(realTop/realWrist),SS(simTop/simWrist),RS(realTop/simWrist),SR(simTop/realWrist):96predictions. Current frozen per-episode camera XML/config from wrist_per_episode_20261112/ep353,ep372; same joint/physics calibration; post-release layouts from return_wrist_jointfit_20261112/layouts.json (red at reconstructed placed position). No initial-layout substitution, dynamic stepping, model retraining or live/default changes. Saved all input images, states/GT/prediction chunks/FK, hashes, paired checks and transparency-overlay HTML. Layout remains estimated, not calibrated true3D. Visual review still shows wrist object/finger silhouette, apparent size, colors/background discrepancies; no identification of angle alone.
Verification: selected8states and50action windows equal original865_original_task2_data_20261017 parquet exactly; all24real/real predictions reproduce previous real_return_probe_20261111 predictions exactly; paired native states, seeds and generator reset match; same-camera hashes verified; frozenfiles unchanged. FK uses mean pad centers and current MotorUnits; all conditions and GT share conversion. FK height is commanded geometry, NOT executed physical displacement, success rate or observe-pose completion. 40th action~1.33s/50th~1.67s; not assertions all future commands executed under async replacement. Mixed camera combinations can be OOD; these historical scenes were reused in camera fitting and may be training data, not unseen evaluation.
Overall mean40th commanded rise(cm): GT11.334/RR11.361/SS5.787/RS6.732/SR10.981. 50thRR13.36/SS6.32/RS8.82/SR11.97. First5joint full50command MAE(deg)RR1.36/SS7.45/RS6.21/SR2.49. Endpoint first5joint direction cosineRR~1.000/SS.382/RS.793/SR.532; wrist restores upward magnitude and reduces action error, not all direction components. Per-scene exceptions retained:372frame354SS13.14cm vsRR11.92 (sim not always weaker);372frame384RR14.93/SS-.74/RS-1.42/SR14.87 vsGT15.08. Thus image-domain substitution alone materially changes return commands in these fixed Task2states, wrist substitution strongest for rise and action MAE. Doesnot establish wrist-only rootcause of full closed-loop stalls, Task1yellow failure, exact camera extrinsics or physical success. No model limitation or automatic-return FSM absence asserted as unique cause.

## 2026-11-12 — Initial wrist image comparison, no calibration changes
User requested actual-vs-simulation starting-view differences after image-swap diagnosis. Freshly rendered same recorded frame0 observation.state and initial reconstructed block layouts for353/372 with latest wrist_per_episode_20261112 per-episode candidates. New images exactly equal saved f0_separate.png; native state conversion roundtrip maxerror0. Artifact var/sim/initial_wrist_comparison_20261112 has real/sim originals, marked pairs, 50% overlays, interactive opacity HTML, metrics and provenance. Runner /tmp/so101_initial_wrist_compare.py. No model/GPU inference, physics stepping or configuration changes.
Approximate HSV-purple silhouette top-tip positions at640x480:353real(285,148),sim(294,156),difference(+9,+8)px;372real(283,148),sim(286,171),difference(+3,+23)px. These are visible silhouette apexes, not 3D contact positions. Prior manual target three-corner mean residual8.39/19.67px (these same annotations were fit inputs, not independent validation); lower inner edge real/sim angles35313.67/13.22deg and37213.07/11.63deg; lengths414.74/403.24px and402.42/376.93px. Finger purple-mask IoU restricted y<450 is.822/.832, distinct from previous approximate manual polygon .90 overlap; do not compare as identical metrics. Paper blank ROIx450:550,y350:430 medianRGBactual353[206,218,222],372[209,218,222],sim[189,193,189]both. Appearance mismatch and body silhouette remain; opposite jaw outside image so jaw gap cannot be measured here. Static start fit alone cannot establish moving-view correspondence or root cause of rollout failure.
Host process inspection found wrist alignment browser running with manual_friction05_return_20261104 config/scene, Top browser with top_browser_alignment_20261105 starting_config and base_left5mm_20261105 scene; no live rollout process found by filtered python/uv query. Browser launchfiles are distinct from latest diagnostic candidates; unsaved browser parameters were not read, so launch args are not proof of current browser slider state. Latest test candidates have not been silently applied to that app.

## 2026-11-12 — Wrist camera and appearance refinement requested by user
Generated reversible scene/config candidates, no upstream/runtime source edits. Original trial var/sim/wrist_refine_color_20261112 marked EXCLUDED (initial-only objective produced poorer silhouette and release alignment). Accepted for visual review: var/sim/wrist_refine_color_guarded_20261112/ep353,ep372; optimization of seven camera variables with initial target corners, measured purple silhouette/tip and first/last release edges; penalty prevents large silhouette/edge regression. Baselines preserved under wrist_per_episode_20261112. Fixed geometry/physics/units, new wrist camera, ambient .5->.65, renderer board and purple robot colors fit to initial real RGB medians. Shared appearance changes affect Top too, shown in report; not claimed wrist-only appearance intervention. No warping or real-image policy substitution. Physical body/joint/contact/actuator arrays unchanged, same-command50steps qpos maxdiff0 both.
Full-resolution initial tip silhouette difference35312.04->7.81px (delta+9,+8 -> +5,+6);37223.19->16.49px (+3,+23 -> +4,+16). Manual initial target-corner residual3538.39->7.37px,37219.67->19.66px. Shape IoU at160x120 slightly worsens353.858->.850/372.826->.816; camera fit remains compromise, not complete correspondence. Initial blank paper ROI RGB matches measured353[206,218,222]/372[209,218,222] vsold[189,193,189]; spatial shading, texture, blockgeometry remain mismatched. Initial tip report HSV value threshold adjusted25->45 for before/after consistently because brighter black border otherwise joins purple component; final metrics use45, not transient invalid connected-component measurements. All saved initial/release/pickup montages inspected representative initial and release; pickup uses original blocks and explicitly labelled not accurate transported-block positions.
Post-fit fixed-scene inference check: same865, Task2,8real recorded states×3noise seeds24predictions. Both simulated cameras generated from new scene; state and noise same as previous SS. 40thcommand FK rise mean5.787->4.057cm vsGT11.334; first5joint50command MAE7.452->8.920deg, i.e. WORSE.353rise5.737->5.025,MAE5.639->7.667;372rise5.837->3.090,MAE9.265->10.173. This is not physical motion or closed-loop performance. No tuning based on policy result afterward. Geometry and color contributions not isolated. Thus retained as visual-calibration candidate, NOT promoted as improved inference default. User informed appearance improved partly but return prediction worsened.
Candidate config initial_state/initial_blocks now explicit recorded frame0 per episode; removed held-color initialization. New local adjustment app8881 usesep353candidate and references (initial+release+pickup); static before/after opacity report8882. Existing8877/8878apps and simulation defaults untouched. HTTP200 both, API render atinitial controls equals saved adjusted f0 image exactly. browser_verification.json recorded. Temporary runners /tmp/so101_wrist_refine_color{,_guarded}.py,so101_refine_probe.py,so101_refine_report.py. Candidate recipes and comparison/report source under var/sim, rollback by using originalbaseline paths.

### Follow-up — isolated geometry versus appearance, camera candidate withdrawn
User challenged worse return prediction and asked what the issue is. Ran48additional predictions (camera-only/color-only ×8same recorded Task2states×3same noise seeds), reusing24baseline and24combined predictions. Camera-only uses saved geometry_scene/config (old appearance); Top pixels equal baseline at every case. Color-only copies old scene and changes only corresponding geom/material rgba and headlight; allcamera arrays identical tobaseline. Physics arrays equal, native states exact. Pinned865 as all prior runs, exactTask2prompt, same NativePredictor reset/noise. Artifacts isolation_results/summary/checks.json and all native chunks; runner /tmp/so101_refine_isolate.py.
Results overall: baseline/camera-only/color-only/both first5jointMAEdeg7.4517/9.0407/7.2559/8.9203; mean40thFKrise5.7869/3.7770/6.3907/4.0572cm; meanabsolute40thheight error6.1794/7.5568/5.8396/7.2770cm. Both episodes show camera-onlyworse andcolor-onlymodestlybetter. This identifies newcamera refinement as harmful intervention in these fixedscene tests, not a completephysicalcause oforiginalclosedloopfailure. Color-only stillfarfromreal-image baseline; no successrate claim. Starting landmarkfit notenough to establish physicallycorrectcamera or moving-viewmatch; actualblock/fingerprojection mismatch remains.
Withdrew combinedgeometry candidate from new8881adjustmentapp; restarted ONLY our created editor process with ep353/color_only_scene.xml andcolor_only_config.json, original camera plusnewappearance. Existing8877/8878 and inference defaults untouched. Report8882annotated withdrawn combinedtrial images and isolation outcomes. Current8881render atinitial controls exactlyequals standalonecolor-onlyscene; color_only_browser_verification.json andinitial_color_only.png saved. Originalbaseline and allrejectedartifacts preserved; selection.json updated. Color-onlyconfig initialstate/layout explicitlyframe0, noheldcolor. Modelselection notgeneralizable evidence, just diagnostic.

## 2026-11-12 — Shared-camera multi-stage fitting and static-contact inconsistency
User authorized fitting initial/pick/release jointly. Artifact wrist_multistage_shared_masks_20261112, temporary runners /tmp/so101_multistage_camera_fit_masks.py,so101_multistage_probe.py,so101_multistage_report.py. Single camera shared across BOTH353/372 and all poses, not per-frame or per-episode retuning. Baseline353color-only camera/appearance; fixed native observed state, joint mapping, Top camera, physical geometry/contact, prior initial and post-release block estimates.8fit images:2initial,2redpreclose(pick353119/372148),4release(first/last).4middle-releasecheckimages excluded from objective but historical reuse means NOT independent unseen validation. Real finger HSV masks restricted near initial fixed-finger silhouette to exclude bluejeans/border; redhue expanded to include pale upperface. Original uncorrected-mask fit wrist_multistage_shared_20261112 explicitly EXCLUDED. Original wristvideo initial/pick4frames redecoded using FFmpeglibdav1d with per-camera metadata timestamps: exactpixels match cachedimages. OpenCVAV1decode failed; no sourcecorruption, fallbackdecode passed.
Camera7params fit by Powell1462calls153s, image-only objective11.151->7.479. Delta to353baseline[-7.2249,-14.7137,-8.5541]mm,rotvec[2.84786,-1.25227,-2.77145]deg,FOV42.10190. Dense silhouettes/redcentroid/area andinitialtargetcorners withstageequalweight, no inference-basedoptimization. Relative to shared353camera baseline: initialfingerIoU.833->.670 andboundary6.10->17.91px(worse);pickupredIoU.311->.507,boundary76.59->54.45px;releaseredIoU.571->.784,boundary32.76->14.05px. Thus blockappearance improves while initialfinger worsens, not simultaneousaccuratefit. Candidate NOTpromoted.
Inference108calls=12states×3seeds×3conditions(sharedbefore/sharedafter/currentperepisodecoloronly). Same pinned865, exactTask2, recordedstateverifiedagainstparquet, explicitnoise reset, fixed50commands. Sharedbefore/after Top pixels identical; compiledphysicalarrays,geom/materialRGBA equal; frozenfilehasheschecked. Comparison to CURRENTper-episodecolor-only: initialfirst5jointMAE3.353->3.280deg;pickup5.411->5.451;release7.256->9.130 (worse). Release40thFKheightabsoluteerror5.840->7.893cm;meanrise6.391->3.441cm. All are commandedFK/static predictions, not actualmovement orclosed-loopsuccess. No physicalrun or newrollout. Previous currentperepisodeMAE7.2559 vsrerun7.2556 tinyGPU numericalvariation, notclaimedbitwiseidentical. UI8881 remainsoldcamera+coloronly, inference defaultsunchanged.
Staticcontactaudit uncovered inconsistent reconstruction: atrecordedpickpose353119fixedpad/red signed distance-10.6237mm (generatedcontacts corroborate),372148-26.1471mm. Movingpad separated+6.2918/+18.8175mm respectively. Earlyrelease353~6.90–6.96mm fixedpadpenetration;372~2.31–6.87mm. Lastreleaseframespositive18.82/11.26mm. These are collisionBOXoverlaps in explicitly reset estimatedscenes, NOTrealphysicalpenetration orclosedlooprecord. Camera-only changescannotalterthem; rootamongblockestimates, jointmapping andpadgeometrystillunresolved. Fixedpad relativewristcameracoordinate range<9e-17m acrossallposes (correctrigidattachment); observedfixedfinger visibilitycanstillchangebyocclusion. New candidate partlycompensates inconsistentblock/grippergeometry withcamera, so not accepted. Joint/placement/contactcalibration needs separated evidence before further camera-only fitting.
Report with actual/current/candidate,opacity12scenes,Top pickupcomparisons,maskreview,sourcechecks,staticcontactaudit andallpredictions available http://127.0.0.1:8882/multistage/ (symlink from existingreport root,HTTP200verified). Originalbaseline andexcludedcandidate preserved. User updated about negativeprediction andnewstaticcontactfinding withoutclaimingcompletefailurecause.

## 2026-11-12 — Separate block, collision-shape and native-joint geometry audit
User authorized all three proposed geometry checks after shared-camera candidate rejection. Preserved existing viewer, old per-episode wrist cameras, color-only scenes, physics and all inference defaults. Artifacts `var/sim/contact_geometry_audit_20261112`; temporary diagnostic runners `/tmp/so101_geometry_audit.py`, `so101_geometry_fit_blocks.py`, `so101_geometry_joint_audit.py`, `so101_geometry_report.py`.
Two historical Task2 episodes353/372:16Top frames (initial, approach, preclose, adjacent postclose),12initial/pick/release states. Direct raw3978observation.state rows and action rows from865_original_task2_data_20261017 parquet. FFmpeg libdav1d extraction using each Top video's own metadata timestamp; four cached initial/pickTop images reproduced pixel-exact. No physical movement, training, policy call or closed-loop evaluation.
Block fit used fixed compiled Top camera, red HSV mask with actual purple-arm occlusion excluded, known4x4x2cm cuboid supported atz=.0101, three parametersXY/yaw. No wrist, joint, camera, contact or policy fitting. At353f119 red pose moves11.76mm from old estimate;372f148 moves11.24mm. Independent initial-to-preclose refit centers differ1.57/3.09mm, consistent with mostly systematic previous layout estimation rather than large actual movement. Conditional on camera/plane/masks, not measured ground truth; late353f124/134poorIoU(.62/.60) retained and not used as confident calibration. All estimates/scores and conditional near-optimal spreads retained.
Static fixedpad/red distance before→after block-only refit:353-10.624→-21.876mm;372-26.147→-21.093mm. MuJoCo geom signed-distance values, not visible-surface penetration depth. Actual compiled CAD surface vertices also inside redbox:1512/2050 fixedfinger vertices respectively. Hence contact-box sizing alone cannot explain remaining geometry inconsistency. Plots distinguish3Dinside-vertices from simple2Doverlap.
CAD-vs-collision box ray audit:9x9grid perlocalaxis, triangle ray intersections (no convexhull). Facing-other-finger surface sampled extension median3.7mm fixed(max7.295),4.0mm moving(max4.204). Boxes fill curved edges/holes and approximate CAD. These are CAD approximation differences, not physical printed-part measurements. Extent plots and all ray samples saved; no shape adopted.
Independent tabletop check: transformed CAD movingfinger vertices inside tableXY footprint reach15.410mm belowz=0 at353f119,13.014mm at372f148; fixedfinger7.159/2.897mm. Original recorded state, not action target. Surrounding±5frames also belowplane (fullmesh minima ranges353-15.69..-9.73mm,372-14.18..-8.48mm), so not just one selected instant. Initial/release12-case checks no such tabletop intrusion outside pickup. This establishes inconsistent static robot/table/CAD reconstruction, NOT realrobotpenetration. Exact culprit among jointzeros, robot/tableframe height, CADshape and jaw correspondence remains unresolved; wristcamera cannot alter this geometry.
Native conversion check:3978states all within ctrlranges; inverse roundtrip max1.42e-14native. Same offset/span conversion reaches initialqpos and runtimectrl in12cases. Rawactions36wrist_flexrows clip atmax.2594degrees; cannot explain static observed-state penetration. No missing-runtime-offset diagnosis. ±2degree single-joint perturbations saved as sensitivity only, not calibrated corrections. Two per-episode source scenes have identical geometry and jointunits; report uses their own old wristcameras for RGB comparison. Geometry overlay is Top-only in UI.
Interactive report actual/sim opacity, blockold/refit and collision overlays at http://127.0.0.1:8882/contact_geometry/ via symlink under existing8882server. Host HTTP200 confirmed; all reportimages exist, JSONvalid, original353color-onlyscene/configSHA256unchanged. User-facing conclusion: fix physically inconsistent joint/table correspondence and then CADcontact approximation, before further camera-only tuning; no claimed rollout improvement.

## 2026-11-13 — Geometry correction candidate, recorded replay improves but native return probe regresses
User authorized correcting block layout/contact surfaces/joint posture from prior audit. Created `var/sim/geometry_correction_20261113`, retained all old configs and running8881/8877/8878apps. No project inference defaults changed. Temporary scripts `/tmp/so101_calibrate_geometry_20261113.py`, `so101_build_contact_variants_20261113.py`, `so101_geometry_replay_20261113.py`, `so101_geometry_crosscheck_20261113.py`, `so101_hard_contact_check_20261113.py`, `so101_geometry_return_probe_20261113.py`, `so101_geometry_final_report_20261113.py`.
Fit: frozen per-episode old wrist/Top cameras, appearance, robotbase/table, jaw affine mapping and dynamics. Independent Top-derived redblock layouts from previous audit. One shared5jointdelta across353/372.8fitposes(2initial,2pickup,4releasefirst/last),4middle-releasechecks excluded from objective. Objective combines ToprobotmaskIoU, wristredmaskshape,initialgoalcorner projections, fullvisualCAD-vertex block/table penetration penalty plus small offset prior; no policy optimization.217Powellevaluations;shared delta degrees[-3.6422061763,-3.2030576675,+.0981803005,+.9913624267,+1.0264459314]. Shifted XML joint/actuator limits with offsets, same logical envelope. Candidate frozenXML keeps original fitted servo gains; generic config rebuild would lose them, so use --scene with adjacentconfig.
Static improvement: pickup movingfinger tableintrusion35315.410→1.358mm,37213.014→0;fixedfingerblockdepth average9.773→1.159mm. WristredpickupIoU.252→.653,boundary80.19→32.57px. Initialgoalcornererror14.03→19.79px worsens. Release redboundary36.38→33.53px,ToprobotIoU.489→.508. Additional30historicalprecloseposes(all5colors,6episodes,only2usedinfit):tableintrusion>2mm26→5,meanmax7.519→.959mm,max16.835→7.843mm. Remaining0wood/20blue/353yellow/353green/48red. Hence partial image-derived correction, not identified true physical zeros or complete calibrated twin.
Contact geometry: reused9CAD-slicedconvexmeshes from existing contact_segments, originalsourceSHA256verified. Replaced2largeboxes only, retainedpalm,bodyinertias,servogains,forces,cameras/materials. Copied originalpairfriction[.5,.5,.01,.001,.001],solref/solimp initially unchanged. Contact-only and joint+contact variants. RGBbit-identical with corresponding boxversions; allcamera/controlarrayschecked. Then separate hardcontactcandidate solref[.004,1],solimp[.99,.999,.001,.5,2] reflecting numericalrigidity foruserconfirmedhardfilament, not measured materialparameters. Friction stays.5. Allvariants saved.
Uninterrupted native ACTION replay450steps/15seach ep353/372 fromrecordedinitialstate, no subsequentGTreset, noattach, noauto-release. Fiveconditions original,blockonly,contactonly(correctedblocks),jointonly(correctedblocks),joint+contact. Original353lifts/places(redheightmax14.42cm,goalcentererror15.98mm),372failslifting. Blockonly/contactonlybothfailred. Jointonlybothlift/place(goalerrors3.43/11.71mm);joint+contactbothlift/place(1.06/5.63mm),butmaxcontactoverlap3.35/3.57mm. Hardcontactcandidate keepsbothlifts/placements(1.79/5.24mmgoalcentererror),maxcontactoverlap.288/.236mm. Do not conflate goalcenter with recordedreleaseestimate error; bothmetrics inselection.json. Twofitcases,not generalization successrate. Original-vs-final videos Top/Wrist2x2 saved, inspected372liftframe210/release346 showingbilateralgraspthenrelease. No inflatedfriction.
Native865 diagnostic:72freshGPU calls=12states×3noiseseeds×2conditions. Exact same raw nativeinputstate/task/noise; originalvsgeometrycandidateimages. Baselineoldblocksforinitial/pick,independentToprefitafter;releaseblocklayoutsame. One COMMON baselineFKmapping forbothconditions toavoid scoring changes from new calibration/segmentedpadcenters. First5joint50commandMAE initial3.353→2.540deg,pick5.411→4.714deg,release7.256→9.202deg (WORSE). ReleasecommonFK40thrise6.391→1.313cm;heightabsoluteerror5.840→10.021cm (WORSE);both episodes regress. No dynamicpolicyrollout in this turn, and no modeltraining. Thus selectjoint_contact_hard forgeometryinspection ONLY; do NOT promote toinference default. This is an informative physicalcorrection with unresolved wrist/pose distribution, not a solved policyreturn problem.
Report http://127.0.0.1:8882/geometry_correction/ viaexistingserver, HTTP200verified. Real/original/final opacity12poses, original/final andsoft/hard replayvideos, allconfigvariants/rawtraces/staticmetrics/fits/protocols/predictions saved. Finalcamera/control/rgbchecks allpass. Final configs explicitlywarnreturnregression and frozenXMLusage. Existinguserapps/settings kept; user informed physicalreplayimprovement andreturnpredictionregression separately.

### 2026-11-13: wrist-only refit on corrected contact/joint geometry

User requested release-view calibration with Top retained. Artifacts: `var/sim/wrist_postgeometry_20261113`, scripts `/tmp/so101_wrist_postgeometry{,_probe,_report}.py`. Frozen source: `geometry_correction_20261113/ep{353,372}/joint_contact_hard`. Shared camera-local delta (-.342,+1.538,-6.068)mm; local rotvec (-.309,-1.029,-4.238)deg; FOV delta -1.990deg, preserving per-episode starting mounts. Only wrist XML attributes changed; Top pixels identical on12poses, physical arrays and same-command dynamics unchanged. Eight historical poses fit, four intermediate release poses excluded from objective; no independent validation. Color and block pose estimates unchanged. Fits fixed-finger/red silhouettes, initial goal corners, release goal line; no policy feedback or inference-driven retuning.

Release finger contour mean7.63->5.10px, red33.53->25.66px, target line4.06->5.38px (worse). Initial targetcorners19.79->8.45px; pickup red32.57->31.79px. 96fresh native865 predictions:12poses*3seeds*2camera conditions plus8release*3seeds real-wrist substitution. Before/after first5joint50MAE:initial2.540->2.567deg,pickup4.714->3.748,release9.202->9.744(worse). Release common baselineFK40height error10.021->10.120cm. Real-wrist substitution with SAME simulatedTop/rawstate reduces releaseMAE2.267deg,height error1.597cm; supports wrist visual mismatch, not isolated lens/camera cause. Camera candidate NOT promoted to inference default. No closed-loop success claim. Static overlay at http://127.0.0.1:8882/wrist_postgeometry/ ; separate candidate editor8883, previous editors untouched.

### 2026-11-13: joint/wrist multi-view candidate plus fixed camera response

User asked to make simulated wrist appearance as close to real as possible. Artifacts `var/sim/joint_wrist_bundle_fixedmasks_20261113` (source scripts copied to scripts/); previous `joint_wrist_bundle_20261113` explicitly REJECTED because initial Top segmentation selected wrong components. Replacement Top masks visually checked using predicted-arm ROI and local red region; broad robot mask excludes background. Masks remain approximate; occluded red estimates not surveyed.

Baseline `wrist_postgeometry_20261113`. Shared extra jointoffset delta [+0.51637,-0.16652,+0.11249,-0.22883,+0.55248]deg and wrist-local delta [-.11315,-.53897,-.49200]mm, rotvec[-.03013,+.24541,+.10753]deg,FOV-.06004deg. Fit8historical poses,check4middle-release poses; Top/wrist silhouette,goal corners/line, CAD-floor/block penetration constraints. No blockpose/size or contact/friction/gain change; Top camera unchanged; images change due to arm pose. Verification saved. Shared wrist response: 6-term low-order RGB loggain field,monotone RGB LUT,blur.65px fitted8frames. Applies identically to arbitrary new renders; no GT pixels/texture pasted, no segmentation/stage lookup or spatial warp during application. Experimental camera-response approximation, not measured ISP; Top unaffected by this response.

144static865 predictions,12poses x3seeds x4conditions. First5joint50MAE before/geometry/geometry+response/response-only: initial2.567/1.960/1.907/2.437deg;pickup3.748/3.989/4.043/3.672;release9.744/9.236/9.006/9.128. Release commonFK40height error10.120/9.859/9.678/9.755cm. Appearance gains do not remove geometric gap. Release common-region RGB MAE paper26.77->9.11,robot26.98->21.89,red15.40->12.52(0..255). Pickup robot color slightlyworse. No policy-outcome retuning.

Recorded-action450step/15s replays both stilllift/place;353goalcenter1.79->2.95mm,3725.24->4.07mm;maxblockpenetration.236/.381mm. 30historicalpickupfloor meanmaxdepth.959->.896mm;5poses>2mm remain,max7.76mm. Not complete physical calibration.

Fresh continuous policy rollout pilot:865Task2,post-release353f326 and372f354,1seed1030 percondition,15s,latest_only50,remainingthreshold.2,assumed120ms. Candidate uses joint/camera+response wrapper for every freshlyrendered wrist input. No GT afterreset/weld/FSM.353 BEFORE alreadycleared red4.47s andapproachedyellow8.17s;candidate2.53s/5.10s.372BOTHfailedclearance/yellowapproachwithin15s. Clearance means proxyTCP8cmrise &10cmfromred sustained10frames; not exact observe-pose match. Yellowapproach4cmXY/6cmZ,sustained10frames,notgrasp/stack success. CandidateNOTpromoted; existing apps/defaults untouched. Fullvideos and overlays: http://127.0.0.1:8882/wrist_bundle/ . No fullfiveblock success claim.

### 2026-11-13: natural post-grasp fork — recorded actions versus native 865

User approved isolating the post-grasp placement/return failure. Artifacts `var/sim/postgrasp_fork_20261113`, reproducible scripts in `scripts/`, browser http://127.0.0.1:8882/postgrasp_fork/ (HTTP200 verified). Frozen experimental source `joint_wrist_bundle_fixedmasks_20261113`, same fixed wrist response on each rendered observation. No calibration retuning or default-app changes. Task2 red only, historical episodes353/372, native865, latest_only50, remainingqueue threshold.2, assumed120ms response delay. Recorded actions naturally lift red until bilateral finger contact plus centerheight>35mm for10ticks: forks after148/175. Complete MuJoCo INTEGRATION states cloned and byte equality verified; no block attachment or manual repositioning atfork. Both conditions hold same closing command for4ticks, then expert continues action replay or865 controls20s. One closed-loop seed1030; not independent real-world validation orfive-block success.

Stable release (tablecontact, nofingercontact,z<15mm,motion<.5mm/frame for15ticks) centerXY errors expert/model:353 2.96/20.90mm,372 3.71/11.01mm. Release times5.67/7.97s and5.67/5.70s. Postrelease clearance (proxyTCP rises8cm fromrelease anddistancefromred>10cm for10ticks) times7.33/8.67s and7.40/11.90s. This is NOTexact OBSERVE return. Both models eventuallyclearred inthis fork; previous static-release372failure does not universallyreproduce undernaturalpostgrasp start. SustainedTCPdifference>20mm begins.57/.37s; trajectorydifference alone noterror (alternativepaths possible), placementerror separatelymeasured. Expert replay supportsfeasibletransport/release inthesetwo scenes, notcompletephysicalcalibration.

Forksimstate vsnextrecordedstate first5MAE.58/.69deg. Initial50-action image/state factorial seed1030: simstate/simimages MAE3.41/6.87deg; simstate/realimages1.37/2.02; realstate/simimages3.25/5.47; realstate/realimages.90/1.84. Additional24predictions2poses*3seeds*4camera substitutions withfixedsimstate:353 allsim3.556,realTop2.536,realWrist2.755,bothreal1.516deg;372 allsim7.542,realTop3.396,realWrist4.155,bothreal2.008deg. Metricfirst5joints over50steps (gripperreportedseparatelynative). ThusTopalso materiallyaffectsfirstpostgraspchunk, cannotattributeentireproblem towristcamera. Fixed-input image substitution shows sensitivity, notclosedloopimprovement orsinglecameraextrinsiccause; scenegeometry/occlusion/appearance remainconfounded. Release-stageolderwrist-dominant results notinvalidated. Firstchunkraw predictiondiffersfromactualactionlabels beforephysicalexecution. Savedfullvideos,traces,requestimages/chunks,initialstatehashes/sourcehashes,protocol,probeNPZs. No default promotion, no realrobotexecution.

### 2026-11-13: gripper-only pose isolation and camera-sharing rejection

User approved separating gripper geometry from held-block appearance. Artifacts `var/sim/gripper_pose_isolation_20261113`, all diagnostic scripts copied under scripts/, comparison HTML at http://127.0.0.1:8882/gripper_isolation/ . Latest frozen source joint_wrist_bundle_fixedmasks_20261113, not default app. Exact recorded observation.state at16poses:353[0,119,149,210,250,290,326,390],372[0,148,176,230,280,320,354,415]. Frames decoded via per-camera episode timestamp. Block visual geoms hidden only for static render; no block resets/attachments in later rollout. Actual occluded finger surfaces not scored. Camera-relative isolated fixed/moving finger masks: eachfirst5axis+5deg at6poses changes0pixels. Gripper+5native changesmovingmask butnotfixed; this verifies wiring, not physical jaw mapping. Camera andfixed mesh samebody; can't fix wrist-relative fixed-finger mismatch byarmjointoffsets. World arm pose still unverified; actual wrist-camera hardware/wires occlude Top surfaces and aren't modeled.

Found distinct camera mount/FOV inepisodecandidate files despite identicaljointoffset/jawmapping. 372minus353 localtranslation[1.249,-4.425,-2.340]mm,rotationdifference2.876deg,FOV43.870vs40.591deg. Real initialfixedfinger upperextenty148/149px vs simulation151/168px; approximate colorsegmentation reviewed visually. Outerleftboundary columns80..260,median absoluteverticalgap across8poses3533px/3724.5px. Initialloose HSV mask contaminatedbyblacktape/bluecloth, rejected; tightenedH120..165,S>85,V>65 andexternalconnectedcontour visuallyreviewed. Thresholduncertainty severalpixels; notphysicalmm. Heldredcancontaminatetipextrema, onlyunobscuredinitial tipvalues used inreport.

One-variable candidate copies353wristcamera XML/config into372; joint/body/geom/contact/actuatorarrays allidentical,TopRGBbyteidentical8poses. Fixedtipy151 ->initialerror2px;8poseouteredge4.5->2.5px median. This improveslocalfingerappearance, NOT entire scene calibration.

Native865 same naturalep372fork afteraction175,fullintegrationstate identical,20s,seed1030,latest_only50/.2/120ms. Rerunbefore reproduces prior11.009mm releaseXY,5.70s release,11.90s clearance. Sharedcamera candidate losesfingercontact1.833s,fallsoutsidegoal;floorstable2.10s,goalXY268.49mm,clearancecriterion absent20s. Floorcontact metric is NOTsuccessfulplacement. CandidateREJECTED/notpromoted, productionunchanged. Atloss jawcommand24.077native vsinitialsimgraspfeedback23.744 (realnextframe21.368; discrepancy notuniquely mappingerror duecontact/pose differences). Counterfactual cachedfirst5armcommands identical,onlyjaw0for3s: no losscontact,bilateral at3s/redheight141.18mm vsoriginalfloor9.94mm. Confirms reducedclosingcommandcontributes to this dropout; not evidence to hardcodegripper orclaimclosedloopsuccess. Next target: aperture/native mapping andheldblock geometry underactualcontact, whilepreservingcamera+scene constraints. No broad friction/gain change orphysicalrobot.

### 2026-11-13: gripper native mapping and loaded-response audit

User authorized next gripper input/aperture investigation. Artifacts `var/sim/gripper_mapping_audit_20261113`, source scripts copied under scripts/, report `/gripper_mapping/` on existinglocalhost8882. Source joint_wrist_bundle_fixedmasks_20261113 and prior naturalpostgrasp fork states. No production changes ornewmodel inference. Stored followergripper1701..3105 ticks ->1404*2pi/4095=2.15423496246rad exactlymatches simspan; CADclosedoffset-10deg remainsunverifiedphysicalzero. Real353/372 statequantization consistentwith1404span (<2.7e-5tickroundingerror), but thisdoesnotidentifyCADzero orproveallhistoricalcalibrationssame. First5degrees/jaw0..100 distinction retained.

Queried6historicalepisodes0/20/48/353/372/400. Automatic strongclose(action<1,state10..40,>=15frames) followedbyweakhold(action15..30,>=20samples) found10segments in20/353/372/400. Stateincrease median1.495727native,range1.353277..1.566952; notall10contacts independentlyvideoverified. Red353strong21.50997->hold23.07692,holdcommandmedian21.36326;37221.36752->22.86325,holdcmd21.28226. Source hybrid_record_task2_stack_v1.py reads currentgripperfeedback attransitstart andusesitas target, consistentwith0->~21commandchange. Not datasetnormalizationbug established.

Static2forks*2mappingconditions*13commands (0..45tested), identicalfullphysicalstate foreach,first5heldconstant,1secondsettle,last.2smetrics. Basekp80/kv4/forcecap±3.35Nm:commands0and21.4 bothsaturateandproduceidenticalfeedback23.897/23.744 andmovingfingercontactnormal45.38/44.86N. These are SIM forces, not measuredrealforce.372cmd24 losescontact;353retainsuntilbetween24.1and25 (pose-dependentthreshold). Offset-only fitaverage2strongclosepoints: +2.381652nativeequivalent,+2.93978degCADclosedoffset; span unchanged. Matchesstrongfeedback butweakfeedbackonly21.756/21.623vsreal23.077/22.863. Notpromoted. Testedcommandrange0..45notclipped;full0..100range wouldneedreviewifeveradopted.

Gainprobe eachkp5/10/20/40/80,command0and21.4 atbothforks,kv4/contactgeometry/friction unchanged. Maximum strong->weakfeedbackchange.238696native,vsreal~1.5. ChangingmotorPnumberdirectlyinvalid: hardwareP_Coefficient16 isnotMuJoCoNm/rad kp. Realdeadzone/startforce registers recognizedinmotortable buthistoricalvaluesnotfound, cannotassigncause. Structuralflex/backlash,servoresponse,andblockcontactsettling remainconfounded; rigidcontact+testedgain/offsetalone doesn'treproduceobservedresponse.

Fullrecordedaction450frame replays2episodes*3conditions,initrecordednativepose mappedthroughcandidate (notidenticalphysicalqposatstart). BasegoalXY2.95/4.07mm. Offset-only2.91/4.19mm;strongMAEimproves2.39/2.38->.32/.16native whileholdMAEworsens.83/.89->1.06/1.13. Offset+kp10 breaks353carry(finalgoal374.7mm),3724.72mm. Strong->holdsimfeedbackdelta baseline~0,offsetonly.18/.22,offset+gain.10/.23native. These are expert-commandreplays,notVLAperformance. No candidate adopted; nofrictionincrease,weld,orgripper-zero deploymentoverride. Next calibration needs distinguish loaded mechanical/servoresponse fromblockpose usinggeometric/temporal evidence,notblindscalaroffsetfit.

### 2026-11-13: real held-block motion around strong-close to hold transition

User authorized checking whether recorded gripper feedback change represents visible block slip/rotation. Artifacts `var/sim/real_grip_transition_20261113`, reproducible scripts in scripts/, report `/real_grip_transition/` on existing8882. Original865 Task2 episodes353/372 only; command transitions frames172/209. Extracted76 actual wrist frames each (event−25..+50), libdav1d30FPS640x480. Prior independent single-frame extracts353f210/372f230 match exactly (RGB MAE0 at nominal frame; neighbor offsets nonzero), confirming consistency of extraction alignment, not independently measuring hardware sensor latency. No physics/model/default changes.

Strong prewindow event−15..−5 versus post event+15..+24: realfeedback35321.50997->23.07692 (+1.56695),37221.36752->22.86325 (+1.49573), jaw native0..100. Both realclips visiblyretain redblock aftertransition; movingjaw is mostlyoccluded. No visiblelarge slip/drop found inthese2shortclips; no assertion ofzero3Dmotion.

Sequential LK + RANSAC similarity attempted on separate fixedfinger/block interiorROIs. Later illuminationchange degrades minimuminliers to3–4; directreference variant disagrees badly on353 (~27px vs~2px sequential) duepoorregistration. These exploratory globaltransform/rotation metrics REJECTED as physicalquantification; rawfiles retained fortransparency. Report explains failure, doesnotlink them asvalidatedmeasurements.

Local templatecrosscheck: 21pxsquare grayscale patches fromreferenceevent−15, ±12pxsearch, NCC>=.90, discardborderpeaks, quadratic subpixelpeak. Medianblockdisplacement minusmedianfixedfingerdisplacement, comparedsamepre/postwindows.353approx[1.928,.376]px norm1.964;372[.684,.714]px norm.989. Prewindowmaxjitter.212/.233px. Minacceptedpatches pre/post353finger16/block28,37224/12. Medianpatchspread353finger.339/block.485px;372.392/1.075px; medianNCC.990/.989 and.978/.954. This isapprox2Dtexturemotion, not3D/mm, notpreciseaperture andnot definitive microslip.372 estimatedshift comparable toblockpatchspread. Camera deformation, smallobjectmotion, specularchange, backlash/compliance remainconfounded. Rawvideos, unwarpedpre/postopacityslider, patchqualityplots supplied. No claimed mechanicalrootcause orcontactparameterfix. Next useful isolation is unloaded jaw geometry/command-response beforeloadedforce/compliance fit.

### 2026-11-13: unloaded gripper angle/response cross-check

User approved following up with empty-jaw observations. Artifacts `var/sim/unloaded_jaw_audit_20261113`, reproducible scripts under scripts/, report http://127.0.0.1:8882/unloaded_jaw/ verifiedHTTP200. Inspected59candidateframes across original865 Task2episodes0/20/48/353/372/400; last empty-closing sequences353f1941..1973 and372f1968..2003 show blocks already stacked and outside jaw. Extracted last65wristframes each; selected9poses/episode native~28to0.6. Two high-opening poses/episode have movingjaw mostlyoutsideimage, excludedfrom quantitativecomparison;14remainingposes. State=recorded observation.state, notaction. Frozen per-episode joint_wrist_bundle_fixedmasks XML/camera. No production edits, policyinference ortraining.

RealpurplemaskHSV120..170,S>=85,V>=45, separateleft/right connectedcomponents, externalfilledcontours visuallyreviewed. Dark/graycontactfaces andblur remainuncertain. Openingproxy=median horizontalgap betweeninnerfixed/movingedges across31rows20..50pixels belowfixedtip. Thiscancels someimageverticalshift butnotcameraFOV/orientation/mesherror, notphysicalmm. All14poses baselinegapMAE35315.0px/37211.71px; curveinterpolation baseline14.75/11.61px duepixelrasterization. Nearclosedactualgap23pxboth, baseline22/20px (state.71225/.56980). Priorloadedfitglobaloffset+2.381652355native (~+2.94deg) predicts50.13/46.61px nearclosed; failsunloadedconstraint. Baselinezero notfullycalibrated butlargeoffsetcandidateunsupported; neverpromoted.

Rendered jaw-only segmentation curveq−3..30,step.25, independentfirst5heldstatic(cameraattachedfixedfinger). Diagnosticcomparison withpast recordedstate1frame gives3537.92/3723.34pxMAE;2frames6.86/5.79px;3frames14.80/14.29px. Oneframe33.3ms. NOTmeasuredsensorlatency: geometry,cameraparameters,motion-dependentmaskerror andtimealignment confounded; no actualrecordedcameraexposuretimestamp. Currentso_follower.get_observation readsPresent_Position thenread_latest camera; historicalimplementationnotprovenidentical. Correctvideoframeindexdoesnotprovehardwarestate/image simultaneity. Jointoffset+laggrid recorded asdiagnostic, notchosenruntimecorrection; singleoffsetcanfitdynamicframes yetfailnearclosed. Nodata/policyqueue timestamps shifted.

Isolatedemptyjaw commandreplay33/36ticks: armheldatrecordedfinalreturnpose;blocks5maway, contactlog confirmszero fixed/movingpadcontacts (totalncon20fromelsewhere);samekp80/kv4/forcelimits/timestep. Simbeforecommand vsrealstateMAE.845/.687native;simafterstep1.678/1.463, demonstratingintraframetiming sensitivity. Finalsimafter.141/.132vsreal.712/.570. Doesnotidentifyrealdeadzone/friction/elasticityormotorconstants; no gainfitadopted. Videos, same-framecontours, prioroffsetoverlay, opening/servo plots andrawmetrics published. Conclusion: retaincurrentglobalmapping pendingtime/geometryisolation;loadedresponse discrepancy cannotbe fixed byonly previouslytestedzerooffset.

### 2026-11-13: real opening/closing timing cross-check, fixed delay not adopted

User approved next timing isolation. Artifacts `var/sim/jaw_timing_audit_20261113`, scripts/ copied; browser `/jaw_timing/` on existing8882. Searched932830rows/575episodes of original865Task2 localdataset. Predicatejawstate<6 then>25within40frames found0candidates (not proof noemptyopeningexistsanywhere).80episodes began15<q<30,opened>40within80frames,endedq<5. Selected6spreadthrougheligiblelist20/35/51/67/83/99;decodedfirst70,last70wristframes. Rawnearest-statecontactsheet contains somepriorblockreleaseframes, explicitly excludedfrommeasurement: closingwindow beginsAFTERlastq>=35 inlast70frames. Visuallyreviewedfinalmeasurementcontactsheetsofnocontactterminalclosing.

Compareactualvideoagainstactualvideo inSAMEepisode/camera, noMuJoCo/nativeCADfit. PurplemaskH120..170,S>=85,V>=40; fixedcomponentcentroidx<300,extendsy450; movingcomponentcentroidx>500; area>500. Openingproxy20..50pxbelowfixedtip,>=20validrows. Native24..33search; usefulcommonrangearound27..30. Episode20inadequateclosedmeasurement,excluded. Other5validopening/closingframes35:13/8,51:19/4,67:24/8,83:20/7,99:21/7. Matchsameimageopening targets5pxapart inoverlap>=15px; linearinterpolateframetimes, seekpaststate shift−3..4frames step.025 minimizingopening-vsclosingnativeqdiscrepancy. Apparentlag35:2.10frames,51:1.525,67:.95,83:1.175,99:.50 (16.7..70ms). Same-timeqMAE2.227/2.343/1.052/1.409/.680; per-episode fittedresidual.145/.097/.108/.145/.238. Fitresidual NOTindependentvalidation. Assumesdirection-independentphysicaljawrelation; backlash/compliance,motionblur/segmentation/cameraflex remainconfoundedwithactualvideolatency. Noexposuretimestamps, notidentifiedhardwarelatency.

Fitsharedlag on35/51/67 =>1.525frames(~50.8ms). Additionalcheck83improves1.409->.322native;99WORSENS.680->1.240. Checkaverage1.045->.781butinconsistentindividualcases. No fixed50ms queue/sensor/datasetshiftadopted; no claimuniform1–2framecorrection. Localcanonicalsourcepreviouslyshowedstate-before-read_latest, historicalimplementationnotproven. Real353/372strongvsweakholdstablewindows rechecked0/1/2/3framepaststate shifts; differencesexactlyunchanged1.56695175/1.49572563. Shortlatencyalonecannotexplainloadedplateaustatedifference. Globalmapping/friction/motor/defaultapps unchanged. Report includesactualopening/closingvideos,measurementmasks,fitcurves,sharedlagfailure andrawmetrics. No new policy/training/realrobotrun.

### 2026-11-13: loaded Top/Wrist visibility audit and task-provenance correction

User approved Top-view check of actual moving-jaw opening around strongclose->hold. Artifacts `var/sim/loaded_top_audit_20261113`, scripts/, browser `/loaded_top/`. Original353/372red76-frameTop sequences decoded, nominalsingle-frame checks353210/372230 exactlymatchpriorTopRGB;neighborsdiffer. Synchronized ONLYbydatasetframeindex, noexposure-timestampclaim.10previouslydetectedstrong/holdsegments screenedtopat event−5,+15 across20/353/372/400. Red2events atimageboundary; other353yellow/green and372yellow alsoedge/dark.353blue and372wood/blue visiblebutside-facing/occluded.20event489 and400event541 aremostvisiblefrontalcases;46-frameTopcrop/Wristvideos (event−15..+30),nearest-neighborcropping,nogenerateddetails;actualpre/postopacityviewer included.

400536->556jawstate21.367521->22.792023 whilefirst5delta[0,.527472,1.494505,4.923077,0]deg. Globalwrist/armmotion confoundsrawsilhouettecomparison. Wristblockoccludesmovingjaw. Independentjawopening/slipmeasure NOT obtained; retainedblockvisibleinreviewedshortintervals,notproofzeromicroslip. No parameterchange,policyinferenceortraining. Exploratoryrigid-CADsensitivity (frozen353sceneusedon20/400,visiblymismatchedoutlines) predicts400padcenter2.75px and2.34mm forjawdeltaalone; expresslyNOTactualmeasurementorcalibrationevidence,assumedarmheldfixed. Keptaslimitedreferenceonly. No mechanismidentifiedamongbacklash/compliance/contactslip.

IMPORTANT CORRECTION to earlier directory-name-based task descriptions: authoritative meta/episodes confirms20/35/51/67/83/99 areTask1(designatedslots),353/372/400Task2(stack). Previous bidirectionaltiming sample35/51/67/83/99 wasTask1 auxiliarydata, notTask2 latency validation. Userinformedexplicitly; prior timing andunloaded reports corrected; `task_provenance.json` suppliedinallthreefolders. Underlyingmatched-image/kinematicsnumbersunchanged,butmustnottransferapparentlagtoTask2. Red353/372loaded-state resultsremainTask2.20frontalTopcaseislabeledTask1auxiliary,400Task2.

Further scopeclarification: metadata contains865episodes(523Task1,342Task2); earlier scanreadONLY data/chunk-000/file-000.parquet,containing575episodes(353Task1,222Task2),932830rows. Remainingfiles001..016existbutwerenotpartofthatsearch. Thezeroempty-reopeninghitsstatement appliesonlytothis575subsetandexplicit<6to>25within40framespredicate,notentiredataset. No full865 searchclaim. Existinghistoricalauditentries labeledalltheseasTask2 are supersededbythiscorrection.

### 2026-11-13 — Natural post-release fork: camera/response-only comparison

User authorized isolating post-release return/yellow transition. Artifact: `var/sim/postrelease_controlled_20261113/`, script `scripts/run.py`, protocol/results/forks/verification JSON, eight full 20-second videos. No runtime defaults changed.

Task2 episodes 353 and 372, pinned native 865 snapshot eb236b515e2cc0e1e8d479d455aa733ec9eaaca9. Frozen physical scenes from `joint_wrist_bundle_fixedmasks_20261113`. Replayed recorded actions from initial state until after natural red grasp, then red resting on table, no finger contact, motion <0.5mm/tick, center Z<15mm, jaw command>=35 for three ticks. Fork after frames 317/345 respectively. Copied complete mjSTATE_INTEGRATION; identical initial-state, physical-model-array and Top-image hashes asserted across each episode's conditions. This is different from the earlier manually reset postrelease pilot, and from uninterrupted postgrasp policy continuation.

Conditions: expert recorded commands; current camera + wrist response; same camera with response OFF; previous wrist camera pos/quat/fovy only + current response. Other physics and Top unchanged. Seed 1030, 50-action latest-only queue, remaining threshold .2, assumed 120ms response, 20s each. Expert first four ticks hold prior target, then continue recorded sequence. No forced return, block relocation, weld or gripper override.

Results (clearance / yellow approach seconds; clearance is 8cm TCP rise and >10cm TCP-red distance sustained10ticks, NOT exact observe pose):
- 353 expert 1.70/5.83; current 2.20/4.87; raw wrist 3.33/6.53; previous camera 2.67/6.07.
- 372 expert 1.73/5.60; all three model conditions failed both thresholds within20s. Current/raw/previous max TCP rise0.61/4.81/0.61mm, red XY displacement11.63/7.06/8.82mm.
- No condition regrasped AND lifted red by the declared bilateral-contact + center Z>35mm for5ticks criterion. Renewed finger contact did occur:353 current1.60s;372 expert0.63s,current1.47s,raw/previous1.57s. Do not describe all these as contact-free transitions.
- Videos checked20s each, traces600steps each. Report `http://localhost:8882/postrelease_controlled/` via existing report server symlink.

Interpretation: no new camera/response improvement established;353 current already transitions,372 remains stuck. Expert continuation demonstrates the fork admits physical clearance/approach, but does not identify a unique policy-input cause. This is two-scene, one-seed screening, not full-task success or real-robot evaluation. Earlier postgrasp policy traces *did* approach yellow at12.27s/15.13s from their earlier fork, so failure is start/history-dependent rather than a universal inability to return. Real/sim timestamp alignment, pose and appearance remain uncertain. Do not adopt rejected camera settings or claim wrist camera alone is proven causal.

### 2026-11-14 — Cumulative compatible appearance bundle, initial and post-release closed-loop comparison

User authorized combining compatible earlier corrections instead of repeating single-variable trials. Artifacts `var/sim/cumulative_bundle_20261114/`, reproducible `scripts/{prepare,run,report,verify,failure_review,contactsheet}.py`. Baseline is frozen `joint_wrist_bundle_fixedmasks_20261113` including its per-episode camera, corrected joint/contact geometry and wrist response. Candidate adds only the historical smooth UV visual surface from `return_surface_texture_20261111/scene.xml` and red material RGBA from `return_threeway_20261111/red.xml`. No rejected joint offsets, alternative camera calibrations, weakened actuators, extra friction, image compositing, stage-dependent rendering, forced returns or learning. This exact cross-generation combination was absent from previous recorded comparisons; the baseline was already a cumulative correction. Historical UV field was not refit to the current camera/response; interaction is part of the hypothesis, not presumed correct calibration.

Compatibility checks: body/joint/inertia/actuator/contact/camera arrays unchanged; collision geoms unchanged; identical100-command replay qpos maxdiff<1e-10. Only visual meshes/materials change; Top optical camera unchanged but rendered Top appearance may change. Complete initial mjSTATE_INTEGRATION byte equality asserted within paired conditions. Baseline seed1030 postrelease clearance/approach exactly reproduces previous test.

Pinned865 Task2, episodes353/372, noise seeds1030/1031. Two starts: (1) initial recorded state+image-derived initial block layout,35s model-only from first request; (2) natural action-replay release forks after317/345 from prior postrelease_controlled,20s model-only.50-action latest-only, remaining threshold.2, assumed120ms response,30Hz.16complete videos and traces; no policy calls using real frames after initialization. All videos20/35s and traces600/1050steps checked.

Outcome = yellow bilateral contact AND centerZ>35mm sustained10ticks, after red placement (or postrelease start). Counts are diagnostic runs, not independent episode success rates:
- Postrelease353: current2/2 vs cumulative2/2 yellow lifts; cumulative clearance1.90/2.03s vs2.20/2.63s.
- Postrelease372: current0/2 vs cumulative1/2 yellow lifts. Cumulative both clear red1.90/3.50s; seed1030 yellowapproach5.67s/lift9.20s. Seed1031 does not approach within4cmXY; nearestXY54.95mm at7.53s, remains nearwronglocation. No red regrasp+lift afterrelease in any tested postrelease condition. Incidental contact still occurs.
- Initial353: current2/2 vs cumulative1/2 yellow lifts. Cumulative1030 graspsred5.27s but red reaches floor outside goal7.33s; finalgoal distance338.23mm. It never qualifies targetplacement. Do not assume slip versus opening from the floor event alone. Cumulative1031 placesred13.17s,clears14.03s,liftsyellow21.43s (current20.93s).
- Initial372: current0/2 vs cumulative0/2 yellow lifts. All four grasp and place red in target within11.57–12.83s, but no8cm/10cm sustained clearance during35s. Thus local postrelease improvement does not persist in these from-initial rollouts.
- Aggregates: postrelease yellowlift2/4->3/4; initial2/4->1/4. Exactobserve-pose match and full five-block stacking not evaluated. PredictedFK and pixel metrics are not substituted for these physical rollout criteria.

Interpretation: some postrelease behavior changes positively, but cumulative bundle does not establish robust overall improvement and introduces one early transport failure. Candidate NOT promoted to live/default simulator; no model weights changed. Two previously calibrated scenes and two seeds are a diagnostic screen, not unseen/real-robot validation or PCGrad evidence. Full synchronized selectable comparison: http://localhost:8882/cumulative_bundle/ . Eight initial-rollout contact sheets visually reviewed at0/7/14/21/34s and postrelease372 candidate at0/5/10/15/19s; all full videos retained.

### 2026-11-14 — Real demonstration / current simulator / cumulative candidate visual comparison

User requested directly comparing real and simulated moving views. Created `var/sim/real_sim_compare_20261114/index.html`, reproducible rendering script `scripts/render.py`, source/time provenance and video_verification JSON. Existing report server link http://localhost:8882/real_sim_compare/ . No simulator defaults/model settings changed.

Episodes353/372 real Task2 demonstration videos decoded from original865 dataset by camera-specific episode metadata. Real footage is human/hybrid recorded demonstration, NOT a recorded real865 policy rollout. Four35s realcamera clips at10fps use nominal referenceframes1,4,...1048. Four35s current/cumulative simulator replays apply action[0:1050] continuously from recorded initialstate+estimated initial block layout and render aftersteps1,4,...1048. Both retain frozen wristresponse. No policy/forcedpose during replay. Video count8,350frames/duration35s verified.

Browser shows three panels: real/current/cumulative; camera selectorTop/Wrist, scene353/372, two modes (same recorded-action replay for calibration vs existing native865 model initial-start runs from cumulative_bundle_20261114), noise seed1030/1031 in modelmode, synchronized play/pause/scrub0.1s/rate, selectable actual/sim opacity overlay/fullscreen. Crops Top/Wrist from1280x480 simulatedvideo without altering inputs. Model comparison aligned at start only; later poses/progress may differ. Nominal frame alignment does not certify real sensor exposure latency. Overlay is display-only; real pixels never used in policy rollouts. Local browser screenshots verified default372 replayWrist and353 modelTop seed1031 at14s. Query parameters support episode/camera/mode/seed/time. All fullvideos accessible via per-panel links.
Browser follow-up: existing SimpleHTTP server lacks byte-range support, so direct media seek initially reset to0. Updated page to fetch local clips into Blob URLs before playback. Real Chrome DevTools test verified modelTop353/1031 loaded at14s, all three played in sync (~15.0007s), all scrubbed exactly10s, Wrist switch preserved10s. Results `browser_verification.json`, screenshot `browser_preview.png`; temporary headless browser closed. No claim that initial virtual-time screenshot alone validated seeking.

## 2026-11-14 — Expand real/sim viewer from 2 to 10 Task2 scenes

- User requested more scenes after observing native865 succeeds on353 but stalls on372. Added365,389,411,435,459,483,507,531, selected before rollout outcomes. No scenes discarded after evaluation.
- Artifacts/source: `var/sim/expanded_scenes_20261114/` (`scripts/prepare.py`, `common.py`, `run_all.py`, `verify.py`, `update_page.py`, `browser_check.py`). Viewer remains `http://localhost:8882/real_sim_compare/`; backing HTML `var/sim/real_sim_compare_20261114/index.html`, backup `index_before_expansion.html`.
- Dataset `/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017`; verified selected metadata Task2 prompt. Initial observation.state plus Top-derived block XY/yaw, known40x40x20mm cuboid projections. All new scenes use frozen353 camera/joint/physics; no per-scene camera fit. Initial-image-only ROI fixes for411/435blue and483wood recorded inprotocol. Initial detection/reconstruction montage preserved. Positions remain image estimates, not surveyed3D ground truth.
- Each new scene: realhuman/hybrid Top+wrist clips, recorded-action replay(current/cumulative), native865 closed-loop(current/cumulative, seed1030).35s/1050physics ticks,50-actionchunks/latest_only,remainingthreshold.2,assumed120ms latency. Wrist response fixed; cumulative adds same historical fingerUV/redmaterial asprior experiment. No physical/default configurations changed, no FSM/forcedreturn/realimage substitution.
- 48 new videos verified350frames/35s, expected640x480or1280x480.16modeltraces verified1050ticks and50-step requests. Browser tested added365/411/531 andold353,10sceneoptions, synchronizedplay,seek10s,camera switch, unavailable1031disabled onnewscenes; screenshot+JSON retained.
- Eight-scene recorded replay:6/8redgrasp+placement+clearance,5/8yellowlift (samephysicalresults bothappearanceconditions).411/507redgraspfailed replay;411realvideo independently inspected anddoesplace, while411model doesreachyellow.
- Eight-scene native865 current:6/8redgrasp,3/8placement+clearance,3/8yellowlift(365,411,531). Cumulative:6/8redgrasp,5/8placement+clearance,4/8yellowlift(365,411,435,531);507cumulativeclearsredbutdoesnotapproachyellow.389/459nograsp;483graspsbutdoesnotplacewithin35s.
- Clearance metric is rise8cm anddistance>10cm afterplacement, NOT exactobservepose. Placement isstableblockcenterinsidegoal; not fullfootprint/stackcompletion. Singleseed/shortdiagnostic, notrobustsuccessrate nor5stackevaluation. Old353/372 hadper-scenecamera calibration, so aggregateold+new notcontrolledsinglecohort. No default promotion basedonthisrun.

## 2026-11-14 — Extend all10 frozen native865 scenes to90seconds

- User requested inference duration1min30sec. Completed20runs:10episodes353/372/365/389/411/435/459/483/507/531 × current/cumulative, seed1030. Samecamera/joints/layout/physics/wristresponse/model,50chunks/latestonly,remainingthreshold.2,assumed120ms.
- Sources in `src/lerobot/grad_project/simulation/extend_recorded_{rollouts,references,viewer}.py` and `verify_extended_recorded_rollouts.py`. Artifacts `var/sim/extended90_20261114/`. Existing35s runs/videos retained.
- Prefix reconstruction: replay saved policychunks through originalAsyncLiveRollout, preserving physicsintegration andqueues. For1050ticks/run, every native state and blockposition matched oldtrace EXACTLY(maxerrors0); commands andrequeststates matched. AdvanceCPU torch.Generator seed1030 byrandn(1,50,32) oncepercachedrequest, then fresh865 predictions until2700ticks withoutreset. Checkpointn_obs_steps1,rtcnone; sample_actions builds percallKVcache. Noimage substitution/FSM/forcedrecovery added.
- Videos losslessly concatenate original350frames plusfresh550frames. All20verified900frames/90seconds/1280x480 andfullFFmpegdecode,2700traceticks. Actualreference20clips decoded through actualepisodeend60.4–70s, withoutpaddingorfollowingepisodeleakage. UI usescurrent sim asclock inmodelmode, holds actualfinalframe with explicitendnotice, continues bothsimsvideos. Replaymode remains35s. Defaultmodelmode90s;1031disabledfor90s;35soption retained.
- Browser checks:seek80s(sim80,actual65.78),bothsimsvideoscontinuepastactualend,seek75/cameraswitch,35smodeclamp34.9,andoldreplay retained. URL `http://localhost:8882/real_sim_compare/?mode=model&duration=90&episode=459&camera=top`. Backups/index_before_90s.html, browserpreview/verificationJSON retained.
- Same10cases current35→90: redgrasp8→9;redplaced5→7;clearance4→6;yellowapproachafterredplacement4→6;yellowbilateralliftafterredplacement4→6. Cumulative:8→9;6→7;5→5;4→5;4→4.
- Lateprogress examples:current435redplaced35.5s/yellowlift43.17s;current459redgrasp46.97s/placed53.6s/yellowlift69.5s/wood84.13s. Current365allfivecolourlift events inclblue85.77s; NOTclaimedcompletedfive-stack.372bothstillnoyellow;389bothnoredgrasp90s.483liftsyellowlate(current53.27/cumulative41.9)butrednotverifiedplacedingoal; therefore sequentialyellowmetricremainsnull. UIlabelsnowexplicitlyconditionyellowmetrics onredplacement;independentcolourlifttimesstoredseparately.
- Interpretation:35swasinsufficient toobserve some lateprogress/recovery. This is notcausalvalidation ofHILtraining, and longerdeadline doesnotresolveallscenes. Clearance isnotexactobservepose; colourlift isnotcorrectplacementorstackstability. Singleseeddiagnostic10scenes,mixedhistoricalper-scenecalibration,notformalrealsuccessrate. No simulatorphysicaldefaultorcheckpointpromotion.


## 2026-11-15 — Ten random layouts, native865 Task1/Task2 paired90s rollouts

- User requested approximately10random block layouts and both tasks with the865checkpoint, plus a comparison page. Completed all20fresh native closed-loop runs,90s/2700ticks each; no cached action prefix, dataset-image input, FSM, forced return, snapping, or training. Reset environment and policy noise before each task. No simulator defaults were changed.
- Source: `src/lerobot/grad_project/simulation/random_task_rollouts.py`, `random_task_viewer.html`, `verify_random_task_rollouts.py`. Artifacts: `var/sim/random_tasks_20261115/`. Local page `http://localhost:8882/random_tasks/`, served by an additional symlink in the existing8882report root. Previous comparisons retained.
- Frozen current configuration: `joint_wrist_bundle_fixedmasks_20261113/ep353/scene.xml` and config, fixed wrist photometric response, recorded353initial observation pose, pinned865snapshot `eb236b515e2cc0e1e8d479d455aa733ec9eaaca9`. Explicit pad/block contact friction0.5. Two local worker processes, no physical hardware. Existing active.env absent; frozen artifacts and user-authorized865 were used.
- Layoutseed20261115, policy noise1030 for every trial. Sampled centers X0.095–0.33m,Y−0.22–0.22m, radius<=0.335m from robotbaseXY; yaw uniform±90deg. Centers>=75mm apart, target interior+border+block clearance excluded. Every block corner projects insideTop with12pxmargin. Position-only pad-center IK residual<=2mm within modeljointlimits. This is a geometric reach screen, NOT a collision-free grasp/path guarantee. Initial contacts checked for penetration>1mm and initial montage visually reviewed. All10layouts fixed before inference; no filtering by outcomes.
- Task1/Task2 use the same50-action/latest_only queues, remainingthreshold0.2(request after80% consumed), assumed lumped120ms response,30Hzcontrol and600Hzphysics. Exact prompts stored inprotocol. First observation camera hashes and native states verified IDENTICAL for all10paired tasks; task strings differed as intended. Source/calibration/layout hashes retained and verified.
- Measurement definitions are explicit in the page: lift means bilateral finger contact with blockcenterZ>35mm for10ticks. Separate placement requires full rotated block footprint inside the20x10cm goal, direct tablecontact, no fingercontact,5seconds with<3mmposition span. Best simultaneous count is sampled every0.5s over5s windows. This is stricter than the earlier red-center-inside metric and is not directly comparable to that metric, nor independently calibrated color-slot accuracy. Task2 stable ordered tower requires redtable support insidegoal, red/yellow/wood/green/blue contact chain, adjacentXYdistance<25mm,dZ12–28mm,no fingercontact,5swith<3mmspan. No full official180/300s evaluation or realrobot performance claim.
- Task1 per-layout lifted colors: [5,3,3,2,5,2,5,4,3,5]; four cases(1,5,7,10)lift allfive. Best stable separate counts [3,0,2,1,2,2,2,3,1,2]; nofive separated placements under this conservative definition. Some blocks overlap/stand or lie outsidegoal.
- Task2 lifted colors [4,3,1,3,4,3,3,3,2,4]. Best stable ordered towers [1,1,0,2,2,3,2,2,1,2]; layout6holds red/yellow/wood3stack, nofive-stack andnobluelift. All20runs lift red at least once. These are single-noiseseed90s simulation diagnostics, not robust policy success estimates.
- Verification passed: all20videos fullFFmpegdecode,900frames/90s/1280x480; all20traces2700ticks with finite states/actions and50x6chunks; recomputed metrics identical; source/layout hashes unchanged. `results.json`, `results.csv`, `summary.json`, `verification.json` saved.
- Browser checked all10options/table rows, paired synchronized playback,80sseek, Top/Wrist/combinedcrop, layout6→10 switching,2x synchronized playback. Screenshots and two browser verification JSONs retained. BlobURL media avoids existing SimpleHTTP byte-range limitation. Page offers initial-layout montage, two-task opacity overlay, video links and result table. Native jobs and temporary headless browsers exited normally; report server left running.


## 2026-11-15 — Shadow / surface lighting comparison at12recordedposes

- User suspected weak depth cues and asked for shading closer to real Top/Wrist videos. Found frozen scene worldlight castshadow=false,diffuse0.1; headlight ambient0.65,diffuse0.25. Used existing actual ep353/372 frames and exact corresponding reconstructed poses (12poses,2cameras). These are static reconstructions, not policy rollouts.
- Sources `src/lerobot/grad_project/simulation/shadow_comparison.py` and `.html`; artifacts `var/sim/shadow_comparison_20261115/`; page `http://localhost:8882/shadow_compare/`. Geometry/material/camera/actuator/contact settings and wrist camera response held fixed;8episode/condition invariant comparisons passed. No active default or prior random-rollout source changed.
- Firstpass5shadowlights produced distinct dark layered arm shadows unlike dataset; retained under `shadow_comparison_firstpass_20261115`, not selected. Revised candidates: (1)original illumination with10%world shadow; (2)ambient.55/headlight.15/world.30,ofwhich.08casts shadows; (3)ambient.40/headlight.10/world.50,ofwhich.10casts shadows. Soft candidates average8same-pose renders with5lights sampling40directions on a deterministic ceiling disk. Unshadowed diffuse fill retains surface illumination. XML alone doesnot reproduce40direction accumulation; script renderer required, with extra renderingcost. No real pixels pasted into sim.
- Photometric check on fixed common white-paper mask across12poses: Top RGBMAE current37.81,shadow_only36.37,soft34.37,relief33.71; Wrist9.89,11.21,11.01,11.71 respectively. This isnot uniform image improvement anddoesnot measuredepth orpolicyquality. Real paper illumination variation, printed surface texture, specularity and residual geometry mismatch remain. No claim of exactlighting recovery or improvedreturn/grasp.
- All120reference/candidatePNGimages decoded640x480. Browser verified12sceneoptions,3candidates,6Top/Wrist/stage combinations and opacity canvas change; screenshots+verificationJSON retained. Linkfrom existing8882reportserver added; no external publishing.

## 2026-11-15 — Native865 soft-light performance comparison, 40 matched trials

- User requested performance verification after the soft shadow candidate. Added `simulation/shadow_task_rollouts.py`, `shadow_task_viewer.html`, `verify_shadow_task_rollouts.py`, and `audit_shadow_placement_orientation.py`. Outputs `var/sim/shadow_tasks_20261115/`; comparison page `http://localhost:8882/shadow_tasks/`. No live/default scene, camera, physical parameter or model weights changed.
- Same frozen10random layouts from `random_tasks_20261115`, same865snapshot/noise1030, prompts,50chunk/latest_only, remainingthreshold0.2, fixed simulated120ms latency,30Hzcontrol,600Hzphysics,90seconds. Both current and soft conditions newly executed on GPU EGL (40runs). Historical OSMesa baseline deliberately not used as primary control: static EGL/OSMesa RGB differences were small but nonzero (soft TopMAE.308/Wrist.379, current.071/.062), potentially affecting long closed-loop behavior.
- Soft lighting exactly follows prior candidate: headlight ambient.55/diffuse.15; unshadowed directional fill.22; five shadow lights totaling.08, eight deterministic renders spanning40directions, average then fixed wrist response. `mj_camlight` updates lights without an extra dynamics pass. Cache only within unchanged physics tick. OSMesa static outputs matched prior candidate pixel-exactly. Geometry/material/camera/actuator/contact arrays checked identical.90second same-command replay through current/soft physics matched everyqpos/qvel andcontactcount exactly; this replay was an isolation check, not a performance trial.
- Added worker locks after first worker began to prevent queued/parallel worker1 duplication; only scheduling changed. Source/calibration/layout hashes frozen and verified. Rendering/inference wall time does not advance simulatedtime, so this compares visual inputs at assumed120ms latency, not live rendering throughput.
- Task1 original metric (full rotated footprint insidegoal, tablecontact, nofingers,5seconds stable; allows standing/tilted blocks): current perlayout [3,2,2,2,2,0,2,2,1,1], soft [4,2,1,3,1,5,4,4,2,3]. Mean maximum1.7→2.9;7improve/1tie/2worse. Final5second mean1.1→2.4. Layout6 soft has5inside but several stand/tilt, so NOT a complete correct-slot task success.
- Secondary orientation diagnostic added AFTER visually finding side-standing blocks in layout6: replay all20Task1 saved command sequences, verify every recorded native state and blockposition EXACT, obtain CADcuboid normal tilt. Require <=15degrees throughout the same5second placementwindow, preserve original metrics separately. Flat stable maxima current [3,1,1,1,1,0,2,1,1,1], soft [3,2,1,2,1,2,2,2,1,1]: mean1.2→1.7;4improve/6tie/0worse. Finalflat means.8→1.4. Neithercondition has5flat placements. Still does not score independently measured color-specific slot accuracy. Saved `orientation_audit.json` explicitly labels this post-observation supplementary criterion.
- Task2 ordered5second stable tower current [2,0,2,2,2,1,2,3,1,0], soft [2,0,1,2,1,1,2,0,2,1]. Meanmaximum1.5→1.2;2improve/5tie/3worse. Finaltowermeans1.3→1.2. No5tower eithercondition. Task1 percolor lift counts current10/9/8/4/4,soft10/10/10/6/7;Task2current9/8/5/0/0,soft10/8/7/2/0. Lifting alone isnot placement/stack completion.
- Verification:40videos fully decoded900frames/90seconds/1280x480;40traces2700ticks,finite50x6chunks;metrics recomputed identical;all initial native states matchcase manifests. InitialTophashes match betweenTask1/2 for eachcondition, but soft Wrist initialhashes differ in layouts2/4/5/9/10. Original byte-identity assertion failed; retained this as a FALSE check with mismatch details, not silently passed. Repeated same-pose layout2 EGL tests reproduced tiny nondeterministic rasterization differences (8repeat finalmax1intensity in1–3channels;16repeat decomposition rawaverage max1, gainexact, finalmax1). These probes do not reconstruct every original differing frame. `renderer_repeat_check.json`, `render_rounding_diagnosis.json`, andverificationJSON retain evidence; page discloses limited pixel reproducibility. No claim of pixel-exact task pairs or statistically established improvement.
- Interpretation: this single-seed10layout90second simulation pilot shows partial Task1 placement benefit but worse Task2 stable stacking onaverage. Soft illumination not promoted as general default or realrobot improvement. Original180/300second evaluation, correctslots, realenvironment transfer and multi-seed robustness remain untested here.
- Browser verified10layout/2task selectors, both cameras/combined crop, synchronized1x/2xplay,80/85second seeking, layout6Task1 at63s, final40/40summary andflat-orientation values. Screenshots andbrowser verificationJSONs retained. All three inference workers andorientation audit exited0; temporaryheadless browser closed; existing8882server remains available.


## 2026-11-15 — Wrist block size counterfactual diagnosis
User requested isolating distance, FOV and joint-conversion causes. Added `src/lerobot/grad_project/simulation/diagnose_wrist_scale.py`; artifacts `var/sim/wrist_scale_diagnosis_20261115/`, viewer http://localhost:8882/wrist_scale/. No active scene/config/model changed. Size-only fits at ep353 f356 and ep372 f384, checked in 12 historical poses (not unseen validation). Block fixed 4x4x2cm; same frozen response profile; segmentation multisampling disabled consistently.
Baseline late-release visible size error20.17%; FOVdelta-7.814deg ->4.03%, but goal reprojection6.19->49.71px and finger boundary7.75->17.02px. Camera optical-forward24.394mm ->1.57% sizeerror, but goal38.97px and finger27.61px. Pitch-axis offsetdelta[2.126,2.703,1.353]deg ->3.80% visible sizeerror, but goal46.33px and maximum CAD floor penetration17.65mm (baseline0.71mm); late block partly cropped. Raising redblock25.77mm is deliberately nonphysical floor-resting control, not a deployable calibration.
Conclusion: image size alone does not establish an actual camera distance discrepancy. None of these size-only candidate changes reconciles the whole image; this is not exhaustive proof against camera/joint contributions, nor unique root-cause identification. Unknown actual camera extrinsics/intrinsics and inferred flat block pose remain coupled. Do not deploy these candidates or call them physically measured offsets. 72 images decoded;60 metric rows; nonjoint fitted projected box vs visible render sizes agree within0.943px. Joint clipping differences retained rather than discarded. Earlier incomplete GPU-ID-render attempt and pre-mask-refinement outputs kept separately; final artifact is unsuffixed directory.


## 2026-11-15 — Constrained multiview wrist fit, fixed physical block dimensions
User authorized joint multiview correction. Added `src/lerobot/grad_project/simulation/fit_wrist_multiview.py`; artifacts `var/sim/wrist_multiview_constrained_20261115/`, viewer http://localhost:8882/wrist_multiview/. Existing baseline/defaults unchanged. No physical robot, policy inference or training.
First re-estimated red XY/yaw using Top-only segmentation (all10noninitial frames; centreZ10.1mm, dimensions4x4x2cm, flat support fixed). Then shared joint5offset/cameraXYZrotation/FOV optimization on six predeclared frames:353[0,119,311,356],372[0,148]; check353[326,341],372[339,354,369,384]. Check Top images participate in per-frame scene reconstruction; check wrist/goal not used in new camera/joint optimizer. Historical baseline had already used both episodes, so this is not unseen evaluation.
777Powell evaluations, stage-balanced160x120 silhouettes+goal+floor/block penalties; independent320x240 reporting. Fit loss8.850->7.749; offsets delta[-.2257,.2569,-.3476,-.1537,.2278]deg; camera delta[-.0254,.0490,-.6576]mm; local rotvec[-.1671,.0638,-.2238]deg; fovy+.2080deg. Fit-objective improvement partly reduces CAD/block overlap, does not establish better full appearance.
Check6mean(before/top-only/jointcamera): wristredboundary25.93/22.15/23.95px; blockcentre32.57/19.55/26.64px; blocksize18.22/17.88/18.03%; goal7.13/7.13/10.19px. Specific user image372384 retains22.58%sizeerror afterjointcamera vs22.67%before. Jointcamera candidate NOT adopted: essentially no size improvement and worse check goal alignment. Top-only reconstruction useful for stored scenes, not a universal rollout correction.
Verified96images decode640x480;12serializedscene resets reproduce in-memory joint/camera/worldgeom to1e-12; state roundtrip1e-5; unchanged physicalblockdims/height, meshes/materialphysics arrays; original config/XMLSHA256unchanged. MaxcandidateCADfloor penetration0.812mm, blockoverlap1.137mm; these vertex metrics are not contact/rollout validation. Split/fit fields in exportedmanifest synchronized. Browser comparison includes real/before/top-only/after and opacity overlay.

## 2026-11-15 — Raw wrist frames, straight lines and fixed-size cross-view check
Added `simulation/audit_wrist_image_geometry.py`; outputs `var/sim/wrist_image_geometry_audit_20261115/`, page http://localhost:8882/image_geometry/. Existing deployed camera/joint/physics settings unchanged; no rollout or training.
Re-decoded 32 images from original AV1 videos, 640x480/SAR1:1/30fps; all24 previously used reference images pixel-identical, all12 stored native states identical to parquet. This excludes crop/stretch in the comparison extraction, not unknown historical camera firmware processing.
Tape edge extraction:17 visible line segments,9fit/8check. Initial overly broad purple mask left2lines; corrected dark-tape rejection. Visual review then found red-block boundary contamination on353311; explicitly masked red occlusions before final measurement. Preliminary k1.1226 and2.4%size-effect mentioned during progress are superseded. Final single-k1 fit .01904; fit straightness RMS.80195->.80118px, check.44688->.44542px. Correcting real redmask changes mean visible size -.392%/-.415% for353356/372384. Nominal focal/principal fixed, no tangential/k2 estimates; not a full lens calibration, no adoption or proof of zero distortion.
Manual EP372 F420 Top red TOP FACE and 20x10cm goal annotations retained. Floor homography gives apparent top-face edges35.8–38.5mm but elevated face parallax and roughly2px annotation sensitivity prevent treating these as physical size measurements. Whole cuboid silhouette cannot be used as top-face dimensions; original real/sim silhouette appearance comparisons remain valid as appearance metrics.
Independent same-frame cross-view test: fixed40x40x20mm block, centerZ10.1mm; fitted onlyXY/yaw from Top top-face corners, with current camera/joint mapping and recorded F420state fixed. Wrist annotation excluded from fitting. TopcornerRMS2.916px; wristcornerRMS4.977px, center4.461px, mean top-face edge79.034px predicted vs77.926px annotated (+1.423%). Saved real images with actual green/projected orange quadrilaterals. Single manually marked post-release frame, not unseen validation or exact calibration. Shows at least one withdrawn-arm pose can reconcile block scale across cameras; does NOT identify unique cause of remaining near-release mismatch. Near-release prior22% silhouette error and F4201.4% top-face error are different metrics/poses, not a before-after improvement.
Verified source AST, 7 report images decode, raw state equality; local HTTP200. No automatic lens/camera/joint correction promoted. Next causal question remains close-range pose-dependent camera/kinematic mapping versus the inferred flat block height/tilt, requiring additional independent geometry evidence.


## 2026-11-15 — Direct wrist-camera world inclination and pitch-isolation check
User hypothesized simulated camera stays floor-normal during descent whereas real mount is oblique. Added `simulation/check_wrist_inclination.py`, artifacts `var/sim/wrist_inclination_check_20261115/`, viewer http://localhost:8882/wrist_inclination/. At recorded poses the baseline is already oblique:353release31124.37deg,35620.59deg;372release33914.52deg,38413.74deg from DOWNWARD VERTICAL (0=opticalaxisvertical/sensorplaneparallelfloor). Camera is rigidly attached to gripper and worldrotation equals parentrotation times localrotation to1e-12; no floor-facing auto-orientation. Actual real-camera angle remains unmeasured.
Isolated local-camera-X pitch -10,-5,0,+5,+10deg and nativewristflex +/-5deg across12recordedposes; camera pitch leaves opticalcentre/FOV/state/blocks fixed; wristflex changes camera positionandorientation together. Baseline all8release means: redsizeerror18.57%,centre30.46px,fingerboundary7.42px,goal5.79px. Moreoblique mount-5deg:17.33%,40.89px,24.35px,52.37px respectively. Userimage372384baseline13.74deg,size22.67%,centre33.05px,goal5.33px; moreoblique18.67deg,size20.67%,centre23.01px,goal48.26px. Therefore isolated pitch change does not reconcile full image; does not prove real mount angle correct or rule out coupled calibration errors. Wristflex+5 decreases sizeerror but worsensgoal and hasmax2.289mmCADfloorpenetration across12. No deployment/policyrun.96images decoded640x480;84metrics;rigidcamera/position/FOV/sourcehashinvariants passed.

## 2026-11-16 — Fixed-scene camera-motion tracking after release
User authorized following the stationary-block/moving-arm interval. Added `simulation/check_stationary_camera_motion.py`, artifacts `var/sim/stationary_camera_motion_20261116/`, page http://localhost:8882/stationary_motion/. Original865 episodes353frames350–410(anchor356),372frames378–430(anchor384), exact parquet observation.state. Four raw clips re-decoded from original videos; anchor images pixel-identical to previous verified references. No per-frame object fitting, rollout, training, default camera/joint/physics edits.
Top persistent texture points after anchor:353block6/goal9,372block9/goal3. Max norm of median block displacement minus median goal displacement .418/.468px. Approximate image-plane stationarity, not a 3D pose or millimetre measurement. Wrist points tracked with pyramidalLK, adjacent forward/back error<.6px and semantic neighborhood gating. Later full-chain reverse check found some drift; added secondary2px gate rejecting entire tracks (353block2/goal1,372block4/goal1) and retained pre-filter metrics. Final endpoint reverse RMS/max:353block .633/.767px,goal .667/.900;372block .892/1.214,goal .757/.971. Independent SIFT matching exploration had insufficient/spatially degenerate matches and was not used as validation. Surviving late block features cluster near bottom; whole-face deformation remains unmeasured.
Each feature world coordinate inferred ONCE from reference image ray intersecting assumed constant plane(blocktop20.1mm,goal.3mm), then held fixed while recorded joints drive FK camera projection. This is an anchored motion test, NOT absolute object-pose metrology or resized block rendering. Anchor reprojection<1e-8px by construction. Require>=3tracked points; all lag candidates use same tracks, frame-equal RMS. Final353 block357–410(54frames)16.93px,goal357–372(16frames)11.56px;372block385–430(46)35.07px,goal385–415(31)27.26px. Different support intervals mean direct block-vs-goal magnitude is not a controlled contrast.
Time-shift sweep image t vs interpolated state t+lag,[-6,+6]frames in.5steps.353blockbest−2.5frames13.51px,goal−5frames8.87px.372blockbest−4frames30.77px,goal−6frames20.17px(boundary, not identified latency).353-selected shifts applied372: block31.07px,goal20.82px. Same-interval minima are diagnostic fits, not validated latency correction; no runtime delay adopted. Residual for stationary goal supports a camera/kinematics/timing image-motion mismatch beyond block-only geometry, but does not isolate mount/intrinsics/joint conversion/rolling shutter/feature errors.
Two side-by-side videos show REAL Top left and REAL wrist right with actual tracks(greenblock/cyangoal) vs orange FK crosses. Explicitly not policy simulation or simulated RGB. Sixvideos fully decoded61/53frames; metric recomputation, sourceAST, unchanged frozen XML/config hashes, fixed-anchor reprojection and retained endpoint-cycle checks passed. Browser video dimensions/durations and both0.25xbuttons passed; test browser closed. All values in pixels, no claimed task performance gain.

## 2026-11-16 — Separate close-range block pose and joint-offset explanations
User requested the next diagnostic. Added `simulation/diagnose_close_block_pose.py`, artifacts `var/sim/close_block_pose_diagnosis_20261116/`, viewer http://localhost:8882/close_block_pose/. Three recorded frames:353356,372384 near release,372420 withdrawn arm. All blocks fixed40x40x20mm, cameras frozen. No default/runtime edits, policy inference, training or physical movement.
Manually marked visible4x4cm broad-face corners. IPPE initializations refined by LM, camera/world projection equivalence asserted. Initial nonzero-plane IPPE attempt produced reversed projections with >200pxRMS and was rejected; retained under `_invalid_ippe_nonzero_plane/INVALID.txt`. Final uses explicit zero plane and converts face-origin back to cuboid centre. Refinement can collapse both planar solutions to same pose; alternatives retained, no uniqueness claim.
Free block pose fits near wrist corners to4.11/2.93pxRMS but requires bottom15.34/16.83mm above floor. Uniform±2px corner perturbations100samples give empirical sensitivity14.30–16.05/16.12–17.47mm, NOT confidence intervals or physical height measurements. Far420 best fit bottom−12.02mm, sensitivity−20.57..−4.29mm, demonstrates weak depth inference and/or calibration/annotation inconsistency at distance. These are not deployable poses.
Floor-supported fit (lowest vertex0.1mm, XYZ orientation/XY optimized from5starts) gives near tilt22.99/23.57deg and cornerRMS12.36/19.51px. Touching at a corner is NOT static stability; no physics settle used. Far supportedtilt3.21deg/RMS1.84px. Top independent visible redmaskIoU for baseline/free/supported:353356 .722/.566/.623;372384 .765/.725/.728. WristIoU .742/.939/.859 and .635/.931/.771. Thus wrist appearance improvement alone does not validate block pose, and free pose worsens Top agreement.
Shared first5 joint-offset-only fit on two near frames, fixed Top-derived block poses/camera/jaw. Unguarded offsets[.5783,5.3275,.3867,-1.0858,3.7433]deg; near cornerRMS24.28->9.04 and40.03->8.09px but far4204.98->27.08px. With fresh tape-edge and CAD-floor penalties offsets[.5966,7.5591,-2.8882,1.7282,3.3490]deg; nearRMS9.56/8.41px, goal errors.607->1.400 and6.646->2.963px; farcorner4.98->43.02px and goal15.16->46.95px. These higher-dimensional visual fits do not identify physical offsets; far pose withheld from new fit but historical calibration used these episodes. Candidate rejected.
41JPEGs decoded,15 rendered metric rows, sourceAST, fixed blockdimensions/support heights and unchanged frozen config/XML hashes verified. Camera arrays/geom sizes unchanged across render conditions. Browser69images and opacity slider0.5 verified; temporary browser closed. Source config use_degrees defaultsTrue and simulation first5 degree conversion inspected; no demonstrated degree/normalization error. Remaining cause unresolved: pose-dependent kinematic/camera mapping, block pose, timing and approximate annotations remain confounded. Useful next isolation is a verified stationary-block interval with moving arm, to test camera trajectory against recorded joints without refitting block pose every frame.


## 2026-11-16 — Twenty COMPLETE five-block recorded-action physics replays
User explicitly requested checking ALL five blocks, Task1 andTask2, about20 demonstrations, not another35s/red-only comparison. Added simulation/full_expert_replay.py, report_full_expert_replay.py, check_full_replay_task1_boundaries.py. Outputs var/sim/full_expert_replay_20261116; viewer http://localhost:8882/full_expert_replay/?episode=353. No model inference/training, hardware motion, canonical config edits or deployed GUI changes.
Predeclared evenly spaced full original865 episodes Task1[0,39,78,117,156,196,235,274,313,352],Task2[353,378,402,427,451,476,500,525,549,574]; folder865_original_task2_data_20261017 contains both tasks. Excluded later short placement-only additions. Full original action tapes41.17–69.87s at30Hz, then5s holding final command for stability verification. Recorded observation.state used ONCE at initialization; no subsequent state forcing, snapping, attachment, automatic release or teacher forcing. Physics600Hz20substeps, fixed frozen joint_wrist_bundle_fixedmasks_20261113/ep353 XML/config for ALL20, friction0.5, current wrist response for rendered videos only.
Initial layouts reconstructed from frame0 Top known40x40x20mm cuboids; same fixedcamera, multistart rectangle fitting. Manual initial-only ROI review before any physics run: navy block mistaken for robot/base or black tape, resolved with per-episode ROI and saturation>=100;574wood/yellow separated by ROI. All20 retained. Residual initial silhouette fit maxima10.72px(39wood); approximate 3D layout, NOT surveyed ground truth. Task1 actual last-frame color positions estimated likewise (39wood residual13.5px), references not exact slot metrology. Actual final images reviewed: all20 original demonstrations visually complete.
Task1 bilateral lifts37/50, all5lift4/10. Strict FULL footprint inside target+flat+table support+no fingers+5sstable gives0/10complete; this strict criterion is tighter than task rules and original visual placements. Explicit SECONDARY boundary audit permits up to20mm full oriented extent crossing (per project graduation requirements): 5block placement3/10[117,196,352], of which allflat2/10[117,352];196green/blue remain tilted. Per-episode boundary counts[4,4,4,5,3,5,3,2,0,5]; flatcounts[3,4,3,5,3,3,2,1,0,5]. All5 within image-reference slots at10/15/20mm:0/10each; numerical small margins are uncertain because references are image-derived. Do NOT equate strict containment failure with complete task failure. Broad-face symmetry correction uses min(theta,180-theta)<=15deg; raw directed normals retained, pre-fix derived results archived; no trajectories changed.
Task2 bilateral lifts44/50, all5lift7/10. Ordered5block contacting flat tower maintained5s in3/10[353,402,451]. Stability confirmation times68.03/72.03/69.30s include added last-command hold; tapes end65.8/69.87/67.27s respectively. No5s-confirmed full success entirely within original tape (release-to-end is shorter); tower is completed during tape and checked through hold. Any-color supported stable tower max heights[5,2,5,4,5,4,4,4,4,2]; do not confuse ordered-prefix depth with actual tower height. E.g427 omitsgreen,476 omitsred,500 omitswood,549 omitsyellow.525reaches4stable but ends3(red/yellow/wood);574reaches2butends1. Primary fullsuccess all5 still3/10.
Supplementary exact-command CPU reruns gathered oriented extents/actual block contact graphs without rendering; robot and block states match saved original trajectories exactly(maxdifference0) for all20. Complete action arrays checked byte-value-equal, framecounts and150hold steps verified, all60videos fully decoded, reference first frames match source snapshots within compressionMAE<4. Metrics recalculated, finite states, calibration/layout hashes fixed, synthetic stable/tilt/motion/duration cases and AST verified. Browser20selectors/rows, reference+sim full-video loading, seeking20s, playback and0.25speed tested353/117/574; testbrowserclosed. Total artifacts~256MB.
Conclusion: some complete expert tapes DO reproduce full5stack; simulator is not uniformly faithful, especially Task1 placement/grasp. These results are NOT865 model success rates or PCGrad evidence. Camera RGB appearance cannot directly cause failure in ACTION-only replays (camera calibration can affect initial reconstructed layout). Root contribution of native joint mapping, initial layout and contacts remains unresolved; no new parameter tuning was performed to improve this20-episode result.


## 2026-11-16 LIBERO initial environment setup

User requested setup for public bowl-to-plate / bowl-to-stove experiments. No long training, optimizer updates, or SO-101 configuration changes. flowvla environment: hf-libero 0.1.4, robosuite 1.4.0, MuJoCo 3.8.1. Official assets revision 0b3ea86be5fe169d0fd036ae63d1070ec09e90f6 restored to ~/.cache/libero/assets; project-specific LIBERO_CONFIG_PATH generated under var/libero/setup_check/config. Goal task IDs 8 (plate), 1 (stove) passed 2 initial states each, 2-camera rendering, 40 vertical-motion commands, finite state and >1 mm motion checks.

Public HuggingFaceVLA/libero revision 86958911c0f959db2bbbdb107eb3e17c5f9c798e metadata lists plate 49 episodes / 4563 frames and stove 48 / 4854. Found published data/file_index mismatch: episode 379 points to file-025 (actually episodes 61–63); actual episode 379 is file-146, 392 is file-148. Resolved these 2 samples using remote Parquet footer ranges; frame counts/global indices/task IDs verified. Full 97-episode selection is NOT yet downloaded or repaired. Initially metadata-selected files retained as public cached data, not training input.

Scripts: simulation/libero_setup_check.py, simulation/libero_policy_check.py and project/scripts/tools/check_libero_{setup,policy}.sh. Public episodes 379 and 392 exported to preview. Cached smolvla_base revision d9f33c94a60fb382c90dea2164c96845bd955e28 missing config.json restored. Adapted inputs to 2 images + 8D state, output 7D; real batch 2 -> (2,50,7), finite training loss and 492 gradient tensors, BF16 autocast full-FT backward, peak allocation ~2.96 GiB. No optimizer step/checkpoint. Uses public full-dataset normalization ONLY for smoke; research training must recompute stats on chosen training split. Existing Transformers pad-token warning still emitted, not a runtime failure in this check.

Evidence: var/libero/setup_check/{report,dataset_report,policy_report,setup_summary}.json; var/libero/pair_manifest.json. Preview localhost:8891 binds loopback only. These are setup checks, not policy success-rate or interference results.


## 2026-11-16 LIBERO-90 selected pair: native data, pilot, baseline queue

User explicitly selected KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate (suite task 14) and KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl (17). Downloaded exact two original HDF5 demos from yifengzhu-hf/LIBERO-datasets@f13aa24a3da8c43c7225569f28c562979fa0e35a, SHA256 in var/libero90_pair/manifest.json. 50 episodes each, A 5393 / B 5730 frames, native 20 Hz, 128x128 two cameras, state8/action7. Original recorded relative OSC_POSE actions retained; raw images rotated180 at both training and evaluation. Official benchmark prompt targets BACK bowl, matching goal bowl_3; stale BDDL free-text FRONT is recorded but not used as model prompt.

Deterministic per-task 45/5 episode train/validation splits. Common normalization from train episodes only. Chunk-end masks verified for every episode; train/val frame disjointness and joint exact8+8 batch confirmed. Six native action replays (demos0,24,49/task), only initial state restored, no state forcing thereafter: 6/6 reach official success, 5/6 remain successful at last recorded command (B49 loses predicate after earlier success). Initial raw-camera identity match best among four flips, MAE roughly2–6 intensity units.

New isolated scripts under grad_project/training/libero_pair_data.py, prepare_libero_pair.py, train_libero_pair.py and simulation/libero_pair_replay.py, evaluate_libero_pair.py. Pilot full FT batch16 FP32 master/BF16 autocast,200steps LR2e-5,warmup20,50chunk/10executed, no PCGrad/RWFM/augmentation, public smolvla_base same pinned revision as setup. Actual weights changed max0.00104 in action output projection. Peak allocated20.54GiB, train146.75s; validationA0.5983/B0.6997. Save/reload and closed-loop runtime pass; pilot success0/2 at400steps, not efficacy evidence.

Authorized first baseline stage launched via project/scripts/gpu/train_libero90_baselines.sh: A2500,B2500,joint5000, same base/seed/LR/normalization,16batch and exact8+8 joint,40000 sampled frames per trained task. 45train+5validation/task; no pilot-parent reuse. Sequential final evaluation10fixedinitialstates per trained task (A10,B10,joint20), same inference seeds. One seed/early stage only; convergence and cross-seed interference not established. All logs/checkpoints/protocols under var/libero90_pair; queue PID in baseline_queue.pid, completion marker generated only after full sequence. Page http://localhost:8891/libero90_pair/ contains original6 demos,native6 replay panels,and pilot model rollout link. No SO101 settings changed, no Hub upload.


## 2026-11-16 LIBERO-90 long baseline (fresh start, user authorized)

- Queue: `project/scripts/gpu/train_libero90_long_baselines.sh`; run directory `var/libero90_pair/long_baseline_seed20261116/`.
- Same native pair, 45/5 episode splits per task, common train-only normalization, seed 20261116, public SmolVLA base revision d9f33c94a60fb382c90dea2164c96845bd955e28. Existing short-run weights retained and not used as parents.
- A/B each 10,000 updates (batch 16); joint 20,000 (8 A + 8 B). Matched final task exposure: 160,000 frame samples each (~32.92 A /31.15 B equivalent epochs).
- Full FT, FP32 master weights/BF16 autocast, AdamW 2e-5 peak to1e-6; warmup 1,000 single /2,000 joint. Other model/data settings unchanged. Trainer now records its actual optimizer/scheduler/AMP values in saved config rather than inherited base defaults; no loss or sampler change.
- Save singles every2,500, joint every5,000. After each model finishes, evaluate all4 checkpoints on initial states0..9 per trained task, max400 control steps, chunk50 execute10 (160 total rollouts).
- First short-run final success: A5/10, B4/10, joint A4/10 B5/10; joint middle2,500 A8/10 B4/10. Four paired A regressions (1/4/8/9) were transport/placement failures without direct evidence of switching to B goal. Analysis: `var/libero90_pair/baseline_seed20261116/A_regression_analysis/`.
- This long run is exploratory, one training seed; reused evaluation states are development comparisons, not independent confirmation. Current state must be read from `queue_status.txt`, per-model `status.json`, and completion/failure markers.


## 2026-11-16 Public LIBERO-90 SmolVLA reference prepared (no GPU rollout)

- User authorized download/setup only. Model `alexsuw/smolvla-libero-fewshot-seen-expert-100k`, Hub revision `96b6cfc66acf1c40c1d243961f88bbf13eb9efa9`; weights 906,874,367 bytes, SHA256 `2cd510a594a87580f7368b782ca9b37332c0e5002d807093c759e95fbfb57c88` verified against publisher checksums.
- Local folder `var/libero90_pair/public_reference/alexsuw_seen100k/`; `download_manifest.json`, `prepared.json`, `prepare.log`, original config, suite statistics, and inspected upstream sources retained. No optimizer or dataset videos downloaded.
- Public report: 24/30 across three LIBERO-90 probes, not all 90 tasks and not A/B-specific success. Upstream replay_gate maps black_bowl_plate to task14 (our A); B/stack is not among those probes. This model is a 90-task reference, not an A-only/B-only controlled baseline.
- Separate adapter `src/lerobot/grad_project/simulation/public_libero_reference.py`, launcher `project/scripts/tools/run_public_libero_reference.sh`. Default `prepare` uses CPU only with CUDA hidden. `run` requires explicit invocation, refuses the active long-baseline queue or less than8GiB free VRAM. No queue mutation or automatic run scheduled.
- Preserves source256x256 main/wrist, one LiberoProcessorStep180deg rotation, state8/action7, LIBERO-90 suite MEAN_STD from NVIDIA revision `e5907374380b8f96511957e6ba5582be52a1e179`; wrist key `wrist_image`. Public data gripper0closed/1open is converted to env+1close/-1open with0.5threshold. Six OSC channels retain original unnormalized output. Chunk50, execute10, flow10; BF16 VLM / FP32 expert+projections, no eval autocast, matching upstream loader. Default reference horizon300 (our baseline400); record this difference, do not call scores protocol-matched.
- CPU strict full-state load and pre/post normalization checks passed; gripper endpoints checked. No GPU allocation, policy forward or rollout yet. Runtime LeRobot is the current checkout, not the publisher's pinned version; numerical reproduction remains unverified. Existing A/B/joint long queue continues (last observed A6100/10000 during setup).
- Later manual evaluation command: `bash project/scripts/tools/run_public_libero_reference.sh run`; defaults A/B10 official initial states each, seed20261116+init, fresh environment per rollout, videos/traces/HTML under `public_reference/alexsuw_seen100k/pair_eval`. Existing baseline scripts/checkpoints untouched.


## 2026-11-17 Public SmolVLA100k actual A/B evaluation completed

- User authorized GPU rollout after all long baselines completed. Command: `bash project/scripts/tools/run_public_libero_reference.sh run --max-steps 400 --output var/libero90_pair/public_reference/alexsuw_seen100k/pair_eval_400_20261117`.
- Frozen public weights/source stats validated; native current checkout runtime,256RGBx2,one180degrotation,chunk50/execute10/flow10,mixed BF16VLM+FP32expert,no autocast,original dataset gripper0closed/1open converted to env+1/-1. Official init0..9 for each task,seeds20261116+init,fresh environment per rollout. No training or existing baseline modifications.
- Completed20rollouts without runtime error/OOM: A6/10 (success0,1,3,5,6,9; fail2,4,7,8); B7/10 (success2,3,4,5,7,8,9; fail0,1,6). All successes occurred by300steps;300and400step rates identical. Official first-success predicate, not stable post-release/retreat criterion.
- Comparison finals: local A10k7/10;B10k3/10;joint20kA6/10B5/10. Local intermediate maximaA8/10,B7/10. Public reference trained90tasks; differing dataset,freeze policy,resolution,normalization,gripper handling,seed and inference precision prevent attributing differences to one method. One10episode set/task is exploratory. Public reported24/30 across3probes is not this evaluation.
- Public dataset task strings confirmed exactly via pinned NVIDIA `libero_90/meta/tasks.parquet`: Atextindex0,Btextindex42, corresponding envtask14/17. All20action traces checked for finite values, binaryenvgripper,success/length consistency;20videos present. Representative A0 frame viewed; pairedmain/wrist image layout valid.
- Results,per-episodeactions,allvideos,plan,andHTML: `var/libero90_pair/public_reference/alexsuw_seen100k/pair_eval_400_20261117/`. Viewer `http://localhost:8891/libero90_pair/public_reference_100k/` verifiedHTTP200, including video. Ready report remains CPU preparation provenance; actual GPU result is evaluation summary.json. No further experiment automatically scheduled.


## 2026-11-17 Public LIBERO A/B goal-confusion audit

- Replayed all20 stored public policy action sequences at identical init0..9 and seeds; no new inference/training. Extracted per-step object XYZ, gripper commands, official correct/other goal predicates. Success trace mismatch0; sampled compressed-video pixel MAE maximum3.208/255. Code: `src/lerobot/grad_project/simulation/analyze_libero_goal_confusion.py`; report-only mode regenerates HTML/JSON without GPU.
- Seven failures visually inspected: Ainit2/4 reach plate but placement fails (final center XY32.3/39.1mm); Ainit7/8 fail to lift/transport (maximum height gain12.2/8.4mm). Binit0/1 reach back bowl but stacking fails (final center XY38.1/46.0mm); Binit6 fails to lift/transport (max7.8mm). No clear switched-goal transport observed; other-goal On predicate false across all20. This does not exclude subtle cross-task bias.
- At first post-lift opening COMMAND, Ainit2/4 error projection along correct-to-other goal is +21.6/+10.6mm; Binit0/1 is -33.5/-40.1mm. These are body-origin XY projections, not physical rim clearances or measured release times. Directional component alone does not establish interference causality.
- Local matched per-task exposure comparison (single/jointsteps):2500/5000 A6vs7 B7vs3;5000/10000 A8vs7 B3vs3;7500/15000 A7vs7 B7vs6;10000/20000 A7vs6 B3vs5. No consistent joint degradation across checkpoints. One seed/10initialstates, correlated checkpoints. Base/data/normalization/exposure/eval states matched, but singlebatch16 versus joint8A+8B and twice joint updates; not every optimizer condition identical. These local models are NOT causal controls for the public90task model, whose matched single-task controls are unavailable.
- Results and failure videos/contact sheets/20trajectories: `var/libero90_pair/public_reference/alexsuw_seen100k/pair_eval_400_20261117/goal_analysis/`. Viewer `http://localhost:8891/libero90_pair/public_reference_100k/goal_analysis/` verified200. Model weights and previous evaluations unchanged; no new training started.


## 2026-11-17 Public SmolVLA matched-state prompt intervention (20 closed-loop runs)

- User authorized option1: same initial scene, A/B prompt swap. Added `src/lerobot/grad_project/simulation/evaluate_libero_prompt_pairs.py`. Uses frozen pinned alexsuw100k reference and its processors; task14 physics/init0..9 for BOTH prompts, seed20261116+init, same flow RNG reset after simulator initialization. Fresh environment/policy cache reset each run. Full400steps at20Hz without task-specific auto reset or early-success termination. Both goal On predicates checked explicitly. BDDL diff confirms same geometry, differences limited to language, objects-of-interest and goal. Canonical B prompt retained despite BDDL language's legacy front/back wording discrepancy.
- All10pairs have identical byte hashes for both initial RGB arrays, every raw robot observation field, and flattened simulator state. All8000actions finite;20videos each400frames. Completed without OOM/error. No retraining or prior-results overwrite.
- Target bowl lift proxy >=20mm for10consecutive steps: A8/10, B10/10. Both-lifted8pairs (init0..6,9); all8 end nearer their individually requested goal than the other goal. Videos/paths show A towards plate, B towards back bowl. No other-goal On event across20rollouts. No evidence of wholesale goal switching in this sample; subtle directional bias remains possible and causal training interference is not tested here.
- Official correct On ever: A6/10, B7/10. Correct On at20s: A6/10, B5/10. Binit0/4 reached official success then lost it; final predicate alone is not a5second stability/retreat criterion. Binit2/5/6 did not achieve official success despite lifting and approaching back bowl. Ainit7/8 failed to transport, whereas B succeeded on those same layouts. Instruction changes can also affect pre-lift motion; the paired-lift subset is descriptive, not an unbiased success-rate estimate.
- Because both prompts use A initial states, B results are a different condition from previous B-native-state evaluation; equal7/10 rates are coincidental, not identical runs. Outputs: `var/libero90_pair/public_reference/alexsuw_seen100k/prompt_pairs_20261117/` (plan,per-stepXYZ/actions,initialfingerprints,summary,20videos,10contactsheets,matched-axisXYplots). Page `http://localhost:8891/libero90_pair/prompt_pairs_20261117/` supports paired playback. No additional training queued.


## 2026-11-17 Matched prompt pair descent-direction audit

- User asked specifically whether motion drifts toward the OTHER task goal. Added `simulation/analyze_libero_directional_drift.py`; CPU analysis of all20 saved real closed-loop XYZ traces, no new model execution/training. Results under `public_reference/alexsuw_seen100k/prompt_pairs_20261117/directional_drift/` (summary,CSV,all20panelcurves,barplot,HTML).
- Signed error = moving bowl minus requested goal body-origin XY projected on INITIAL requested-to-other-goal axis. Positive means other-goal side. Goal translation subtracted; also retained actual bowl/goal motion separately along common plate->back axis. Analysis stops at first placement attempt; Ainit7/8 excluded due no20mm sustained10frame lift, remaining A8/B10 include successes and failures.
- Endpoint = first post-lift open command sustained>=5frames (0.25s), NOT confirmed physical contact-release instant. Short single-frame opening flickers exist. Main interval = interpolated downward crossing of endpoint height+30mm after pre-opening height peak through endpoint. Sensitivity heights10/20/40/60mm all preserve Apositive8/8,Bnegative10/10 signs. Fixed0.5/1s before first open metrics also saved;1s includes transport and reverses A direction, so finding is local descent, not whole transport.
- A8/8 have positive signed change over last30mm: mean+8.70mm,range+2.02..+14.45. Negative error approaching zero is corrective motion, not automatically bias. Two A failures show substantive worsening: init2 +9.08->+21.01mm (delta+11.93); init4 +2.08->+10.72mm (delta+8.64). Other A residuals smaller or opposite-side; endpoint>10mm in2/8.
- B10/10 have negative signed change: mean-21.22mm,range-33.02..-10.50. Binit2/6 retain positive plate-side errors31.4/22.8mm but these decrease from59.7/36.8mm during the measured descent; not progressively pulled toward plate. Endpoint>10mm in2/10, positive worsening>5mm plusendpoint>10mm in0/10.
- Actual bowl displacement (not just moving-target artifact) is toward the common spatial plate->back direction for all18 analyzed descents. This establishes local other-goal-side drift worsening in Ainit2/4, NOT symmetric A/B goal attraction and NOT a causal gradient/multitask interference mechanism. Natural path, grasp pose/contact, and control remain alternative explanations. Geometry uses body origins, not mesh rim clearances.
- Validated translation invariance, signed-error change = signed bowl-motion minus goal-motion, time-window ordering, all20episode coverage. No p-values or frame-as-independent statistics. Viewer: `http://localhost:8891/libero90_pair/prompt_pairs_20261117/directional_drift/`.


## 2026-11-17 Local final single/joint directional comparison (uncensored40rollouts)

- User requested local model bias comparison. Original successes all lacked sustained-open frames because evaluation terminated at first official success. Therefore reran unchanged local A10k/B10k/joint20k checkpoints for400steps20Hz each,10officialinitialstates/task; total40rollouts. Same native128RGB,FP32weights/BF16autocast,chunk50execute10,original normalizers/action[-1,1],seeds20261116+init. No retraining. Code `simulation/evaluate_libero_local_drift.py`; outputs `var/libero90_pair/long_baseline_seed20261116/final_directional_comparison_20261117/`.
- All20within-task single/joint pairs have byte-identical initial camera/robot/simulator-state fingerprints. All40reruns reproduce their original saved action prefixes exactly (max difference0) and all original per-step success flags (mismatch0);400frames/video and16000finiteactions verified. New endpoints add post-success behavior, no resetting on success. A/B themselves retain respective official initial states; not a same-layout A/B prompt experiment.
- Reused exact public descent analyzer: sustained20mm lift10steps; first opening command lasting>=5steps; compare last30mm descent through opening, also10/20/40/60mm and0.5/1s sensitivity. Opening is command proxy, not measured physical release. `simulation/analyze_libero_local_drift.py` generates all metrics,matched curves,endpoint scatter,all20pairedvideos/contact sheets and case2/5focus plots. Separate bowl/target displacement retained.
- A: valid descent single8/10,joint9/10; matched common subset7 IDs0,1,3,4,5,7,9. Other-goal-side endpoint>10mm0/8 vs0/9. Matched signed endpoint means-24.86->-22.69mm; positive-part means0->0; last30mm signed drift+13.19->+12.05mm. Predominantly corrective motion from opposite side, not wrong-goal-side worsening. JointA3opposite-side error worsens while some others improve; no uniform task interference inference.
- B: all10paired eligible. Plate-side endpoint>10mm4/10single vs3/10joint;>20mm2vs3. Positive-part mean8.611->8.720mm (delta+.109); signed mean-8.732->-10.007mm. Last30mm drift mean-13.903->-11.872mm. >5mmgrowth withend>10mm occurs1/10inboth (layout2). No consistent global increase; improvements and regressions coexist.
- B2 firstattempt: single+22.67->+33.97mm (delta+11.30),joint+25.26->+36.34mm(delta+11.08). Confirmed local plateward worsening exists in BOTH single and joint. Sensitivity is phase-specific: last60mm still correcting; last10/20/30/40mm showpositivechange; cannot extrapolate to entire transport.
- B5 endpoint single-17.18mm versusjoint+26.43mm (jointother-goal-side residual appears). Main30mm joint window+37.64->+26.43is corrective, BUT last10mm+17.17->+26.43 (delta+9.26), versus single-9.74->-17.18(delta-7.44). Joint actualmovingbowl shifts6.50mmplateward plus target2.76mmaway, yielding9.26mmrelativeerrorgrowth. This is a specific latephase joint regression, not proof that common training causes a universal interference mechanism. Other examples improve,e.g.B3+21.76->-1.20mm.
- First-success rates remainA7vs6,B3vs5. At20s A6vs6,B3vs2; local jointB0/5/6 lose prior success. OfficialOn/lastframe is not sustained physical-release/retreat criterion. Opposite-goal On events0/40.
- Limits: one trainingseed,10states/task,matchedtaskexposurebutdifferenttaskbatchsize/updatecount;conditionaldescentcoverage7A/10Bpairs;geometrybodyoriginsnotrimclearance;multiplephaseviews exploratory. No global gradient-conflict attribution or extra training scheduled. Viewer `http://localhost:8891/libero90_pair/local_directional_20261117/analysis/`.


## 2026-11-17 Custom slot / stack pilot (robosuite backend for MimicGen)

User accepted building a custom same-scene slot/central-stack pair rather than retargeting SO-101 data. Added simulation/custom_goal_pair.py, collect_custom_goal_pair.py, verify_custom_goal_pair.py and project/scripts/tools/run_custom_goal_pair.sh. Design and pending gates: project/docs/agent-context/custom-goal-pair.md. Uses existing robosuite1.4.0/Panda physics, no dependency upgrades, no MimicGen installation or augmentation yet. Red4x4x2cm, green support5x5x2cm, visual-only20x10cm target region, slot(0.08,-0.065), central support(0.08,0). Two prompts, same scene and exact same grasp/lift prefix. Only one red transfer per episode; not a five-block task.

Pilot var/custom_goal_pair/pilot_v2: 10 seeded red positions x2tasks, 420steps20Hz each; scripted OSC expert success20/20. Success includes oriented footprint, physical support, no gripper contact, final2s stability and >10cm retreat. No object teleport/attachment/state forcing after reset during recording. Ground-truth object positions used only by expert/evaluation, not intended policy inputs. All attempts preserved in HDF5 with explicit success mask; not yet a standard LeRobot/MimicGen export. Cameras256RGB2, vertical flip only; state8/action7 relativeOSC.

All20 saved-action-only replays match every saved simulator state and policy state exactly(maxdifference0), goal flags match; all20videos decode420frames. All10pairs have identical first200camera frames/states/actions, diverge during transport. Unsupported midair negative control rejected20/20. Verification JSON/log and source hashes saved. Preview http://localhost:8891/custom_goal_pair/pilot_v2/ returns200. pilot_v1 retained as earlier off-centre debug run.

No SmolVLA training or learned success claim. Need review/expanded rotations and layout split, MimicGen source/interface conversion, generation and LeRobot export before training. Existing LIBERO experiments unchanged. AST/compileall, all31shellsyntax and projectJSON checks pass. Shared antigravity setup check stops at pre-existing missing active.env; no hardware/network/motor regression tests applicable to this isolated simulation change.


## 2026-11-17 Five-block custom environment (setup only)

User explicitly requested full original task semantics on Panda, not SO-101 physical reproduction. Added five_block_goal_pair.py and preview_five_block_scene.py; editable project/config/simulation/five_block_goal_pair.json. All5colours4x4x2cm;80x80cm table;20x10cm interior with2cm outward border;robot-side interior edge25cm fromtableedge;3+2disjoint colour slots and central stack mark visible underbothprompts. No separate support block. Stack orderred/yellow/wood/green/blue. Provisional slotlocations explicitlynew, not recovered SO101coordinates.

Preview five_block_scene_v2 has10initiallayouts and2constructedgoalexamples; examples are direct scene construction for illustration/predicate tests, NOT action rollouts or training demos. All10A/Binitialphysics and3cameraimagehashes identical; initialsuccessfalse. Constructed5slot and5stack support/containment/orderpredicatespass andoppositegoalfalse; floatingblueinvalidatesbothrespectivegoals. Futureevalmustaddtemporalplacementorderandsustainedstability.

Spawnv1 hadonehovererror17.7mm; v2reducedspawnrange[-.18,-.18]to[.09,.18],mincenterdistance75mm,yaw+/-15deg. Tested50sampledsourcepositions+5slotcentres+stackcentre withopen-gripperOSC hover10cmabovetable:56/56under8mm,max1.6155mm. This is only approachreachability, notgrasp/5blocksuccess. Physics andimagepreviews inspected;goalstatesstableundergravity. NoMimicGeninstallation/augmentation, datasetscollection or learnedpolicytests. Existingtwo-blockpilot andLIBEROremainunchanged.

Outputs var/custom_goal_pair/five_block_scene_v2/{report,reachability,source_hashes}.json and36images; http://localhost:8891/custom_goal_pair/five_block_scene_v2/. AST/projectJSON/shellsyntaxchecks pass. Sharedsetupcheckpreviouslyblockedbypre-existingmissingactive.env; hardwaretestsnotapplicable.


## 2026-11-17 Hide five-block slot markers

User requested slot markings removed. Config show_slot_markers=false gates visual-only slot sites; no goal coordinates, geometry predicates, prompts or physics parameters changed. Regenerated initial/constructed-goal preview in five_block_scene_v3; previous v2 remains archived. No dataset collection or training.


### 2026-11-17 Hide stack centre marker

User requested centre dot removed as well. Added show_stack_marker=false; only outer target rectangle remains visible. Goal coordinates and predicates unchanged. Preview: http://localhost:8891/custom_goal_pair/five_block_scene_v4/. No five-block demonstrations or training started.


## 2026-11-17 Five-block automatic demonstration collector

Added collect_five_block_demos.py, verify_five_block_demos.py and
project/scripts/tools/collect_five_block_demos.sh. Same unmarked five-block
scene, Panda OSC controller, exact object coordinates used only by the expert.
Both tasks start from the same seeded layout and share the first grasp/lift;
then slot placements vs central five-high tower. No learned policy, MimicGen
augmentation, teleport/weld or changed block sizes/contact physics.

Validation completed:
- collector_physics_v1: seeds0..9, slot10/10 and stack10/10; ordered five-block
  placement plus5s stable, <=2mm displacement and >=10cm final retreat. Max
  final-hold displacement0.084841mm. Structural/order/pair-prefix audit passed;
  no replay or RGB in this physics-only set; accepted.json intentionally empty.
- collector_video_v1: seeds0..2, both tasks,6/6successful; two256x256RGB cameras,
 20Hz, full MP4 and pre-action state8/action7/physics/RGB in per-attempt HDF5.
  Exact action replay of all6 from reset passed with max physics/state/object
  errors0.0. Video frame counts and pair image/action/state prefix equality
  passed (prefix lengths255,242,246frames). First-grasp/first-placement/final
  frames visually inspected. These are6 episodes on3layouts, not6newlayouts
  beyond the10-layout physics set. No learned-policy success claim.

Collector retains failures and excludes them from accepted.json; final100-frame
stability hold excluded by train_end_exclusive. Custom raw HDF5 is not yet
LeRobot/MimicGen compatible. Larger seed pools, split by layout before any
augmentation/export, and LeRobot conversion remain before model training.

Browser http://localhost:8891/custom_goal_pair/collector_video_v1/ verified200.
Reports: var/custom_goal_pair/{collector_physics_v1,collector_video_v1}/verification.json.
3changed/newPythonASTs, sceneJSON and newlaunchershellsyntax passed. Existing
LIBERO/SO101 data and models unchanged; no training or upload. Shared active.env
absence remains a pre-existing unrelated project setup issue.


## 2026-11-17 Dynamic grid zones / spawn system

User requested physically sized, FOV/reachability-limited symmetric zones,
explicit target source, nuisance blocks and a debug overlay. Current five-block
config now selects spawn_mode=grid; existing archived snapshots retain continuous
sampling. Block4cm -> zone8cm, no configured zone count. The central destination
is unchanged. Grid X=worldY; grid Y=worldX. Symmetry about worldY=0.

Candidate66 -> FOV reject38 -> IK/joint-limit reject13 -> actual controller
pickup/align/place probe reject1 -> unmatched mirror reject2 -> final12 zones.
Rows worldX=-.18,-.10,+.06,+.14m contain2,2,5,3zones (L/C/R=1/0/1,
1/0/1,2/1/2,1/1/1). Whole-cell3x3 IK probes at two heights and three yaws;
actual controller probes at each admitted candidate centre. Global continuous
packing optimum and universal collision/occlusion freedom are not claimed.

IK-only grid_collector_probe_v1 exposed near-base pickup tipping the block
90degrees and failing alignment; this motivated the automatic controller filter.
v1 is retained, v2 was interrupted while fixing redundant cache computation;
use v3 outputs. Physical/model/source fingerprints cache workspace calibration;
XML text is not used as a cache fingerprint because rendering/serialization can
change it. Current cache covers control helper and simulator dependency versions.

Validated grid_zones_v3:1000seeded layouts with5taskblocks+2grey distractors;
rotated footprint stays inside each cell, destination empty, minimum centre
spacing>=75mm, unique occupied zones, explicit source-zone placement,
repeatability and exact symmetry. Overlay toggle preserves full simulator state;
Task1/2 initial physics and spawn metadata identical. Camera previews512px,
Zone IDs and Target Area labels inspected; page HTTP200:
http://localhost:8891/custom_goal_pair/grid_zones_v3/

Full task smoke grid_collector_probe_v3:2layouts x2tasks,4/4success including
all5placements and final5s stability. This small check has0extra distractors;
the1000-layout distractor audit is geometric, not1000full-rollout success.
Collector now records spawn_layout and grid_report, accepts --start-zone and
--target-block, rejects debug overlays for training capture. No dataset expansion,
LeRobot export, training, dependency upgrade or changes to existing model weights.

8unit tests passed; compileall,31JSON and32shellsyntax checks passed. Shared
check_antigravity_setup still fails only at pre-existing missing active.env.
No physical hardware/network motor regression is applicable to this simulator.
See custom-goal-pair.md for APIs and commands.

Final v3 replay audit: all4 saved action sequences reproduced physics/state/object trajectories exactly (maximum differences0.0); task-pair common prefixes matched. verification.json status=passed. Physics-only probes are not RGB training episodes.


## 2026-11-17 User correction: contiguous target-border grid (CURRENT)

Supersedes the sparse12-zone layout. User wants a gap-free connected surround
only5-10mm outside the target's BLACK OUTER BORDER, within camera view and arm
reach, without conservative collector-specific exclusions making large holes.

Added layout=target_border. Algorithm searches clearance5-10mm and integer hole
subdivisions such that each rectangular cell dimension is1.5-2.0times block
width. Current result: gap5mm, worldX size75mm/worldY size62.5mm, target hole2x4
cells. Doubled lattice indices preserve exact left/right symmetry for even hole
counts. Whole-cell camera-frustum checks use BOTH agentview and topview with2%
edge margin. IK checks the actual bounded spawn-centre envelope (9points,
2heights,3yaw values), not unreachable empty corners where centres cannot spawn.
controller_validation=false for current layout: collector-specific probe failures
do not delete otherwise reachable cells; failed data collection remains excluded
from accepted.json. This does NOT assert every cell/yaw succeeds at grasping.

Final46zones (23left/23right), contiguous and fully covering all4sides of the
reserved target rectangle. Row worldX=-.2875,-.2125,-.1375,-.0625,+.0125,+.0875,
+.1625m counts4,10,6,4,8,8,6. Candidate100:48FOV rejects,6IK/joint rejects.
No isolated islands or interior gaps along the target perimeter in the final
filtered grid. Existing camera poses, target geometry and block sizes unchanged.

Grid_size is now rectangular: Zone.dimensions and optional size_y; old scalar
Zone.size and archived centered configs remain supported. Spawn extents and
floor outlines use both dimensions. Offsets remain bounded by rotated footprint,
edge padding and max6mm; the narrower side can allow less offset. Occupied zones
still enforce75mm centre spacing, so touching zones need not all be occupied.

Validation:9unit tests; compileall and projectJSON pass. grid_dense_v2 checks
1000ordinary5-block layouts plus1000layouts with2extra distractors. Final-grid
connectivity/full-perimeter coverage, exact mirrors, containment, spacing and
initial Task1/2 physics equality passed; overlay preserves physics. Actual512px
camera frames and unobstructed plan.png visually reviewed. HTTP200:
http://localhost:8891/custom_goal_pair/grid_dense_v2/

Full-task smoke grid_dense_collector_v1: seed0 slot+stack both successful,
5blocks and5s stability (2281/2168frames); structural/common-prefix verification
passed with --skip-replay. This turn did not run exact replay or validate every
zone's physical grasp. No large dataset collection or training started.

### 2026-11-17 Balanced 138-episode shooting scenarios

User requested scenario CSVs for the current46 external-agentview zones. Generated
`var/custom_goal_pair/scenarios_138ep/Task1_138ep_Scenario.csv`,
`Task2_138ep_Scenario.csv`, and `Task1_Task2_138ep_Scenarios.xlsx` (two sheets).
Generator: `src/lerobot/grad_project/simulation/generate_grid_scenarios.py`.
Seed20261117. Input frozen in grid_snapshot.json; input/source/output hashes and
all contingency counts in validation_report.json. UTF-8 BOM CSVs; EP/order sorted.

Algorithm: randomized cyclic exact zone/order coverage; binary MILP feasibility
for color and micro labels; bipartite AllDifferent matching for a global Task2
zone permutation. Per task138EP/690rows; each EP5colors/5orders/5distinct zones;
each zone/color, zone/order, zone/micro exactly3. Between-task same-EP zone SET
intersection0 for all138EP (not merely different zone for the same color).
Global color/order/micro pairs each27or28; triples each5or6. Within-zone pair
counts at most1. Exact statistical independence is arithmetically impossible:
138/5 and690/125 are nonintegers. Do not describe the sampling as exact statistical
independence or a uniform draw from all feasible schedules.

Validation:4unit tests; exported CSV round-trip checked; all1380XLSX data rows
match CSVs. Six corruptions (row loss/color duplicate/zone duplicate/invalid micro/
Task overlap/order sorting) rejected by validator. This is a shooting script,
NOT collected demonstrations or a successful physical rollout. No training/run.

IMPORTANT: User now requests variable color/pick-order combinations. Existing
collector/env/prompts have fixed red-yellow-wood-green-blue order. To execute this
scenario later, adapt per-EP order, prompt, color-slot mapping and stack goal
semantics together. CSV micro labels have no numeric offsets/yaw assigned yet;
use external agentview for eventual direction convention and retain footprint/
spacing checks. Distinct zones alone do not guarantee gripper clearance.

### 2026-11-17 CSV scenario collector integration (CURRENT)

New runner: src/lerobot/grad_project/simulation/collect_grid_scenarios.py
Launcher: project/scripts/tools/collect_grid_scenarios.sh
Layout resolver: src/lerobot/grad_project/simulation/scenario_layout.py

Consumes both validated138EP CSVs and grid_snapshot.json; compares live grid
IDs/coordinates/sizes exactly. Never reassigns a CSV zone or skips an EP while
claiming coverage complete. Default directional micro offset2mm, center0mm;
left/right/up/down are external agentview screen directions via inverse local
projection Jacobian onto table XY. Random yaw within existing +/-15deg, seeded
per task/EP/attempt; retries preserve CSV zone/order/micro categories.

Env separates fixed color-to-slot mapping from per-EP manipulation order. Task1
slots stay color-specific even as CSV order varies. Task2 stack order and success
predicate follow CSV order bottom-to-top. Per-episode language prompt follows the
same order. Scene cfg/order remains canonical for model construction and slots;
set_episode_plan stages layout for RESET ONLY. No post-reset teleport/weld.

Collector saves named task_epNNNN_attemptNN.hdf5/mp4/json, order/prompt/plan,
pre-action RGB/state/action and physics diagnostics. Final5s stability excluded
from training portion. Accepted only after all5 placements and drift<=2mm and
final end-effector retreat>=10cm. Physics-only never creates accepted image demos.
Existing original collection CLI retained. Verifier reads per-EP order and plan;
scenario mode does NOT require Task1/Task2 equal initial states/common prefix,
because the CSV explicitly requires disjoint source zones. Verifies copied CSV,
HDF5 record, language, layout, frame dimensions and exact physical action replay.

Resume: file lock, immutable protocol/source/config/CSV/grid checksums, per-attempt
names including incomplete artifact reservations, individual JSON recovery,
successful EP skip, bounded max-attempts (default3,total including previous
attempts). progress.json lists ALL uncollected EPs, plus selected subset status.
COMPLETE written ONLY when all276 image episodes succeed. Incomplete requested
collection exits2; plan-only reports invalid plans without stepping the expert.

IMPORTANT preflight: original balanced CSV did not enforce physical center
spacing. Current75mm minimum blocks46 Task1 and42 Task2 plans =88/276. Grid cells
can be62.5mm apart. Do not silently reduce clearance or change original CSVs.
All frozen plans and rejection reasons saved in preflight.json.188 plans pass
spawn geometry; this does NOT imply188 successful full demonstrations. Full276
collection remains pending a geometry-aware scenario revision or explicit change
to the spacing criterion. Adjacent unique zones alone do not prove clearance.

Validation:17unit tests (micro screen direction, fixed color slots, footprint/
spacing rejection, CSP/CSV/XLSX and existing grid tests). Shell syntax/compile pass.
Physics smoke_v2: Task1EP1 succeeds2305frames; Task2EP2 succeeds2254frames;
Task2EP1 fails align after first lift on attempts1/2 (404/407frames). Task1EP2
blocked before stepping. verify_five_block_demos replayed all4 attempts with
max physics/state/object error0. Earlier reused-env v1 had tiny replay drift;
fresh environment per attempt removes observed drift without relaxing tolerances.

RGB smoke in var/custom_goal_pair/scenario_smoke_rgb_v2 uses512px,20Hz, external
agentview + wrist camera. Video page:
http://localhost:8891/custom_goal_pair/scenario_smoke_rgb_v2/
Raw HDF5 ONLY; no new LeRobot exporter, no Hub upload, no training or bulk276run.

Commands (project root):
# New isolated test; output must not exist.
bash project/scripts/tools/collect_grid_scenarios.sh --output var/custom_goal_pair/my_scenario_test --tasks slot --episodes 1 --max-attempts 1
# Resume/add EPs with identical config/seed/image settings.
bash project/scripts/tools/collect_grid_scenarios.sh --output var/custom_goal_pair/my_scenario_test --tasks stack --episodes 2 --max-attempts 1 --resume
# Inspect all276 plans without collecting; original CSV has88 rejections.
bash project/scripts/tools/collect_grid_scenarios.sh --output var/custom_goal_pair/my_scenario_plan --plan-only
# Omit --episodes/--tasks for full list, AFTER resolving the reported geometry blockers.

Final RGB verification (2026-11-17): scenario_smoke_rgb_v2 has2accepted image EPs:
slot EP1 2305frames (BLUE,YELLOW,RED,WOOD,GREEN), stack EP2 2254frames
(GREEN,YELLOW,BLUE,WOOD,RED).512x512x2cameras@20Hz. Both action-replayed with
physics/state/object error0, full video frame counts/CSV-plan consistency passed.
Resume added slot to existing stack output; second resume of completed stack EP2
created no extra attempts (still exactly2HDF5s). COMPLETE absent because274EPs
remain. Local HTML/video page returned HTTP200. Full coverage not collected;
88original CSV plans remain blocked by unchanged75mm spacing.

### 2026-11-17 User correction: FIXED color order and rotated Task1 slots (CURRENT)

User supersedes variable pick order: always red -> yellow -> wood -> green -> blue
for BOTH tasks and ALL episodes. Canonical scene adds scenario_order_mode=fixed;
env and resolver reject a variable-order plan in this scene. Archived configs
without this setting still support their historic replay semantics.

Canonical Task1 slot_offsets are now:
red[+.025,+.070], yellow[+.025,0], wood[+.025,-.070],
green[-.025,+.040], blue[-.025,-.040], relative to target[-.1,0].
The old red slot projected to external agentview upper-left. To satisfy the
user's explicit destination (robot-facing upper-left / external image lower-right),
both offsets were negated (180deg around target centre, not a single-axis reflection).
Robot faces world+X, so red now has+X/+Y relative to target (forward/left).
External screen layout is blue/green in upper row, wood/yellow/red in lower row.
Projected red pixel(621.74,474.88) at1024px is right/down of target centre;
actual rendered preview visually checked. Board/cameras/source-zone geometry unchanged.
New reachability/grid build remains the identical46zone IDs and coordinates.

New CSV/XLSX directory: var/custom_goal_pair/scenarios_fixed_order_138ep/
Both tasks remain138EP/690rows. Converted original CSV by replacing ONLY each
row's color with the fixed order color; EP/order/zone/micro rows unchanged.
Old scenarios_138ep retained as historical variable-order schedule, not current.
Generator --from-scenarios provides audited conversion; default output/order mode
now fixed. Collector DEFAULT_OUTPUT automatically selects new directory and fixed
validator rejects old variable-order CSV. Per-zone color/order/micro each3 and
same-EP task-zone intersection0 maintained. Color and order are intentionally
coupled; old independent color/order and125triple balance claims NO LONGER APPLY.
Micro/color and micro/order pair counts remain27/28; repeated zone/color visits
use three different micro labels. All1380rows re-read and checked against originals.

Current preview: http://localhost:8891/custom_goal_pair/fixed_order_slots_preview/
This is a STATIC goal arrangement, not a rollout success video. Diagnostic site
group0 hidden for preview only; target outline retained. positions.json contains
world/pixel coordinates; canonical scene config snapshotted beside preview.

18unit tests passed. New fixed_order_slots_physics_v1: Task1EP1 successful5-slot
placement, Task2EP2 successful5-stack, both events red/yellow/wood/green/blue;
Task2EP1 still fails align after first lift. No bulk collection/training/upload.
Spacing preflight remains88rejections (Task1 46,Task2 42) because source placements
were preserved. Previous variable-order RGB smoke videos are historical and
must not be mixed into a new fixed-order/rotated-slot dataset.

Fixed-order/rotated-slot follow-up: all3saved physics attempts replayed exactly (physics/state/object errors0), including slotEP1success2307frames, stackEP2success2254frames and stackEP1failure404frames. Static preview hides non-target diagnostic sites only; canonical camera/render settings unchanged.

### 2026-11-17: current five-block conversion pilot

Added local accepted-HDF5 to LeRobotv3 converter and independent numeric/video/
chunk/preprocessor verifier, plus tests for rejected failures and trim boundaries.
Added physical OBB overlap validation independent of optional center spacing.
User waived75mm spacing only for this pilot; canonical scene remains unchanged.
New fixed-order3EP dataset (2slot,1stack) is at
var/custom_goal_pair/conversion_smoke_lerobot; original5attempts retained and
exactly replayed. No training or upload. See agent-context/custom-goal-pair.md.

### 2026-11-17: spacing-constrained276episode batch

Added circular spacing CSP and independent worst-case micro-offset audit to
scenario generator. Added optional physics-gate/RGB exact-trajectory verification
and20GiB storage reserve to CSV collector. New full-run launcher resumes bounded
attempts and converts only complete276successes.14focused tests pass; actual276
plans pass. Active collection log/status under var/custom_goal_pair/collection_75mm_276.
No canonical scene geometry changes, upload or policy training.
# 2026-11-18: five-block collection recovery

13:11 KST result: all276raw RGB accepted and hardlink-merged (138/task) into
collection_75mm_276_completed/. Last10all firsttry success. Coverage audit passes
exact3visits/color-zone andzone-micro plus task-disjoint source zones; mincenter
94.145mm>=75mm. StatusVERIFYING_RAW; local conversion/audit still pending under
PID548252. Do not call the LeRobot conversion complete yet.

Afternoon continuation: original221 + firstsupplement45 + stack2 =268accepted.
Last8slot failures caused by gripper opening into an earlier placed neighbour;
EP43 saved-physics confirms red_g0/gripper0_finger2_collision during release.
Optional --slot-placement-yaw-degrees90 physically reorients held square block,
only selected zones in slot task. Footprint/goal/scene unchanged; protocol and
record retain option. All8physics probes pass firsttry; same-initial-state paired
diagnosis JSON shows neighbour displacement drops from~5mm to<0.005mm.
20focused tests pass. complete_five_block_75mm_collection.sh PID548252 captures
last8RGB then merges4accepted-only runs and audits/converts locally. Not complete
until live final status and verification reports confirm. No training/upload.

Original276-run finished221accepted RGB (113slot/108stack);55missing. Parent
artifacts preserved. Recovery runner adds parent-missing selection, source snapshots
and per-record expert grasp settings. Z01/Z02 grasp -90deg prevents tip-on-descent
in six formerly failing physics probes; last-blue -90deg in Z09/Z10 fixes two
stack-collapse probes. Default release height remains1mm (3/6mm probes failed).
New merge_five_block_collections.py requires exact276unique accepted scenarios,
identical scene/CSV/camera protocol and hardlinks accepted artifacts only.
Per-source protocols plus per-episode collector settings retained on conversion.
Converter README now reports actual spacing; verifier bounds retained RGB samples
without reducing all-frame checks.19focused tests passed. Recovery launcher
collect_five_block_75mm_supplement.sh running PID516617; no dataset completion,
training or upload claimed. See agent-context/custom-goal-pair.md for live paths.


2026-11-20: User explicitly approved old276EP dataset deletion for disk capacity.
Six raw/conversion directories removed after871metadata files were archived;
209.232GiB freed. Old models/eval videos preserved; raw-dependent old replay now
unavailable. New adaptive500 raw audit passed; new conversion/verification/
Expert-only training pipeline queued with grouped split and smoke gates.
See panda-smooth-pose-pilot.md and adaptive500_preflight_20261120/pipeline_status.json
for current state; queue launch does not establish completed training.
