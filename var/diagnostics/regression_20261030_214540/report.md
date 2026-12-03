# SmolVLA 런타임 회귀 진단

- 전체 판정: **PASS**
- PASS 15 / WARN 0 / FAIL 0 / SKIP 3

| 영역 | 검사 | 판정 | 결과 |
|---|---|---:|---|
| camera | `camera.code_path` | **PASS** | 카메라 직렬화·RGB 채널·[0,1] 단일 정규화 경로가 정상입니다. |
| motor | `motor.code_path` | **PASS** | 전체 관절 목표가 같은 비율로 제한되고 모터 추종 watchdog이 연결되어 있습니다. |
| smolvla | `smolvla.preprocessing` | **PASS** | SmolVLA는 async 256px 축소 없이 640x480을 받고 모델에서 한 번만 512x512로 처리합니다. |
| server | `server.process_freshness` | **SKIP** | 이 PC에서 실행 중인 Policy server를 찾지 못했습니다. |
| camera | `camera.frame.server_raw.top` | **PASS** | server_raw/top 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.frame.server_raw.wrist` | **PASS** | server_raw/wrist 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.frame.server_raw.belly` | **PASS** | server_raw/belly 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.frame.server_helper.top` | **PASS** | server_helper/top 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.frame.server_helper.wrist` | **PASS** | server_helper/wrist 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.frame.server_helper.belly` | **PASS** | server_helper/belly 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.frame.server_policy.top` | **PASS** | server_policy/top 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.frame.server_policy.wrist` | **PASS** | server_policy/wrist 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.frame.server_policy.belly` | **PASS** | server_policy/belly 영상에 흰 화면·전면 보라색 징후가 없습니다. |
| camera | `camera.transport` | **SKIP** | 클라이언트와 GPU raw 캡처가 모두 있어야 네트워크 전송 픽셀을 비교할 수 있습니다. |
| smolvla | `smolvla.artifact_geometry.belly` | **PASS** | belly: async helper가 원본 640x480 해상도를 유지했습니다. |
| smolvla | `smolvla.artifact_geometry.top` | **PASS** | top: async helper가 원본 640x480 해상도를 유지했습니다. |
| smolvla | `smolvla.artifact_geometry.wrist` | **PASS** | wrist: async helper가 원본 640x480 해상도를 유지했습니다. |
| motor | `motor.trace` | **SKIP** | 분석할 모터 command/feedback trace가 없습니다. 코드 경로 자체 점검만 수행했습니다. |

## 상세 정보

### camera.code_path — PASS

카메라 직렬화·RGB 채널·[0,1] 단일 정규화 경로가 정상입니다.

```json
{
  "transport_exact": true,
  "uint8_to_unit_range": true,
  "float_not_divided_twice": true,
  "channel_order_preserved": true,
  "output_shape": [
    3,
    48,
    64
  ],
  "output_min": 0.0,
  "output_max": 0.8274509906768799,
  "channel_mean_rgb": [
    0.3705882728099823,
    0.36862751841545105,
    0.8274508118629456
  ]
}
```

### motor.code_path — PASS

전체 관절 목표가 같은 비율로 제한되고 모터 추종 watchdog이 연결되어 있습니다.

```json
{
  "input_goals": {
    "shoulder_lift": [
      50.0,
      0.0
    ],
    "elbow_flex": [
      -40.0,
      0.0
    ],
    "wrist_flex": [
      10.0,
      0.0
    ]
  },
  "safe_goals": {
    "shoulder_lift": 2.0,
    "elbow_flex": -1.6,
    "wrist_flex": 0.4
  },
  "expected_goals": {
    "shoulder_lift": 2.0,
    "elbow_flex": -1.6,
    "wrist_flex": 0.4
  },
  "synchronized_limiter_integrated": true,
  "tracking_watchdog_integrated": true
}
```

### smolvla.preprocessing — PASS

SmolVLA는 async 256px 축소 없이 640x480을 받고 모델에서 한 번만 512x512로 처리합니다.

```json
{
  "helper_shape": [
    1,
    3,
    480,
    640
  ],
  "model_shape": [
    1,
    3,
    512,
    512
  ],
  "expected_top_padding_px": 128,
  "top_padding_correct": true,
  "smolvla_resize_images_false": true,
  "other_policy_resize_images_true": true
}
```

### server.process_freshness — SKIP

이 PC에서 실행 중인 Policy server를 찾지 못했습니다.

```json
{}
```

### camera.frame.server_raw.top — PASS

server_raw/top 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/raw/camera1.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 8,
  "max": 255,
  "global_std": 60.33048179646018,
  "channel_mean_rgb": [
    108.32044219970703,
    124.1878890991211,
    156.57557678222656
  ],
  "channel_std_rgb": [
    46.237918853759766,
    60.14708709716797,
    62.88862228393555
  ],
  "white_fraction": 0.0,
  "black_fraction": 0.0,
  "purple_fraction": 0.0008919270833333333
}
```

### camera.frame.server_raw.wrist — PASS

server_raw/wrist 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/raw/camera2.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 0,
  "max": 255,
  "global_std": 90.96152569343545,
  "channel_mean_rgb": [
    97.04414367675781,
    110.07122039794922,
    142.8876953125
  ],
  "channel_std_rgb": [
    82.2498779296875,
    96.31338500976562,
    87.55281829833984
  ],
  "white_fraction": 0.0,
  "black_fraction": 0.000185546875,
  "purple_fraction": 0.0026302083333333334
}
```

### camera.frame.server_raw.belly — PASS

server_raw/belly 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/raw/camera3.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 6,
  "max": 255,
  "global_std": 60.11895846480898,
  "channel_mean_rgb": [
    154.955322265625,
    157.04266357421875,
    145.10284423828125
  ],
  "channel_std_rgb": [
    57.92826461791992,
    56.561275482177734,
    64.83097076416016
  ],
  "white_fraction": 0.114765625,
  "black_fraction": 0.0,
  "purple_fraction": 0.016878255208333335
}
```

### camera.frame.server_helper.top — PASS

server_helper/top 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/helper/camera1.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 8,
  "max": 255,
  "global_std": 60.33048179646018,
  "channel_mean_rgb": [
    108.32044219970703,
    124.1878890991211,
    156.57557678222656
  ],
  "channel_std_rgb": [
    46.237918853759766,
    60.14708709716797,
    62.88862228393555
  ],
  "white_fraction": 0.0,
  "black_fraction": 0.0,
  "purple_fraction": 0.0008919270833333333
}
```

### camera.frame.server_helper.wrist — PASS

server_helper/wrist 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/helper/camera2.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 0,
  "max": 255,
  "global_std": 90.96152569343545,
  "channel_mean_rgb": [
    97.04414367675781,
    110.07122039794922,
    142.8876953125
  ],
  "channel_std_rgb": [
    82.2498779296875,
    96.31338500976562,
    87.55281829833984
  ],
  "white_fraction": 0.0,
  "black_fraction": 0.000185546875,
  "purple_fraction": 0.0026302083333333334
}
```

### camera.frame.server_helper.belly — PASS

server_helper/belly 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/helper/camera3.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 6,
  "max": 255,
  "global_std": 60.11895846480898,
  "channel_mean_rgb": [
    154.955322265625,
    157.04266357421875,
    145.10284423828125
  ],
  "channel_std_rgb": [
    57.92826461791992,
    56.561275482177734,
    64.83097076416016
  ],
  "white_fraction": 0.114765625,
  "black_fraction": 0.0,
  "purple_fraction": 0.016878255208333335
}
```

### camera.frame.server_policy.top — PASS

server_policy/top 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/policy/camera1.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 8,
  "max": 255,
  "global_std": 60.33048179646018,
  "channel_mean_rgb": [
    108.32044219970703,
    124.1878890991211,
    156.57557678222656
  ],
  "channel_std_rgb": [
    46.237918853759766,
    60.14708709716797,
    62.88862228393555
  ],
  "white_fraction": 0.0,
  "black_fraction": 0.0,
  "purple_fraction": 0.0008919270833333333
}
```

### camera.frame.server_policy.wrist — PASS

server_policy/wrist 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/policy/camera2.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 0,
  "max": 255,
  "global_std": 90.96152569343545,
  "channel_mean_rgb": [
    97.04414367675781,
    110.07122039794922,
    142.8876953125
  ],
  "channel_std_rgb": [
    82.2498779296875,
    96.31338500976562,
    87.55281829833984
  ],
  "white_fraction": 0.0,
  "black_fraction": 0.000185546875,
  "purple_fraction": 0.0026302083333333334
}
```

### camera.frame.server_policy.belly — PASS

server_policy/belly 영상에 흰 화면·전면 보라색 징후가 없습니다.

```json
{
  "path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/policy/camera3.png",
  "shape": [
    480,
    640,
    3
  ],
  "min": 6,
  "max": 255,
  "global_std": 60.11895846480898,
  "channel_mean_rgb": [
    154.955322265625,
    157.04266357421875,
    145.10284423828125
  ],
  "channel_std_rgb": [
    57.92826461791992,
    56.561275482177734,
    64.83097076416016
  ],
  "white_fraction": 0.114765625,
  "black_fraction": 0.0,
  "purple_fraction": 0.016878255208333335
}
```

### camera.transport — SKIP

클라이언트와 GPU raw 캡처가 모두 있어야 네트워크 전송 픽셀을 비교할 수 있습니다.

```json
{
  "client_capture": null,
  "server_capture": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929"
}
```

### smolvla.artifact_geometry.belly — PASS

belly: async helper가 원본 640x480 해상도를 유지했습니다.

```json
{
  "raw_path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/raw/camera3.png",
  "helper_path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/helper/camera3.png",
  "raw_hw": [
    480,
    640
  ],
  "helper_hw": [
    480,
    640
  ],
  "intermediate_256_detected": false
}
```

### smolvla.artifact_geometry.top — PASS

top: async helper가 원본 640x480 해상도를 유지했습니다.

```json
{
  "raw_path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/raw/camera1.png",
  "helper_path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/helper/camera1.png",
  "raw_hw": [
    480,
    640
  ],
  "helper_hw": [
    480,
    640
  ],
  "intermediate_256_detected": false
}
```

### smolvla.artifact_geometry.wrist — PASS

wrist: async helper가 원본 640x480 해상도를 유지했습니다.

```json
{
  "raw_path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/raw/camera2.png",
  "helper_path": "/home/eslab/lerobot/var/debug/server_camera_inputs/capture_20260811_163711_1786433831797084929/helper/camera2.png",
  "raw_hw": [
    480,
    640
  ],
  "helper_hw": [
    480,
    640
  ],
  "intermediate_256_detected": false
}
```

### motor.trace — SKIP

분석할 모터 command/feedback trace가 없습니다. 코드 경로 자체 점검만 수행했습니다.

```json
{}
```
