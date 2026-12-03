import cv2
import mujoco
import numpy as np
from PIL import Image

xml_path = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

renderer = mujoco.Renderer(model, height=480, width=640)

# 사용자 실측 Observe Pose (Degree -> Radian)
OBSERVE_POSE_DEG = np.array([-0.97, -87.43, 16.66, 95.47, -7.03, 26.85], dtype=np.float32)
OBSERVE_POSE_RAD = np.deg2rad(OBSERVE_POSE_DEG)

# 5개 블록 리스트 (빨강, 노랑, 나무색, 초록, 파랑)
BLOCK_NAMES = ["block_red", "block_yellow", "block_wood", "block_green", "block_blue"]

def randomize_5blocks_robust(model, data):
    placed_positions = []
    
    for name in BLOCK_NAMES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id == -1:
            print(f"[!] Warning: Body '{name}'을 찾을 수 없습니다.")
            continue
            
        jnt_id = model.body_jntadr[body_id]
        qpos_adr = model.jnt_qposadr[jnt_id]
        dof_adr = model.jnt_dofadr[jnt_id]

        # 겹치지 않고 타겟 영역 밖인 좌표 샘플링
        while True:
            x = np.random.uniform(-0.16, 0.16)
            y = np.random.uniform(0.15, 0.35)
            
            # 목표 구역 (20cm x 10cm, Y: 0.25~0.35, X: -0.10~0.10) 내부 제외
            if -0.10 <= x <= 0.10 and 0.25 <= y <= 0.35:
                continue
                
            # 블록 간 최소 거리 6cm 보장
            if all(np.linalg.norm(np.array([x, y]) - np.array(p)) > 0.06 for p in placed_positions):
                placed_positions.append([x, y])
                break
        
        # 무작위 수평 회전각 (Yaw: -pi ~ +pi)
        yaw = np.random.uniform(-np.pi, np.pi)
        qw = np.cos(yaw / 2.0)
        qz = np.sin(yaw / 2.0)

        # 4cm x 4cm x 2cm 블록이 바닥(z=0.01)에 밀착되도록 설정
        data.qpos[qpos_adr : qpos_adr + 7] = [x, y, 0.01, qw, 0.0, 0.0, qz]
        data.qvel[dof_adr : dof_adr + 6] = 0.0

    mujoco.mj_forward(model, data)

# 3번의 서로 다른 무작위 배치 샘플 렌더링
sample_views = []
for i in range(3):
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = OBSERVE_POSE_RAD
    randomize_5blocks_robust(model, data)
    
    renderer.update_scene(data, camera="top_camera")
    top_img = renderer.render()
    
    # 샘플 번호 표시
    top_img = top_img.copy()
    cv2.putText(top_img, f"Random Reset #{i+1}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    sample_views.append(top_img)

# 3개 샘플을 가로로 결합하여 저장
combined_samples = np.hstack(sample_views)
Image.fromarray(combined_samples).save("/tmp/random_5blocks_samples.png")
print("[+] 5개 블록 전체 랜덤 배치 샘플 저장 완료: /tmp/random_5blocks_samples.png")

renderer.close()
