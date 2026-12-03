import os
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch

class SO101FiveBlocksEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

    def __init__(
        self,
        scene_xml_path='/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml',
        target_block_name='block_red',
        task_instruction='Pick up the 5 blocks in sequence (red, yellow, wood, green, blue), then place each at the target area.',
        max_steps=300,
        img_height=480,
        img_width=640,
        render_mode='rgb_array'
    ):
        super().__init__()
        self.scene_xml_path = scene_xml_path
        self.target_block_name = target_block_name
        self.task_instruction = task_instruction
        self.max_steps = max_steps
        self.img_height = img_height
        self.img_width = img_width
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path(self.scene_xml_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.img_height, width=self.img_width)

        self.target_block_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.target_block_name)
        self.gripper_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'gripperframe')

        # 5개 블록 바디 및 qpos 주소 탐색
        self.block_qpos_adrs = []
        for i in range(self.model.nbody):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if bname and 'block' in bname.lower():
                jnt_adr = self.model.body_jntadr[i]
                self.block_qpos_adrs.append((bname, self.model.jnt_qposadr[jnt_adr]))

        # Observe Pose (Degrees -> Radians)
        self.OBSERVE_POSE = np.array([
            np.deg2rad(-0.97),
            np.deg2rad(-87.43),
            np.deg2rad(16.66),
            np.deg2rad(95.47),
            np.deg2rad(-7.03),
            np.deg2rad(26.85)
        ], dtype=np.float32)

        # 액션 공간: 6-DoF Joint Position in Degrees
        # [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
        self.action_space = spaces.Box(
            low=np.array([-110.0, -100.0, -97.0, -95.0, -157.0, -10.0], dtype=np.float32),
            high=np.array([110.0, 100.0, 97.0, 95.0, 163.0, 100.0], dtype=np.float32),
            dtype=np.float32
        )

        self.observation_space = spaces.Dict({
            'observation.images.top': spaces.Box(low=0, high=255, shape=(self.img_height, self.img_width, 3), dtype=np.uint8),
            'observation.images.wrist': spaces.Box(low=0, high=255, shape=(self.img_height, self.img_width, 3), dtype=np.uint8),
            'observation.state': spaces.Box(low=-180.0, high=180.0, shape=(6,), dtype=np.float32),
        })

        self.step_count = 0
        self.n_substeps = 16  # 30Hz control loop (16 * 0.002s = 32ms)

    def reset_and_randomize_blocks(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = self.OBSERVE_POSE

        placed = []
        for bname, adr in self.block_qpos_adrs:
            while True:
                # Reachable forward workspace around target area
                zone = np.random.choice(['front', 'left', 'right', 'back'])
                if zone == 'front':    # 체커보드/사용자 쪽
                    rx = np.random.uniform(0.34, 0.40)
                    ry = np.random.uniform(-0.12, 0.12)
                elif zone == 'back':   # 로봇 쪽
                    rx = np.random.uniform(0.20, 0.24)
                    ry = np.random.uniform(-0.14, 0.14)
                elif zone == 'left':   # 좌측 (블루 블록 쪽)
                    rx = np.random.uniform(0.22, 0.36)
                    ry = np.random.uniform(-0.18, -0.12)
                else:                  # 우측 (옐로우 블록 쪽)
                    rx = np.random.uniform(0.22, 0.36)
                    ry = np.random.uniform(0.12, 0.18)

                # 타겟 영역 (0.19 ~ 0.31, -0.10 ~ 0.10) 내부 침범 방지
                if (0.18 <= rx <= 0.32) and (-0.11 <= ry <= 0.11):
                    continue

                # 블록 간 최소 거리 5.5cm 확보
                if any(np.hypot(rx - px, ry - py) < 0.055 for px, py in placed):
                    continue

                placed.append((rx, ry))
                yaw = np.random.uniform(0, 2 * np.pi)
                quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
                self.data.qpos[adr:adr+3] = [rx, ry, 0.025]
                self.data.qpos[adr+3:adr+7] = quat
                break

        mujoco.mj_forward(self.model, self.data)

    def _get_obs(self):
        self.renderer.update_scene(self.data, camera='top_camera')
        top_img = self.renderer.render()

        self.renderer.update_scene(self.data, camera='wrist_camera')
        wrist_img = self.renderer.render()

        joint_state_deg = np.rad2deg(self.data.qpos[:6]).astype(np.float32)

        return {
            'observation.images.top': top_img,
            'observation.images.wrist': wrist_img,
            'observation.state': joint_state_deg,
            'task': self.task_instruction
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.reset_and_randomize_blocks()
        self.step_count = 0

        obs = self._get_obs()
        info = {'is_success': False, 'is_lifted': False}
        return obs, info

    def step(self, action_deg):
        self.step_count += 1

        # Action: Degree -> Radian 변환 후 MuJoCo Actuator 제어 적용 (30Hz 16-substeps)
        action_rad = np.deg2rad(action_deg[:6]).astype(np.float32)
        self.data.ctrl[:6] = action_rad
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        # 보상 계산 (Reward Shaping)
        gripper_pos = self.data.site_xpos[self.gripper_site_id]
        block_pos = self.data.xpos[self.target_block_id]

        dist_gripper_to_block = float(np.linalg.norm(gripper_pos - block_pos))
        is_lifted = bool(block_pos[2] > 0.025)

        # 타겟 구역 (X: 0.19 ~ 0.31, Y: -0.11 ~ 0.11)
        in_target_area = bool((0.19 <= block_pos[0] <= 0.31) and (-0.11 <= block_pos[1] <= 0.11))
        is_success = bool(is_lifted and in_target_area)

        # 1) 접근 보상 (Reaching Reward: 최대 1.0)
        reach_reward = max(0.0, 1.0 - 4.0 * dist_gripper_to_block)

        # 2) 파지 및 리프팅 보상 (Lifting Reward)
        lift_reward = 3.0 if is_lifted else 0.0

        # 3) 목표 구역 안착 보상 (Success Reward)
        place_reward = 10.0 if is_success else 0.0

        reward = reach_reward + lift_reward + place_reward

        terminated = is_success
        truncated = self.step_count >= self.max_steps

        info = {
            'is_success': is_success,
            'is_lifted': is_lifted,
            'dist_gripper_to_block': dist_gripper_to_block,
            'target_block_pos': block_pos.tolist(),
            'gripper_pos': gripper_pos.tolist(),
            'reach_reward': reach_reward,
            'lift_reward': lift_reward,
            'place_reward': place_reward,
        }

        return obs, reward, terminated, truncated, info

    def close(self):
        try:
            self.renderer.close()
        except Exception:
            pass
