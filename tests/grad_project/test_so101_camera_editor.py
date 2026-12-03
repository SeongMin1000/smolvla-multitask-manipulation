"""Actual camera editing: projection parity, wrist attachment and saved reload."""

import json

import numpy as np
import pytest

from lerobot.grad_project.simulation.camera_editor import CameraEditor, camera_preview


@pytest.fixture
def camera_scene(tmp_path):
    pytest.importorskip("mujoco")
    from lerobot.grad_project.paths import lerobot_root
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    config = json.loads((lerobot_root() / "project/config/simulation/so101_dataset_v1.json").read_text())
    env = SO101Environment(build(config, tmp_path / "initial"), config, render=False)
    try:
        yield env, config
    finally:
        env.close()


def test_camera_edit_moves_actual_camera_without_moving_robot(camera_scene):
    env, _ = camera_scene
    editor = CameraEditor(env)
    pose = env.data.qpos.copy()
    camera = env.id("camera", "top")
    before_position = env.data.cam_xpos[camera].copy()
    before_rotation = env.data.cam_xmat[camera].copy()
    editor.apply("top", 262)
    editor.apply("top", 74)
    editor.apply("top", 61)
    assert np.linalg.norm(env.data.cam_xpos[camera] - before_position) == pytest.approx(0.002)
    assert not np.allclose(env.data.cam_xmat[camera], before_rotation)
    assert env.model.cam_fovy[camera] == pytest.approx(editor.initial["top"]["fovy"] - 1)
    np.testing.assert_array_equal(env.data.qpos, pose)
    editor.apply("top", 66)
    np.testing.assert_allclose(env.data.cam_xpos[camera], before_position, atol=1e-12)
    np.testing.assert_allclose(env.data.cam_xmat[camera], before_rotation, atol=1e-12)


def test_wrist_edit_stays_attached_to_gripper(camera_scene):
    env, cfg = camera_scene
    editor = CameraEditor(env)
    editor.apply("wrist", 85)
    editor.apply("wrist", 69)
    params = editor.parameters("wrist")
    pose = np.array(cfg["initial_state"])
    pose[0] += 20
    pose[4] += 10
    env.set_pose(pose)
    body = env.id("body", "gripper")
    expected = env.data.xpos[body] + env.data.xmat[body].reshape(3, 3) @ params["position"]
    np.testing.assert_allclose(env.data.cam_xpos[env.id("camera", "wrist")], expected, atol=1e-12)


def test_save_reload_preserves_unrelated_config_and_projection(camera_scene, tmp_path):
    from lerobot.grad_project.simulation.calibration import project
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    env, cfg = camera_scene
    target = tmp_path / "active.json"
    target.write_text(json.dumps(cfg))
    original = target.read_bytes()
    editor = CameraEditor(env)
    for name in ("top", "wrist"):
        for key in (262, 265, 81, 73, 61):
            editor.apply(name, key)
    assert editor.save(target, tmp_path / "backups") == ["top", "wrist"]
    new = json.loads(target.read_text())
    for key in cfg.keys() - {"cameras", "camera_audit_status"}:
        assert new[key] == cfg[key]
    assert next((tmp_path / "backups").glob("*.json")).read_bytes() == original
    fresh = SO101Environment(build(new, tmp_path / "reloaded"), new, render=False)
    try:
        np.testing.assert_allclose(fresh.model.cam_pos, env.model.cam_pos)
        np.testing.assert_allclose(fresh.model.cam_quat, env.model.cam_quat, atol=1e-11)
        np.testing.assert_allclose(fresh.model.cam_fovy, env.model.cam_fovy)
        point = np.array([[0.3, 0.03, 0.02]])
        index = fresh.id("camera", "top")
        native = (point - fresh.data.cam_xpos[index]) @ fresh.data.cam_xmat[index].reshape(3, 3)
        native *= [1, -1, -1]
        focal = 240 / np.tan(np.deg2rad(fresh.model.cam_fovy[index] / 2))
        pixel = native[:, :2] / native[:, 2, None] * focal + [320, 240]
        np.testing.assert_allclose(project(point, new["cameras"]["top"]), pixel, atol=1e-8)
    finally:
        fresh.close()


def test_preview_keeps_four_three_observation_on_widescreen():
    pytest.importorskip("cv2")
    image = np.full((480, 640, 3), [23, 47, 83], dtype=np.uint8)
    preview = camera_preview(image, 1280, 720)
    assert preview.shape == (720, 1280, 3)
    assert not preview[:, :160].any()
    assert not preview[:, 1120:].any()
    np.testing.assert_array_equal(preview[0, 160], image[0, 0])
    np.testing.assert_array_equal(preview[-1, 1119], image[-1, -1])
