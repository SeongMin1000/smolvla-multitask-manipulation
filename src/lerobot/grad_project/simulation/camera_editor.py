"""Edit actual MuJoCo camera extrinsics/FOV and persist only selected cameras."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from time import time_ns

import numpy as np


class CameraEditor:
    """Call from the viewer thread's locked update, never the key callback."""

    def __init__(self, env):
        self.env = env
        self.initial = {name: self.parameters(name) for name in ("top", "wrist")}
        self.changed = set()

    def parameters(self, name):
        from scipy.spatial.transform import Rotation

        index = self.env.id("camera", name)
        model = self.env.model
        rotation = Rotation.from_quat(model.cam_quat[index][[1, 2, 3, 0]]).as_matrix()
        return {
            "position": model.cam_pos[index].tolist(),
            "xyaxes": rotation[:, :2].T.ravel().tolist(),
            "fovy": float(model.cam_fovy[index]),
        }

    def apply(self, name, key):
        """Camera-local motion: arrows=tilt/pan, Q/E=roll, +/-=FOV."""
        from scipy.spatial.transform import Rotation

        index = self.env.id("camera", name)
        model = self.env.model
        rotation = Rotation.from_quat(model.cam_quat[index][[1, 2, 3, 0]]).as_matrix()
        angles = {262: (1, -1), 263: (1, 1), 264: (0, -1), 265: (0, 1), 81: (2, 1), 69: (2, -1)}
        translations = {74: (0, -1), 76: (0, 1), 85: (1, 1), 79: (1, -1), 73: (2, -1), 75: (2, 1)}
        if key in angles:
            axis, sign = angles[key]
            vector = np.zeros(3)
            vector[axis] = np.deg2rad(sign)
            quaternion = Rotation.from_matrix(rotation @ Rotation.from_rotvec(vector).as_matrix()).as_quat()
            model.cam_quat[index] = quaternion[[3, 0, 1, 2]]
        elif key in translations:
            axis, sign = translations[key]
            model.cam_pos[index] += rotation[:, axis] * sign * 0.002
        elif key in (61, 334, 45, 333):  # =/+ and keypad +/-
            delta = -1 if key in (61, 334) else 1
            model.cam_fovy[index] = np.clip(model.cam_fovy[index] + delta, 5, 150)
        elif key == 66:  # B: restore this camera's startup settings, not robot pose.
            params = self.initial[name]
            axes = np.array(params["xyaxes"]).reshape(2, 3)
            quaternion = Rotation.from_matrix(np.stack([*axes, np.cross(*axes)], axis=1)).as_quat()
            model.cam_pos[index] = params["position"]
            model.cam_quat[index] = quaternion[[3, 0, 1, 2]]
            model.cam_fovy[index] = params["fovy"]
        else:
            return False
        self.changed.add(name)
        self.env.mj.mj_forward(model, self.env.data)
        return True

    def save(self, target: Path, backup_directory: Path):
        """Merge edited camera values into the latest JSON; retain its exact backup."""
        from scipy.spatial.transform import Rotation

        if not self.changed:
            return []
        original = target.read_bytes()
        config = json.loads(original)
        names = sorted(self.changed)
        for name in names:
            params = self.parameters(name)
            camera = config["cameras"][name]
            camera.update(params)
            camera["calibration_status"] = (
                "Manually edited in MuJoCo; image alignment, not independent physical calibration"
            )
            if name == "top":
                # Top is world-mounted. Keep OpenCV projection/ray helpers in sync.
                axes = np.array(params["xyaxes"]).reshape(2, 3)
                rotation = np.diag([1, -1, -1]) @ np.stack([*axes, np.cross(*axes)])
                camera["opencv_rvec"] = Rotation.from_matrix(rotation).as_rotvec().tolist()
                camera["opencv_tvec"] = (-rotation @ np.array(params["position"])).tolist()
                camera["focal_px"] = float(240 / np.tan(np.deg2rad(params["fovy"] / 2)))
                camera["principal_point"] = [320.0, 240.0]
        config["camera_audit_status"] = (
            "Manual camera edits saved from viewer; recheck image geometry before model comparisons"
        )
        backup_directory.mkdir(parents=True, exist_ok=True)
        (backup_directory / f"config_before_camera_edit_{time_ns()}.json").write_bytes(original)
        descriptor, temporary = tempfile.mkstemp(prefix=".camera_edit_", suffix=".json", dir=target.parent)
        try:
            with os.fdopen(descriptor, "w") as stream:
                json.dump(config, stream, indent=2)
                stream.write("\n")
            Path(temporary).replace(target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        self.changed.clear()
        return names


def camera_preview(image, width, height):
    """Letterbox the actual 640x480 observation, preserving its camera FOV."""
    import cv2

    canvas = np.zeros((height, width, 3), np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    out_width = max(1, min(width, round(image.shape[1] * scale)))
    out_height = max(1, min(height, round(image.shape[0] * scale)))
    x, y = (width - out_width) // 2, (height - out_height) // 2
    canvas[y : y + out_height, x : x + out_width] = cv2.resize(image, (out_width, out_height))
    return canvas
