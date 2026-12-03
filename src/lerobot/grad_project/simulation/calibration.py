"""Explicit image/robot correspondences for a draft MuJoCo scene, in metres and RGB."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
COLORS = ("red", "yellow", "wood", "green", "blue")


@dataclass
class MotorUnits:
    """First five axes in degrees; jaw0..100 mapped separately to a CAD hinge.

    Encoder span is a prior from the saved follower calibration. CAD zero alignment
    and correspondence to historical filming remain unverified, exposed in config.
    """

    jaw_closed_rad: float
    jaw_span_rad: float
    offsets_deg: tuple = (0, 0, 0, 0, 0)

    def to_sim(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1] != 6 or not np.isfinite(values).all():
            raise ValueError("Expected six finite physical commands")
        result = np.deg2rad(values)
        result[..., :5] = np.deg2rad(values[..., :5] + np.asarray(self.offsets_deg))
        result[..., 5] = self.jaw_closed_rad + values[..., 5] * self.jaw_span_rad / 100
        return result

    def from_sim(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1] != 6 or not np.isfinite(values).all():
            raise ValueError("Expected six finite joint values")
        result = np.rad2deg(values)
        result[..., :5] -= np.asarray(self.offsets_deg)
        result[..., 5] = (values[..., 5] - self.jaw_closed_rad) * 100 / self.jaw_span_rad
        return result


def camera_parameters(params):
    import cv2

    params = np.asarray(params, dtype=np.float64)
    rotation = cv2.Rodrigues(params[:3])[0]
    position = -rotation.T @ params[3:6]
    # OpenCV axes: right/down/forward; MuJoCo: right/up/backward.
    axes = rotation.T @ np.diag([1.0, -1.0, -1.0])
    focal = float(np.exp(params[6]))
    return {
        "position": position.tolist(),
        "xyaxes": axes[:, :2].T.ravel().tolist(),
        "fovy": float(np.rad2deg(2 * np.arctan(240 / focal))),
        "focal_px": focal,
        "principal_point": [320.0, 240.0],
        "opencv_rvec": params[:3].tolist(),
        "opencv_tvec": params[3:6].tolist(),
    }


def project(points, camera):
    import cv2

    f = camera["focal_px"]
    cx, cy = camera["principal_point"]
    intrinsic = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return cv2.projectPoints(
        np.asarray(points, dtype=np.float64),
        np.array(camera["opencv_rvec"]),
        np.array(camera["opencv_tvec"]),
        intrinsic,
        None,
    )[0][:, 0]


def table_intersections(pixels, camera, height):
    """Intersect camera rays with a horizontal plane; never a depth measurement."""
    import cv2

    uv = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    rotation = cv2.Rodrigues(np.array(camera["opencv_rvec"]))[0]
    origin = np.array(camera["position"])
    direction = (
        np.c_[(uv - np.array(camera["principal_point"])) / camera["focal_px"], np.ones(len(uv))] @ rotation
    )
    if np.any(np.abs(direction[:, 2]) < 1e-8):
        raise ValueError("Ray is parallel to table")
    distance = (height - origin[2]) / direction[:, 2]
    if np.any(distance <= 0):
        raise ValueError("Plane is behind the camera")
    return origin + distance[:, None] * direction


def fit_camera(samples):
    """Estimate pose and one focal value; fixed principal point, no lens distortion.

    Reports interleaved held-out ruler points separately; these are geometric
    calibration diagnostics, not policy test episodes or real-world validation.
    """
    import cv2
    from scipy.optimize import least_squares

    xyz = np.array([[*r["robot_xy_m"], r["robot_z_m"]] for r in samples], dtype=np.float64)
    uv = np.array([r["pixel"] for r in samples], dtype=np.float64)
    hold = np.arange(len(samples)) % 5 == 0

    def fit(selected):
        def error(params):
            return (project(xyz[selected], camera_parameters(params)) - uv[selected]).ravel()

        results = []
        for focal in (400, 700, 1100):
            intrinsic = np.array([[focal, 0, 320], [0, focal, 240], [0, 0, 1.0]])
            ok, rvec, tvec = cv2.solvePnP(xyz[selected], uv[selected], intrinsic, None)
            if not ok:
                continue
            initial = np.r_[rvec.ravel(), tvec.ravel(), np.log(focal)]
            result = least_squares(error, initial, loss="soft_l1", f_scale=3, max_nfev=300)
            results.append(result)
        return camera_parameters(min(results, key=lambda r: np.mean(error(r.x) ** 2)).x)

    training_camera = fit(~hold)
    heldout_error = np.linalg.norm(project(xyz[hold], training_camera) - uv[hold], axis=1)
    final_camera = fit(np.ones(len(samples), dtype=bool))
    all_error = np.linalg.norm(project(xyz, final_camera) - uv, axis=1)
    return final_camera, {
        "points": len(samples),
        "point_error_mean_px": float(all_error.mean()),
        "point_error_max_px": float(all_error.max()),
        "coordinate_rmse_px": float(np.sqrt(np.mean(all_error**2) / 2)),
        "heldout_count": int(hold.sum()),
        "heldout_point_error_mean_px": float(heldout_error.mean()),
        "heldout_point_error_max_px": float(heldout_error.max()),
        "assumptions": "Historical ruler XYZ; fixed320,240 principal point; square pixels; distortion0; horizontal plane. Does not establish robot CAD or historical camera correctness.",
    }


def block_detections(image, roi_y=(90, 420)):
    """Initial object-pose proposals from RGB masks, never a policy success label."""
    import cv2

    hsv = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV)
    ranges = {
        "red": [(0, 70, 30, 12, 255, 255), (170, 70, 30, 179, 255, 255)],
        "yellow": [(17, 80, 70, 40, 255, 255)],
        "wood": [(8, 20, 65, 35, 130, 220)],
        "green": [(40, 45, 25, 90, 255, 255)],
        # The filmed blue block is very dark navy, sometimes violet under AWB.
        # Contour area/shape rejects the much larger purple arm component.
        "blue": [(95, 35, 5, 150, 255, 150)],
    }
    detections = {}
    for color, bands in ranges.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for low_h, low_s, low_v, high_h, high_s, high_v in bands:
            mask |= cv2.inRange(hsv, (low_h, low_s, low_v), (high_h, high_s, high_v))
        mask[: roi_y[0]] = 0
        mask[roi_y[1] :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        choices = []
        for contour in contours:
            area = cv2.contourArea(contour)
            rect = cv2.minAreaRect(contour)
            width, height = rect[1]
            if (
                not 150 < area < 4500
                or min(width, height) < 8
                or max(width, height) / min(width, height) > 2.5
            ):
                continue
            choices.append((area, rect))
        if choices:
            area, rect = max(choices, key=lambda c: c[0])
            detections[color] = {
                "pixel": list(rect[0]),
                "rect_pixels": cv2.boxPoints(rect).tolist(),
                "area_px": area,
            }
    return detections
