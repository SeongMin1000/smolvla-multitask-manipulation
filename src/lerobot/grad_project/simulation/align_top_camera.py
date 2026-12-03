"""Compare a real Top frame with MuJoCo and adjust forward/height/pitch together.

Optional matched checker intersections constrain the bottom image in addition to
the target. Saves separate candidates; never modifies the input config.
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from pathlib import Path
from time import time_ns

import numpy as np

from lerobot.grad_project.simulation.calibration import project
from lerobot.grad_project.simulation.fit_top_corners import current_camera, evaluate
from lerobot.grad_project.simulation.workspace import measured_bounds


class Alignment:
    """Three parameters: horizontal forward metres, height metres, down degrees."""

    def __init__(self, config, points):
        self.base = copy.deepcopy(config)
        self.points = copy.deepcopy(points)
        camera = current_camera(config)
        self.position = np.asarray(camera["position"])
        self.forward = -self.position[:2] / np.linalg.norm(self.position[:2])
        axes = np.asarray(camera["xyaxes"]).reshape(2, 3)
        self.rotation = np.stack([*axes, np.cross(*axes)], axis=1)

    def config(self, values):
        from scipy.spatial.transform import Rotation

        forward, height, down = np.asarray(values, dtype=float)
        result = copy.deepcopy(self.base)
        camera = result["cameras"]["top"]
        position = self.position.copy()
        position[:2] += self.forward * forward
        position[2] += height
        if position[2] <= self.base["table"]["height_m"]:
            raise ValueError("Camera must remain above the board")
        rotation = self.rotation @ Rotation.from_rotvec([np.deg2rad(-down), 0, 0]).as_matrix()
        camera["position"] = position.tolist()
        camera["xyaxes"] = rotation[:, :2].T.ravel().tolist()
        camera.update(current_camera(result))
        camera["calibration_status"] = "Interactive forward/height/pitch candidate; inspect independent landmarks"
        result["camera_audit_status"] = "Interactive Top candidate; fixed FOV/geometry; no physical calibration"
        return result

    def optimize(self, values):
        from scipy.optimize import least_squares

        rows = [r for r in self.points if r.get("pixel") is not None]
        if len(rows) < 4:
            raise ValueError("Need at least four point pairs")
        xyz = np.asarray([r["xyz_m"] for r in rows], dtype=float)
        pixels = np.asarray([r["pixel"] for r in rows], dtype=float)

        def residual(v):
            return (project(xyz, current_camera(self.config(v))) - pixels).ravel()

        result = least_squares(residual, values, bounds=([-.1, -.1, -10], [.1, .1, 10]),
                               loss="soft_l1", f_scale=2, x_scale=[.02, .02, 2], max_nfev=400)
        if not result.success:
            raise ValueError(result.message)
        return result.x


def checker_points(config):
    """Known lattice intersections on exposed checkerboard, not on covered paper."""
    table = config["table"]
    back, front, left, right = measured_bounds(table)
    checker = table["checker"]
    square = checker["square_m"]
    ox, oy = checker["origin_x_m"], checker["origin_y_m"]
    px0, px1, py0, py1 = table["paper"]["bounds_m"]
    result = []
    for i in range(int(np.ceil((back - ox) / square)), int(np.floor((front - ox) / square)) + 1):
        for j in range(int(np.ceil((left - oy) / square)), int(np.floor((right - oy) / square)) + 1):
            x, y = ox + i * square, oy + j * square
            if px0 <= x <= px1 and py0 <= y <= py1:
                continue
            result.append({"label": f"checker_{i}_{j}", "xyz_m": [x, y, table["height_m"] + .00004]})
    return result


def comparison(real, simulated, blend=False, real_opacity=.3):
    import cv2

    alpha = float(np.clip(real_opacity, 0, 1))
    right = cv2.addWeighted(real, alpha, simulated, 1 - alpha, 0) if blend else simulated
    canvas = np.full((790, 1280, 3), 245, dtype=np.uint8)
    canvas[30:510, :640] = real
    canvas[30:510, 640:] = right
    # Same 2x scale in both axes, preserving shape of the bottom 60 image rows.
    canvas[540:660] = cv2.resize(real[420:480], (1280, 120), interpolation=cv2.INTER_NEAREST)
    canvas[670:790] = cv2.resize(right[420:480], (1280, 120), interpolation=cv2.INTER_NEAREST)
    for text, point in (("REAL DATASET", (10, 20)),
                        (f"OVERLAY: real{alpha:.0%}" if blend else "MUJOCO", (650, 20)),
                        ("BOTTOM x2: real above / sim below", (10, 530))):
        cv2.putText(canvas, text, point, cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
    return canvas


def main():
    import cv2
    from scipy.spatial.transform import Rotation

    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--points", type=Path, help="Saved real pixel / XYZ pairs, optional")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--render-only", action="store_true", help="Save baseline comparison without desktop GUI")
    args = parser.parse_args()
    real = cv2.imread(str(args.image))
    if real is None or real.shape[:2] != (480, 640):
        parser.error("Use an original uncropped640x480 Top frame")
    original = json.loads(args.config.read_text())
    rows = json.loads(args.points.read_text()) if args.points else []
    alignment = Alignment(original, rows)
    base_count = len(alignment.points)
    lattice = checker_points(original)
    values = np.zeros(3)
    pending = None
    adding = False
    blend = True
    opacity = .3
    message = "Click OVERLAY button / O:toggle; Real opacity% slider; A:pairs F:fit R:reset U:undo S:save Esc:exit"
    controls = "Camera controls (1000 = original)"
    window = "Top alignment: actual frame vs current scene"
    names = ["Forward0.1mm", "Height0.1mm", "Down0.01deg"]

    def read_values():
        raw = np.array([cv2.getTrackbarPos(n, controls) - 1000 for n in names])
        return raw * [.0001, .0001, .01]

    def set_values(v):
        raw = np.rint(np.asarray(v) / [.0001, .0001, .01]).astype(int) + 1000
        for name, value in zip(names, raw, strict=True):
            cv2.setTrackbarPos(name, controls, int(np.clip(value, 0, 2000)))

    def mouse(event, x, y, flags, data):
        nonlocal pending, message, blend
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if 1100 <= x < 1280 and 0 <= y < 30:
            blend = not blend
            return
        if not adding or not 30 <= y < 510:
            return
        if x >= 640:
            camera = current_camera(alignment.config(read_values()))
            pixels = project([r["xyz_m"] for r in lattice], camera)
            distances = np.linalg.norm(pixels - [x - 640, y - 30], axis=1)
            index = int(np.argmin(distances))
            if distances[index] <= 15:
                pending = copy.deepcopy(lattice[index])
                message = f"Selected {pending['label']}; click SAME intersection in LEFT real image"
            else:
                message = "Click a visible checker intersection marker within15px in RIGHT sim image"
        elif pending is not None:
            pending["pixel"] = [x, y - 30]
            if any(r["label"] == pending["label"] for r in alignment.points):
                message = "That intersection is already included; U undoes last added pair"
            else:
                alignment.points.append(pending)
                message = f"Added {pending['label']}; select another RIGHT sim intersection or press F"
            pending = None

    with tempfile.TemporaryDirectory(prefix="so101_alignment_") as temporary:
        env = SO101Environment(build(original, Path(temporary) / "scene"), original)
        try:
            camera_id = env.id("camera", "top")
            if not args.render_only:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window, 1280, 790)
                cv2.namedWindow(controls, cv2.WINDOW_NORMAL)
                for name in names:
                    cv2.createTrackbar(name, controls, 1000, 2000, lambda value: None)
                cv2.createTrackbar("Real opacity %", controls, 30, 100, lambda value: None)
                cv2.setMouseCallback(window, mouse)
            dirty = True
            last_state = None
            while True:
                if not args.render_only:
                    values = read_values()
                    opacity = cv2.getTrackbarPos("Real opacity %", controls) / 100
                state = (tuple(values), blend, opacity, adding, len(alignment.points),
                         pending["label"] if pending else None, message)
                if state != last_state:
                    dirty = True
                    last_state = state
                if dirty:
                    config = alignment.config(values)
                    camera = config["cameras"]["top"]
                    axes = np.asarray(camera["xyaxes"]).reshape(2, 3)
                    rotation = np.stack([*axes, np.cross(*axes)], axis=1)
                    env.model.cam_pos[camera_id] = camera["position"]
                    env.model.cam_quat[camera_id] = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
                    env.mj.mj_forward(env.model, env.data)
                    simulated = env.image("top")[..., ::-1].copy()
                    canvas = comparison(real, simulated, blend, opacity)
                    if adding:
                        pixels = project([r["xyz_m"] for r in lattice], current_camera(config))
                        for u, v in pixels:
                            if 0 <= u < 640 and 0 <= v < 480:
                                cv2.circle(canvas, (640 + round(u), 30 + round(v)), 3, (0, 220, 255), 1)
                    for row in alignment.points:
                        if row.get("pixel") is not None:
                            x, y = np.rint(row["pixel"]).astype(int)
                            cv2.circle(canvas, (x, y + 30), 3, (0, 220, 0), 1)
                    title = (f"forward{values[0]*100:+.2f}cm height{values[1]*100:+.2f}cm "
                             f"down{values[2]:+.2f}deg | pairs{len(alignment.points)}")
                    canvas[:30, 640:] = 245
                    cv2.putText(canvas, title, (650, 20), cv2.FONT_HERSHEY_SIMPLEX, .36, (0, 0, 0), 1)
                    cv2.rectangle(canvas, (1100, 1), (1278, 28), (90, 150, 90) if blend else (160, 160, 160), -1)
                    cv2.putText(canvas, f"OVERLAY {'ON' if blend else 'OFF'} {opacity:.0%}",
                                (1106, 20), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
                    cv2.putText(canvas, message, (5, 522), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 1)
                    dirty = False
                if args.render_only:
                    key = ord("s")
                else:
                    cv2.imshow(window, canvas)
                    key = cv2.waitKey(30) & 0xFF
                    if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                if key in (ord("o"), ord("O")):
                    blend = not blend
                elif key in (ord("a"), ord("A")):
                    adding = not adding
                    blend = False
                    pending = None
                    message = "Click RIGHT sim checker marker, then SAME point in LEFT real frame"
                elif key in (ord("u"), ord("U")) and len(alignment.points) > base_count:
                    alignment.points.pop()
                elif key in (ord("r"), ord("R")):
                    set_values(np.zeros(3))
                elif key in (ord("f"), ord("F")):
                    try:
                        fitted = alignment.optimize(values)
                        set_values(fitted)
                        message = "Fitted forward/height/pitch; inspect BOTTOM and independent features before saving"
                    except ValueError as exc:
                        message = str(exc)
                elif key in (ord("s"), ord("S")):
                    # Read trackbars again so saving immediately after F cannot save the old preview.
                    saved_values = values if args.render_only else read_values()
                    saved_config = alignment.config(saved_values)
                    destination = args.output_dir / f"save_{time_ns()}"
                    build(saved_config, destination)
                    (destination / "points.json").write_text(json.dumps(alignment.points, indent=2) + "\n")
                    diagnostics = evaluate(saved_config, alignment.points)[1] if alignment.points else []
                    report = {"source_config": str(args.config.resolve()), "real_image": str(args.image.resolve()),
                              "forward_m_height_m_down_deg": saved_values.tolist(), "points": diagnostics,
                              "real_overlay_opacity": opacity,
                              "limits": "Fixed geometry/intrinsics; matched points fit is not independent validation."}
                    (destination / "alignment.json").write_text(json.dumps(report, indent=2) + "\n")
                    # Save fresh RGB without annotation, using the exact saved pose.
                    saved_camera = saved_config["cameras"]["top"]
                    saved_axes = np.asarray(saved_camera["xyaxes"]).reshape(2, 3)
                    env.model.cam_pos[camera_id] = saved_camera["position"]
                    env.model.cam_quat[camera_id] = Rotation.from_matrix(
                        np.stack([*saved_axes, np.cross(*saved_axes)], axis=1)
                    ).as_quat()[[3, 0, 1, 2]]
                    env.mj.mj_forward(env.model, env.data)
                    saved_rgb = env.image("top")[..., ::-1].copy()
                    cv2.imwrite(str(destination / "comparison.png"), comparison(real, saved_rgb))
                    cv2.imwrite(str(destination / "overlay.png"), comparison(real, saved_rgb, True, opacity))
                    cv2.imwrite(str(destination / "top.png"), saved_rgb)
                    print(f"SAVED: {destination.resolve()}\nConfig: {destination / 'config.json'}", flush=True)
                    message = f"Saved {destination.name}; input config unchanged"
                    if args.render_only:
                        break
        finally:
            env.close()
            if not args.render_only:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
