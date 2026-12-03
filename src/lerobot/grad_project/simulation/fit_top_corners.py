"""Click real 640x480 frame landmarks and fit a candidate Top camera at fixed FOV.

Choose paper or target corners to fit; other corners check the assumed
paper/target registration. Never overwrite the input configuration.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.calibration import camera_parameters, project


def landmarks(config, fit_group="target", target_edge="inner"):
    """Clockwise from robot-side, negative-Y corner; explicit target paint edge."""
    table = config["table"]
    x0, x1, y0, y1 = table["paper"]["bounds_m"]
    cx, cy, _ = table["target_center_m"]
    w, length = table["target_width_m"], table["target_length_m"]
    if target_edge == "outer":
        w += 2 * table["border_m"]
        length += 2 * table["border_m"]
    rows = []
    groups = (
        ("paper", (x0, x1, y0, y1), table["height_m"] + 0.0001),
        ("target", (cx - w / 2, cx + w / 2, cy - length / 2, cy + length / 2), table["height_m"]),
    )
    for group, bounds, z in sorted(groups, key=lambda item: item[0] != fit_group):
        a, b, c, d = bounds
        for name, xy in (
            ("rear_left", (a, c)), ("rear_right", (a, d)),
            ("front_right", (b, d)), ("front_left", (b, c)),
        ):
            row = {"label": f"{group}_{name}", "xyz_m": [*xy, z], "use_for_fit": group == fit_group}
            if group == "target":
                row["target_edge"] = target_edge
            rows.append(row)
    return rows


def current_camera(config):
    """Derive projection from actual MJCF pose/FOV, not potentially stale metadata."""
    import cv2

    camera = config["cameras"]["top"]
    axes = np.asarray(camera["xyaxes"]).reshape(2, 3)
    right = axes[0] / np.linalg.norm(axes[0])
    up = axes[1] - right * np.dot(right, axes[1])
    up /= np.linalg.norm(up)
    rotation = np.diag([1, -1, -1]) @ np.stack([right, up, np.cross(right, up)])
    focal = 240 / np.tan(np.deg2rad(camera["fovy"] / 2))
    return camera_parameters(np.r_[cv2.Rodrigues(rotation)[0].ravel(),
                                          -rotation @ camera["position"], np.log(focal)])


def fit(config, rows):
    import cv2
    from scipy.optimize import least_squares

    selected = [r for r in rows if r.get("pixel") is not None and r.get("use_for_fit", True)]
    if len(selected) < 4:
        raise ValueError("Need at least four fit points. Click four fit corners or supply --points JSON.")
    xyz = np.asarray([r["xyz_m"] for r in selected], dtype=float)
    uv = np.asarray([r["pixel"] for r in selected], dtype=float)
    if xyz.shape != (len(selected), 3) or uv.shape != (len(selected), 2):
        raise ValueError("Expected xyz_m[3] and pixel[2] for each landmark")
    if not np.isfinite(xyz).all() or not np.isfinite(uv).all():
        raise ValueError("Landmark coordinates must be finite")
    if np.linalg.matrix_rank(xyz - xyz.mean(0)) < 2 or np.linalg.matrix_rank(uv - uv.mean(0)) < 2:
        raise ValueError("Landmarks must not be collinear")
    prior = current_camera(config)
    focal = np.log(prior["focal_px"])
    initial = np.r_[prior["opencv_rvec"], prior["opencv_tvec"]]

    def residual(p):
        return (project(xyz, camera_parameters(np.r_[p, focal])) - uv).ravel()

    result = least_squares(residual, initial, loss="soft_l1", f_scale=2, max_nfev=2000,
                           x_scale="jac")
    camera = camera_parameters(np.r_[result.x, focal])
    rotation = cv2.Rodrigues(np.array(camera["opencv_rvec"]))[0]
    depths = (xyz @ rotation.T + camera["opencv_tvec"])[:, 2]
    if not result.success or np.any(depths <= 0) or camera["position"][2] <= xyz[:, 2].max():
        raise ValueError("No plausible above-board camera fit; check corner identities and pixels")
    diagnostics = []
    for row in rows:
        if row.get("pixel") is None:
            continue
        actual = np.asarray(row["pixel"], dtype=float)
        before = project([row["xyz_m"]], prior)[0]
        after = project([row["xyz_m"]], camera)[0]
        diagnostics.append({**row, "before_pixel": before.tolist(), "after_pixel": after.tolist(),
                            "before_error_px": float(np.linalg.norm(actual - before)),
                            "after_error_px": float(np.linalg.norm(actual - after))})
    return camera, diagnostics


def evaluate(config, rows):
    """Measure clicked pixel error without optimizing or changing any camera value."""
    camera = current_camera(config)
    diagnostics = []
    for row in rows:
        if row.get("pixel") is None:
            continue
        xyz = np.asarray(row["xyz_m"], dtype=float)
        actual = np.asarray(row["pixel"], dtype=float)
        if xyz.shape != (3,) or actual.shape != (2,) or not np.isfinite(np.r_[xyz, actual]).all():
            raise ValueError("Expected finite xyz_m[3] and pixel[2]")
        predicted = project([xyz], camera)[0]
        error = predicted - actual
        distance = float(np.linalg.norm(error))
        diagnostics.append({**row, "use_for_fit": False, "predicted_pixel": predicted.tolist(),
                            "delta_sim_minus_real_px": error.tolist(), "error_px": distance,
                            "before_pixel": predicted.tolist(), "after_pixel": predicted.tolist(),
                            "before_error_px": distance, "after_error_px": distance})
    if not diagnostics:
        raise ValueError("Click at least one visible landmark")
    return camera, diagnostics


def pick(image, rows, evaluate_only=False):
    import cv2

    rows = copy.deepcopy(rows)
    history = []
    window = "Real frame: click corner | S skip | Backspace undo | Enter finish | Esc cancel"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def mouse(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(history) < len(rows):
            rows[len(history)]["pixel"] = [x, y]
            history.append(True)

    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            canvas = image.copy()
            for i, row in enumerate(rows):
                if row.get("pixel") is not None:
                    point = tuple(row["pixel"])
                    cv2.circle(canvas, point, 4, (0, 255, 0), -1)
                    cv2.putText(canvas, str(i + 1), point, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
            title = (f"{len(history)+1}: {rows[len(history)]['label']}"
                     if len(history) < len(rows) else
                     ("Enter: measure CURRENT camera" if evaluate_only else "Enter: fit and save candidate"))
            cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit("Cancelled; input config unchanged")
            if key in (8, 127) and history:
                history.pop()
                rows[len(history)].pop("pixel", None)
            elif key in (ord("s"), ord("S")) and len(history) < len(rows):
                history.append(False)
            elif key in (10, 13):
                return rows
    finally:
        cv2.destroyAllWindows()


def overlay(image, diagnostics):
    import cv2

    image = image.copy()
    for i, row in enumerate(diagnostics):
        actual = tuple(np.rint(row["pixel"]).astype(int))
        predicted = tuple(np.rint(row["after_pixel"]).astype(int))
        cv2.circle(image, actual, 5, (0, 255, 0), 1)
        cv2.drawMarker(image, predicted, (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
        cv2.line(image, actual, predicted, (0, 255, 255), 1)
        cv2.putText(image, str(i + 1), actual, cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 0, 0), 1)
    return image


def main():
    import cv2

    from lerobot.grad_project.simulation.scene import build

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("project/config/simulation/so101_dataset_v1.json"))
    parser.add_argument("--image", type=Path, required=True, help="Original uncropped 640x480 Top frame")
    parser.add_argument("--fit-group", choices=("target", "paper"), default="target")
    parser.add_argument("--target-edge", choices=("inner", "outer"),
                        help="inner=WHITE20x10cm; outer=BLACK24x14cm. With --points explicitly remap target XYZ.")
    parser.add_argument("--points", type=Path, help="Reuse/edit saved points.json; no click window")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Measure CURRENT camera pixel errors only; no fitting or candidate scene")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; input config is never changed")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None or image.shape[:2] != (480, 640):
        parser.error("--image must be an original 640x480 image, without resize/crop")
    config = json.loads(args.config.read_text())
    print("Rear=robot-side edge; left=negative Y, right=positive Y.")
    print(f"Click {args.fit_group.upper()} rear-left, rear-right, front-right, front-left first; then other group.")
    edge = args.target_edge or "inner"
    print(f"Target edge: {edge.upper()} ({'WHITE20x10cm' if edge == 'inner' else 'BLACK24x14cm'}).")
    print("S skips hidden points; do not guess them.")
    print("Evaluation only: camera remains fixed; click visible points, skip others." if args.evaluate_only
          else "Four fit corners required. Other-group points are checks; S skips invisible corners.")
    if args.output_dir.exists():
        parser.error("--output-dir already exists; choose a new path")
    rows = (json.loads(args.points.read_text()) if args.points
            else pick(image, landmarks(config, args.fit_group, edge), args.evaluate_only))
    if args.points and args.target_edge:
        target = {r["label"]: r for r in landmarks(config, target_edge=edge)
                  if r["label"].startswith("target_")}
        for row in rows:
            if row["label"] in target:
                row["xyz_m"] = target[row["label"]]["xyz_m"]
                row["target_edge"] = edge
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "points.json").write_text(json.dumps(rows, indent=2) + "\n")
    if args.evaluate_only:
        camera, diagnostics = evaluate(config, rows)
        errors = np.array([r["error_px"] for r in diagnostics])
        report = {"mode": "evaluate_only", "image": str(args.image.resolve()),
                  "input_config": str(args.config.resolve()), "camera": camera,
                  "points": diagnostics, "mean_error_px": float(errors.mean()),
                  "max_error_px": float(errors.max()),
                  "rms_point_error_px": float(np.sqrt(np.mean(errors**2))),
                  "limitations": "Pixel comparison only; assumes correct point identities/XYZ. No camera fitting."}
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output_dir / "evaluated_config.json").write_text(json.dumps(config, indent=2) + "\n")
        cv2.imwrite(str(args.output_dir / "overlay.png"), overlay(image, diagnostics))
        for row in diagnostics:
            dx, dy = row["delta_sim_minus_real_px"]
            print(f"{row['label']}: {row['error_px']:.2f}px | sim-real dx={dx:+.2f},dy={dy:+.2f}px")
        print(f"Mean={errors.mean():.2f}px; max={errors.max():.2f}px; camera unchanged.")
        print(f"Overlay: {args.output_dir / 'overlay.png'}")
        return
    camera, diagnostics = fit(config, rows)
    candidate = copy.deepcopy(config)
    candidate["cameras"]["top"].update(camera)
    candidate["cameras"]["top"]["calibration_status"] = "Real-frame landmark fit, fixed FOV; see report.json; no physical joint calibration"
    candidate["camera_audit_status"] = "Top candidate fitted from clicked real-frame landmarks; input configuration retained"
    scene = build(candidate, args.output_dir / "scene")
    report = {"image": str(args.image.resolve()), "input_config": str(args.config.resolve()),
              "fixed_fovy": camera["fovy"], "camera": camera, "points": diagnostics,
              "limitations": "Fixed intrinsics/distortion0; assumes correct landmark XYZ and paper/target registration. Fit points are not independent validation."}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    cv2.imwrite(str(args.output_dir / "overlay.png"), overlay(image, diagnostics))
    for row in diagnostics:
        print(f"{row['label']}: {'FIT' if row.get('use_for_fit', True) else 'CHECK'} "
              f"{row['before_error_px']:.2f} -> {row['after_error_px']:.2f}px")
    checks = [r for r in diagnostics if not r.get("use_for_fit", True)]
    if checks and max(r["after_error_px"] for r in checks) > 20:
        print("WARNING: check-point error exceeds20px. Candidate is inconsistent; inspect edge choice/geometry/FOV before use.")
    print(f"Candidate: {scene.parent / 'config.json'}\nOverlay: {args.output_dir / 'overlay.png'}")
    print("Input config unchanged. Use the viewer with --config and --save-config pointing to this candidate.")


if __name__ == "__main__":
    main()
