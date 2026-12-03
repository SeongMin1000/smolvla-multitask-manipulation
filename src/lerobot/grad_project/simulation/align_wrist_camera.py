"""Local browser camera editor against recorded wrist frames; no robot or policy."""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from lerobot.grad_project.simulation.scene import resolve


def camera_from_controls(camera, values):
    """Offsets use startup camera axes; Euler XYZ rotations also start from baseline."""
    from scipy.spatial.transform import Rotation

    v = np.asarray(values, dtype=float)
    if v.shape != (7,) or not np.isfinite(v).all():
        raise ValueError("Expected seven finite camera controls")
    if np.any(np.abs(v[:3]) > 100) or np.any(np.abs(v[3:6]) > 90) or not 10 <= v[6] <= 120:
        raise ValueError("Translation limit100mm, rotation90deg, FOV10..120deg")
    axes = np.asarray(camera["xyaxes"]).reshape(2, 3)
    rotation = np.stack([*axes, np.cross(*axes)], axis=1)
    # Positive third control is forward, while MuJoCo camera +Z points backward.
    position = np.asarray(camera["position"]) + rotation @ (v[:3] * [0.001, 0.001, -0.001])
    rotation = rotation @ Rotation.from_euler("xyz", v[3:6], degrees=True).as_matrix()
    return {"position": position.tolist(), "xyaxes": rotation[:, :2].T.ravel().tolist(), "fovy": v[6]}


def png_uri(image):
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class WristAlignment:
    def __init__(self, config, scene, cases, plan, frames, output, camera="wrist", references=None):
        from PIL import Image

        from lerobot.grad_project.simulation.camera_editor import CameraEditor
        from lerobot.grad_project.simulation.environment import SO101Environment

        self.config = copy.deepcopy(config)
        if camera not in ("top", "wrist"):
            raise ValueError("Camera must be top or wrist")
        self.camera = camera
        self.env = SO101Environment(scene, config, render=True)
        self.editor = CameraEditor(self.env)
        self.baseline = self.editor.parameters(camera)
        self.output = output
        self.cases = []
        prepared = []
        for case in cases if references is None else []:
            episode, frame, color = case["episode"], case["frames"][0], case["color"]
            source = plan[str(episode)]
            with np.load(resolve(source["source"])) as data:
                state = data["state"][frame].copy()
            image_path = frames / f"ep{episode}_{color}_f{frame}_wrist.png"
            prepared.append({"episode": episode, "frame": frame, "state": state,
                             "blocks": source["blocks"], "image": str(image_path),
                             "label": f"시연 {episode} · {color} · 프레임 {frame}"})
        for case in prepared if references is None else references:
            episode, frame = case["episode"], case["frame"]
            if camera == "top" and frame != 0:
                raise ValueError("Top alignment requires episode frame0 only")
            state = np.asarray(case["state"], dtype=float)
            image_path = resolve(case["image"])
            with Image.open(image_path) as image:
                if image.size != (640, 480):
                    raise ValueError("Reference must be original640x480")
                real = png_uri(np.asarray(image.convert("RGB")))
            self.cases.append({"label": case["label"],
                               "state": state, "blocks": copy.deepcopy(case["blocks"]), "real": real,
                               "episode": episode, "frame": frame, "image": str(image_path)})
        if not self.cases:
            raise ValueError("No reference cases")

    def render(self, index, values):
        from scipy.spatial.transform import Rotation

        if not isinstance(index, int) or not 0 <= index < len(self.cases):
            raise ValueError("Invalid case index")
        params = camera_from_controls(self.baseline, values)
        axes = np.array(params["xyaxes"]).reshape(2, 3)
        quat = Rotation.from_matrix(np.stack([*axes, np.cross(*axes)], axis=1)).as_quat()
        cam = self.env.id("camera", self.camera)
        self.env.model.cam_pos[cam] = params["position"]
        self.env.model.cam_quat[cam] = quat[[3, 0, 1, 2]]
        self.env.model.cam_fovy[cam] = params["fovy"]
        case = self.cases[index]
        self.env.reset(case["state"], case["blocks"])
        self.editor.changed.add(self.camera)
        return {"sim": png_uri(self.env.image(self.camera)), "real": case["real"],
                "camera": params, "label": case["label"]}

    def save(self, index, values):
        result = self.render(index, values)
        self.output.mkdir(parents=True, exist_ok=True)
        target = self.output / "candidate_config.json"
        if not target.exists():
            target.write_text(json.dumps(self.config, indent=2) + "\n")
        self.editor.save(target, self.output / "backups")
        # Preserve all scene-specific initial states/layouts separately from the camera recipe.
        if self.camera == "top":
            references = [{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                           for k, v in c.items() if k != "real"} for c in self.cases]
            (self.output / "initial_scene_references.json").write_text(json.dumps(references, indent=2))
            candidate = json.loads(target.read_text())
            candidate["initial_state"] = self.cases[index]["state"].tolist()
            candidate["initial_blocks"] = copy.deepcopy(self.cases[index]["blocks"])
            candidate.pop("initial_held_color", None)
            descriptor, temporary = tempfile.mkstemp(dir=target.parent, suffix=".json")
            try:
                with os.fdopen(descriptor, "w") as stream:
                    json.dump(candidate, stream, indent=2)
                    stream.write("\n")
                Path(temporary).replace(target)
            finally:
                Path(temporary).unlink(missing_ok=True)
        metadata = {"controls": values, "reference": self.cases[index]["image"],
                    "camera": result["camera"], "source_mode": "recorded observation.state; static pose",
                    "note": "Initial block poses only; no image warp, robot offset changes, or policy rollout."}
        (self.output / "last_edit.json").write_text(json.dumps(metadata, indent=2) + "\n")
        from PIL import Image

        case = self.cases[index]
        with Image.open(case["image"]) as real:
            Image.blend(real.convert("RGB"), Image.fromarray(self.env.image(self.camera)), .5).save(
                self.output / "saved_overlay50.png"
            )
        return {"path": str(target), "message": "후보 저장 완료. 현재 시뮬 및 기본 설정은 변경하지 않았습니다."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--camera", choices=("top", "wrist"), default="wrist")
    parser.add_argument("--references", type=Path, help="Scene-specific image/state/blocks; Top requires frame0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8877)
    args = parser.parse_args()
    if args.references:
        references = json.loads(args.references.read_text())
        cases, plan = [], {}
    else:
        if args.camera == "top" or args.frames is None or args.plan is None:
            parser.error("Use --references for Top; wrist requires --frames and --plan")
        references = None
        cases = json.loads((args.frames / "review_cases.json").read_text())
        plan = json.loads(args.plan.read_text())["episodes"]
    app = WristAlignment(json.loads(args.config.read_text()), args.scene, cases, plan,
                         args.frames, args.output_dir, args.camera, references)
    page = resolve("project/assets/simulation/wrist_alignment.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, status=200, content_type="application/json"):
            data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if urlparse(self.path).path == "/":
                self.reply(page, content_type="text/html")
            elif self.path == "/api/info":
                self.reply({"cases": [c["label"] for c in app.cases],
                            "camera": app.camera,
                            "initial": [0, 0, 0, 0, 0, 0, app.baseline["fovy"]]})
            else:
                self.reply({"error": "Not found"}, 404)

        def do_POST(self):
            # Keep writable endpoints local to this browser origin.
            origin = self.headers.get("Origin")
            if origin and origin != f"http://127.0.0.1:{args.port}":
                self.reply({"error": "Invalid origin"}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 4096:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                if self.path == "/api/render":
                    self.reply(app.render(data["case"], data["values"]))
                elif self.path == "/api/save":
                    self.reply(app.save(data["case"], data["values"]))
                else:
                    self.reply({"error": "Not found"}, 404)
            except (ValueError, KeyError, TypeError) as exc:
                self.reply({"error": str(exc)}, 400)

        def log_message(self, format, *args):
            pass

    # A single server thread owns the MuJoCo renderer/context and serializes edits.
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"{args.camera} alignment ready: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        app.env.close()


if __name__ == "__main__":
    main()
