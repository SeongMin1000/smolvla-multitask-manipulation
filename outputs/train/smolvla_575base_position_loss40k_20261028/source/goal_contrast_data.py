"""Read-only visual review material for original865 placement goal supervision."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from lerobot.grad_project.training.lora_sp_preflight import sha, write


class OriginalFrames:
    def __init__(self, root):
        self.root = Path(root)
        self.episodes = pd.read_parquet(self.root / "meta/episodes/chunk-000/file-000.parquet").set_index(
            "episode_index"
        )
        self.info = json.loads((self.root / "meta/info.json").read_text())

    @lru_cache(maxsize=4)
    def decoder(self, path):
        from torchcodec.decoders import VideoDecoder

        return VideoDecoder(str(path), device="cpu", num_ffmpeg_threads=1)

    def image(self, episode, frame, camera="top"):
        row = self.episodes.loc[episode]
        if not 0 <= frame < int(row.length):
            raise ValueError("Frame outside episode")
        key = f"observation.images.{camera}"
        path = self.root / self.info["video_path"].format(
            video_key=key,
            chunk_index=int(row[f"videos/{key}/chunk_index"]),
            file_index=int(row[f"videos/{key}/file_index"]),
        )
        seconds = float(row[f"videos/{key}/from_timestamp"]) + frame / 30
        data = self.decoder(path).get_frame_played_at(seconds)
        if abs(float(data.pts_seconds) - seconds) > 1 / 30 + 1e-4:
            raise ValueError("Video timestamp alignment failed")
        return data.data

    def episode_actions(self, episode):
        row = self.episodes.loc[episode]
        path = self.root / self.info["data_path"].format(
            chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"])
        )
        table = self.parquet(path)
        selected = table[table.episode_index == episode].sort_values("frame_index")
        if len(selected) != int(row.length):
            raise ValueError("Action episode alignment failed")
        return np.stack(selected.action), np.stack(selected["observation.state"])

    @lru_cache(maxsize=2)
    def parquet(self, path):
        return pd.read_parquet(path, columns=["episode_index", "frame_index", "action", "observation.state"])


def review_material(design, out):
    out.mkdir(parents=True, exist_ok=False)
    info = json.loads((design / "data_inspection.json").read_text())
    frames = OriginalFrames(info["data_root"])
    candidates = pd.read_csv(design / "placement_training_candidates.csv")
    rows = []
    for candidate in candidates.itertuples():
        if not np.isfinite(candidate.gripper_release_candidate_frame):
            continue
        episode, release = int(candidate.episode), int(candidate.gripper_release_candidate_frame)
        goal = min(release + 12, int(candidate.length) - 1)
        if goal < release + 3:
            continue
        picks = [0, max(0, release - 40), max(0, release - 1), goal]
        tile = Image.new("RGB", (1280, 270), "white")
        draw = ImageDraw.Draw(tile)
        draw.text(
            (3, 2),
            f"ep{episode} {candidate.task} {candidate.color} release{release} goal{goal}",
            fill="black",
        )
        for j, frame in enumerate(picks):
            array = frames.image(episode, frame).permute(1, 2, 0).numpy()
            tile.paste(Image.fromarray(array).resize((320, 240)), (j * 320, 30))
            draw.text((j * 320 + 5, 16), f"frame{frame}", fill="black")
        tile.save(out / f"episode_{episode:03d}.jpg", quality=90)
        rows.append(
            {
                "episode": episode,
                "task": candidate.task,
                "color": candidate.color,
                "release": release,
                "goal": goal,
                "length": int(candidate.length),
                "reviewed": False,
                "accepted": False,
            }
        )
    for start in range(0, len(rows), 8):
        page = Image.new("RGB", (1280, 270 * min(8, len(rows) - start)), "white")
        for j, row in enumerate(rows[start : start + 8]):
            page.paste(Image.open(out / f"episode_{row['episode']:03d}.jpg"), (0, j * 270))
        page.save(out / f"review_{start // 8:02d}.jpg", quality=90)
    pd.DataFrame(rows).to_csv(out / "review_candidates.csv", index=False)
    write(
        out / "provenance.json",
        {
            "data_root": info["data_root"],
            "candidates_sha256": sha(design / "placement_training_candidates.csv"),
            "decoded": len(rows),
            "success_verified": False,
            "goal_rule": "release+12 capped at episode end; minimum3post-releaseframes; review only",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    review_material(args.design, args.output_dir)


if __name__ == "__main__":
    main()
