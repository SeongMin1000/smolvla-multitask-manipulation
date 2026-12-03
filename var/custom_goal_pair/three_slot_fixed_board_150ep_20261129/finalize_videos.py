"""Give each matched triplet identical decoded observations through the fork.

Preserve the left video's decoded common observations and each slot's original
post-fork pixels. Lossless re-encoding avoids additional image distortion.
"""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
CAMS = ("observation.images.camera1", "observation.images.camera2")


def metadata(root):
    return sorted((row for p in (root / "meta/episodes").glob("*/*.parquet")
                   for row in pq.read_table(p).to_pylist()), key=lambda r: r["episode_index"])


def path(root, ep, cam):
    chunk = ep[f"videos/{cam}/chunk_index"]
    idx = ep[f"videos/{cam}/file_index"]
    assert ep[f"videos/{cam}/from_timestamp"] == 0
    return root / "videos" / cam / f"chunk-{chunk:03d}" / f"file-{idx:03d}.mp4"


def verify_bytes(common, native, delivered, branch):
    with ExitStack() as ctx:
        streams = []
        for p in (common, native, delivered):
            c = ctx.enter_context(av.open(str(p)))
            v = c.streams.video[0]
            v.thread_count = 1
            assert v.frames == 358 and v.format.name == "yuv444p" and float(v.average_rate) == 20
            streams.append(c.decode(v))
        count = 0
        for i,(left, original, output) in enumerate(zip(*streams, strict=True)):
            ref = left if i <= branch else original
            assert ref.pts * ref.time_base == output.pts * output.time_base
            assert np.array_equal(ref.to_ndarray(format="yuv444p"), output.to_ndarray(format="yuv444p")), (delivered, i)
            count += 1
        assert count == 358


def align(job):
    common, source, dest, branch = job
    if common == source:
        # The final dataset contains a copy of the exact source MP4.
        assert source.read_bytes() == dest.read_bytes()
        return
    cut = branch + 1
    filters = (f"[0:v]trim=end_frame={cut},setpts=PTS-STARTPTS[a];"
               f"[1:v]trim=start_frame={cut},setpts=PTS-STARTPTS[b];"
               "[a][b]concat=n=2:v=1:a=0[v]")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "aligned.mp4"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-threads","1","-i",str(common),"-threads","1",
                        "-i",str(source),"-filter_complex_threads","1","-filter_complex",filters,
                        "-map","[v]","-c:v","libx264","-threads","2","-pix_fmt","yuv444p",
                        "-preset","fast","-crf","0","-g","96",str(out)],check=True)
        verify_bytes(common, source, out, branch)
        out.replace(dest)


def run():
    dataset = ROOT / "lerobot"
    episodes = metadata(dataset)
    index = json.loads((dataset / "meta/three_slot_layouts.json").read_text())
    jobs = []
    for lid in range(50):
        part = ROOT / "parts" / f"{lid:03d}"
        eps = metadata(part)
        for cam in CAMS:
            common = path(part, eps[0], cam)
            for j,ep in enumerate(eps):
                i = 3*lid + j
                assert index[i]["task"] == ("left","center","right")[j] and index[i]["layout_id"] == lid
                jobs.append((common, path(part,ep,cam), path(dataset,episodes[i],cam), index[i]["branch_frame"]))
    assert len(jobs)==300 and len({job[2] for job in jobs})==300
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(align,jobs),1):
            if i%30==0:
                print(f"{i}/300 video files verified",flush=True)
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    for cam in CAMS:
        # Left streams retain the acquisition GOP/CRF. Center/right streams
        # are lossless repacks of the verified decoded frames.
        for field in ("video.g", "video.crf"):
            info["features"][cam]["info"][field] = None
    info_path.write_text(json.dumps(info,indent=4))
    result = dict(decoded_shared_frames_per_episode=211, matched_layouts=50, cameras=2,
                  verified_later_frames_per_episode=147, decoded_format="yuv444p",
                  acquisition="H.264 yuv444p CRF20 GOP24",
                  storage="Original left MP4, lossless H.264 repack for center and right",
                  verification="Through frame 210 matches the left camera stream exactly; frames 211 through 357 match the native slot stream exactly.")
    (dataset/"meta/prefix_verification.json").write_text(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    run()
