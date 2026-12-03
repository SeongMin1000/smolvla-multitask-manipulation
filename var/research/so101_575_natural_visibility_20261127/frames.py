"""Extract native Task1 wrist frames at the same release-relative time."""
from pathlib import Path
import sys
import json
import av
import cv2
import numpy as np
import pandas as pd
import pyarrow.dataset as arrow

OUT=Path(__file__).resolve().parent
CACHE=Path("/tmp/so101_natural_release_20261127")
MANIFEST=json.loads((OUT.parent/"575_task1_center_bias_100ep_20261117/manifest.json").read_text())
ROOT=Path(MANIFEST["data_root"])


def main():
    CACHE.mkdir(exist_ok=True)
    sys.path.insert(0,str(Path.cwd()/"project/scripts/tools"))
    from analyze_smolvla_descent_slot_direction import URDFFK
    cycles=pd.read_csv(OUT.parent/"575_demo_placement_audit_20261122/all_cycles.csv").query("task==1").copy()
    excluded=pd.read_csv(OUT.parent/"so101_575_wrist_prompt_20261127/pairs.csv").old_ep.unique()
    cycles=cycles[~cycles.episode.isin(excluded)].copy()
    cycles["frame"]=(cycles.release-29).astype(int)
    assert len(excluded)==14 and cycles.episode.nunique()==339 and len(cycles)==1695
    assert (cycles.frame>cycles.close).all()
    meta=pd.read_parquet(ROOT/"meta/episodes").set_index("episode_index")
    prefix="videos/observation.images.wrist/"
    ids=np.array([meta.at[r.episode,"dataset_from_index"]+r.frame for r in cycles.itertuples()])
    releases=ids+29
    wanted=np.unique(np.concatenate([ids,ids+3,ids-3,releases]))
    data=arrow.dataset(ROOT/"data", format="parquet").to_table(
        columns=["index","observation.state","episode_index","frame_index","task_index"],
        filter=arrow.field("index").isin(wanted)).to_pandas().set_index("index")
    assert (data.task_index==0).all()
    fk=URDFFK(MANIFEST["geometry"]["urdf"]); normal=np.array(MANIFEST["geometry"]["table_plane_normal"])
    def xyz(indices):
        return fk.points(np.stack(data.loc[indices,"observation.state"]))*1000
    q=np.stack(data.loc[ids,"observation.state"]); xyz0=xyz(ids)
    rows=[]
    for i,r in enumerate(cycles.itertuples()):
        m=meta.loc[r.episode]
        assert data.at[ids[i],"frame_index"]==r.frame and data.at[ids[i],"episode_index"]==r.episode
        rows.append(dict(ep=r.episode,color=r.color,frame=r.frame,index=ids[i],
                         video=f"videos/observation.images.wrist/chunk-{int(m[prefix+'chunk_index']):03d}/file-{int(m[prefix+'file_index']):03d}.mp4",
                         ts_frame=round(m[prefix+"from_timestamp"]*30)+r.frame))
    df=pd.DataFrame(rows)
    df[[f"q{i}" for i in range(6)]]=q
    df[["x","y","z"]]=xyz0
    df["height_mm"]=(xyz0-xyz(releases))@normal
    df["vz_mm_s"]=(xyz(ids+3)-xyz(ids-3))@normal*5
    df.to_csv(OUT/"scenes.csv",index=False)
    # Cache only small lossless frames for the visibility measurements. The model
    # separately uses LeRobot's native video and processor for both camera streams.
    for video,group in df.groupby("video",sort=False):
        with av.open(str(ROOT/video)) as container:
            stream=container.streams.video[0]
            for r in group.itertuples():
                dest=CACHE/f"{r.ep:03}_{r.color}.png"
                if dest.exists(): continue
                pts=round(r.ts_frame/30/float(stream.time_base))
                container.seek(pts,stream=stream)
                for frame in container.decode(stream):
                    if frame.pts < pts: continue
                    assert abs((frame.pts-pts)*float(stream.time_base)) < .006, (video,pts,frame.pts)
                    image=frame.to_ndarray(format="bgr24")
                    small=cv2.resize(image,(240,180),interpolation=cv2.INTER_AREA)
                    assert cv2.imwrite(str(dest),small)
                    break
                else: raise ValueError((video,r.ep,r.frame))
    assert all((CACHE/f"{r.ep:03}_{r.color}.png").exists() for r in df.itertuples())
    print("complete",len(df),flush=True)


if __name__=="__main__":
    main()
