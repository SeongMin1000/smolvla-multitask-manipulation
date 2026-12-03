"""Private, revision-pinned backup of a fixed list of old smoke-test tensors."""
import hashlib
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

OUT = Path(__file__).resolve().parent
SDA = Path("/mnt/sda1/lerobot_experiments")
SYSTEM = Path("/home/eslab/lerobot/outputs/train")
REPO = "eslab1234/lerobot-smoke-checkpoint-archive-20261129"

def selections():
    files = []
    groups = [
        (SDA, "panda_adaptive500_expertonly_150k_20261120", ["smoke"], "000008"),
        (SDA, "smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019", ["smoke_OFF", "smoke_GLOBAL"], "000012"),
        (SDA, "smolvla_575base_pcgrad_seeds1001_1002_10k_20261019", ["smoke_seed1001_OFF","smoke_seed1001_GLOBAL"], "000012"),
        (SDA, "smolvla_865base_branch247_split25_fp32_pcgrad_pilot_1000step_seed42_20261016", ["smoke_OFF","smoke_GLOBAL","smoke_MODULE"], "000015"),
        (SDA, "smolvla_865base_branch247_split25_releasew4_1000step_seed42_20261017", ["smoke_WEIGHT1","smoke_WEIGHT4"], "000015"),
        (SYSTEM, "smolvla_position_late_pilot_20261029", ["smoke/A","smoke/B"], "040008"),
    ]
    for disk, exp, variants, step in groups:
        for variant in variants:
            ck = disk / exp / variant / "checkpoints" / step
            paths = [ck / "pretrained_model/model.safetensors"]
            if step == "000015":
                paths.append(ck / "training_state/optimizer_state.safetensors")
            for p in paths:
                assert p == p.resolve(strict=False)
                files.append((p, ("sda1/" if disk==SDA else "system/")+str(p.relative_to(disk))))
    return files

def checksum(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    mode=sys.argv[1]
    assert mode in {"list","upload","prune","restore","prune-verified"}
    pairs=selections()
    if mode=="list":
        print(len(pairs),[(str(d),round(sum(p.stat().st_size for p,_ in pairs if p.is_relative_to(d) and p.is_file())/2**30,2)) for d in (SDA,SYSTEM)])
        return
    api=HfApi(endpoint="https://huggingface.co",token=True)
    if mode == "upload":
        api.create_repo(REPO,private=True,repo_type="model",exist_ok=True)
    assert api.model_info(REPO).private is True
    manifest=OUT / "archive.json"
    rows=json.loads(manifest.read_text()) if manifest.exists() else {}
    if mode == "prune-verified":
        deadline=time.monotonic()+3*3600
        while True:
            rows=json.loads(manifest.read_text()) if manifest.exists() else {}
            verified=[(p,rel) for p,rel in pairs if rel in rows and p.exists()]
            for p,rel in verified:
                prune_one(api,rows[rel],p,rel)
            if len(rows)==len(pairs):
                return
            if time.monotonic()>=deadline:
                raise TimeoutError("Waiting for further verified remote checkpoints")
            time.sleep(15)
    if mode == "restore":
        rel=sys.argv[2]
        row=rows[rel]
        dest=dict((remote,local) for local,remote in pairs)[rel]
        if dest.exists():
            assert checksum(dest)==row["sha256"]
            return
        dest.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            downloaded=Path(hf_hub_download(REPO,rel,revision=row["revision"],local_dir=tmp,token=True))
            assert downloaded.stat().st_size==row["bytes"] and checksum(downloaded)==row["sha256"]
            downloaded.rename(dest)
        return
    if mode == "upload":
        pending=[(p,rel) for p,rel in pairs if rel not in rows]
        # Upload similar checkpoints together so shared tensor chunks only travel once.
        for start in range(0,len(pending),5):
            batch=pending[start:start+5]
            ops=[CommitOperationAdd(path_in_repo=rel,path_or_fileobj=str(p)) for p,rel in batch]
            stats=[p.stat() for p,rel in batch]
            print("Backing up", [rel for p,rel in batch], flush=True)
            revision=api.create_commit(repo_id=REPO,operations=ops,commit_message="Back up retired smoke-test tensors",num_threads=4).oid
            remote={entry.path:entry for entry in api.get_paths_info(REPO,[rel for p,rel in batch],revision=revision)}
            for (p,rel),st,op in zip(batch,stats,ops,strict=True):
                entry=remote[rel]
                digest=checksum(p)
                assert entry.size==st.st_size and entry.lfs.sha256==digest
                assert (p.stat().st_mtime_ns,p.stat().st_size)==(st.st_mtime_ns,st.st_size)
                rows[rel]=dict(local=str(p),revision=revision,sha256=digest,bytes=st.st_size)
                print("Verified backup",rel,revision,flush=True)
            tmp=manifest.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows,indent=2));tmp.replace(manifest)
    for p,rel in pairs:
        if mode=="prune":
            row=rows[rel]
            if not p.exists():continue
            prune_one(api,row,p,rel)

def prune_one(api,row,p,rel):
    assert api.model_info(REPO).private is True
    st=p.stat()
    entry=api.get_paths_info(REPO,[rel],revision=row["revision"])[0]
    assert entry.path==rel and entry.lfs.sha256==row["sha256"]==checksum(p) and row["bytes"]==entry.size==st.st_size
    assert p.stat().st_ino==st.st_ino and p.stat().st_mtime_ns==st.st_mtime_ns
    p.unlink()
    print("Reclaimed",str(p),st.st_size,flush=True)

if __name__=="__main__":
    main()
