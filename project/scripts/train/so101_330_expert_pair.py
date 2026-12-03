"""Run the matched 330ep expert-only pair, automatically resuming committed milestones."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import so101_330_task2_ablation as ab

FULL_RUN = ab.LOG
ab.LOG = ab.RESEARCH / "so101_330_expert_task2_20261128"
ab.STORE = ab.STORE.parent / ab.LOG.name
STEPS = (2500, 5000, 10000)
trainable_count = 99_880_992
PREFIXES = ("model.vlm_with_expert.lm_expert.", "model.state_proj.", "model.action_in_proj.",
            "model.action_out_proj.", "model.action_time_mlp_in.", "model.action_time_mlp_out.")


def configure_policy(policy, arm, start):
    from safetensors.torch import load_file

    cfg = policy.config
    cfg.train_expert_only = cfg.freeze_vision_encoder = cfg.train_state_proj = True
    assert not cfg.use_peft
    vlm = policy.model.vlm_with_expert
    vlm.train_expert_only = vlm.freeze_vision_encoder = True
    vlm.set_requires_grad()
    policy.model.set_requires_grad()
    policy.train()
    named = dict(policy.named_parameters())
    active = {n for n, p in named.items() if p.requires_grad}
    expected = {n for n in named if n.startswith(PREFIXES) and ".lm_head." not in n}
    assert active == expected and not vlm.vlm.training
    assert sum(named[n].numel() for n in active) == trainable_count
    if start:
        import torch
        if start == 10000:
            from safetensors import safe_open
            with safe_open(ab.checkpoint(arm,start)/"pretrained_model/model.safetensors",framework="pt",device="cpu") as saved, torch.no_grad():
                for n in active:
                    named[n].copy_(saved.get_tensor(n))
        else:
            state = load_file(str(ab.LOG / arm / f"expert_{start:06d}.safetensors"))
            assert state.keys() == active
            with torch.no_grad():
                for n, value in state.items():
                    named[n].copy_(value)
    ab.write(ab.LOG / arm / "trainable.json", dict(count=trainable_count, names=sorted(active)))


def save(arm, step, policy, optimizer, scheduler):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    dest = ab.checkpoint(arm, step)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        stage = Path(staging) / "checkpoint"
        stage.mkdir()
        if step != 10000:
            path = ab.LOG / arm / f"expert_{step:06d}.safetensors"
            temp = path.with_suffix(".tmp")
            save_file({n:p.detach().cpu().contiguous() for n,p in policy.named_parameters() if p.requires_grad},str(temp))
            os.replace(temp,path)
            torch.save(dict(arm=arm,step=step,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()),
                       stage/"training_state.pt")
            ab.write(stage/"weights.json", dict(base=str(ab.BASE),expert=str(path)))
        else:
            recovery = dest.parent / "final_resume"
            policy.config.optimizer_lr = 1e-5
            policy.config.scheduler_decay_steps = ab.TOTAL
            policy.config.scheduler_warmup_steps = 1500
            policy.config.scheduler_decay_lr = 1e-6
            policy.config.pretrained_path = str(ab.BASE)
            policy.config.push_to_hub = False
            policy.config.repo_id = None
            policy.config._save_pretrained(stage)
            active = {n for n,p in policy.named_parameters() if p.requires_grad}
            trained = {}
            state = policy.state_dict()
            with safe_open(ab.BASE/"model.safetensors",framework="pt",device="cpu") as base:
                assert active <= set(base.keys())
                for n in base.keys():
                    if n in active:
                        trained[n] = state[n].detach().cpu().float().contiguous()
                    else:
                        assert torch.equal(state[n].detach().cpu().float(),base.get_tensor(n).float()), n
            save_file(trained,str(stage/"expert.safetensors"))
            moments = dict(arm=arm,step=step,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict())
            assert moments["scheduler"]["last_epoch"] == step
            if arm == "OFF":
                # Distribute the two permanent optimizer snapshots across the local disks.
                path = ab.LOG/arm/"training_state_010000.pt"
                temp = path.with_suffix(".tmp")
                torch.save(moments,temp)
                os.replace(temp,path)
                (stage/"training_state.pt").symlink_to(path)
            else:
                torch.save(moments,stage/"training_state.pt")
            stage.rename(recovery)
            finish_export(arm)
            return
        stage.rename(dest)


def finish_export(arm):
    """Finish the ordinary model export from a committed, restartable 10k state."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    dest = ab.checkpoint(arm,10000)
    recovery = dest.parent/"final_resume"
    if dest.is_dir():
        if recovery.is_dir():
            shutil.rmtree(recovery)
        return
    # From here even a restart without the 5k optimizer can finish the export.
    check = torch.load(recovery/"training_state.pt",map_location="cpu",weights_only=True,mmap=True)
    assert (check["arm"],check["step"],check["scheduler"]["last_epoch"]) == (arm,10000,10000)
    states = check["optimizer"]["state"].values()
    assert states and all(int(v["step"]) == 10000 for v in states)
    del check,states
    (ab.checkpoint(arm,5000)/"training_state.pt").unlink(missing_ok=True)
    stage = recovery/"export"
    model = stage/"pretrained_model"
    model.mkdir(parents=True,exist_ok=True)
    trained = load_file(str(recovery/"expert.safetensors"))
    with safe_open(ab.BASE/"model.safetensors",framework="pt",device="cpu") as base:
        state = {n:trained[n] if n in trained else base.get_tensor(n) for n in base.keys()}
        save_file(state,str(model/"model.safetensors"),metadata={"format":"pt"})
    shutil.copyfile(recovery/"config.json",model/"config.json")
    for src in ab.BASE.glob("policy_*processor*"):
        shutil.copyfile(src,model/src.name)
    state_path = stage/"training_state.pt"
    if not state_path.exists():
        if arm == "OFF":
            state_path.symlink_to((recovery/"training_state.pt").resolve())
        else:
            os.link(recovery/"training_state.pt",state_path)
    stage.rename(dest)
    shutil.rmtree(recovery)


def run():
    ab.LOG.mkdir(parents=True,exist_ok=True)
    with (ab.LOG/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        ab.STORE.mkdir(parents=True,exist_ok=True)
        settings=json.loads((FULL_RUN/"settings.json").read_text())
        settings.pop("checkpoint_bytes_estimate_per_arm",None)
        settings.update(storage=str(ab.STORE),train_expert_only=True,freeze_vision_encoder=True,
                        train_state_proj=True,use_peft=False,trainable_parameters=trainable_count,
                        milestones=[0,*STEPS],queue=["A/OFF","B/ON"])
        ab.write(ab.LOG/"settings.json",settings)
        for arm in ("OFF","ON"):
            for start,end in zip((0,*STEPS[:-1]),STEPS,strict=True):
                dest=ab.checkpoint(arm,end)
                if not dest.exists():
                    ab.write(ab.LOG/"queue.json",dict(state="training",arm=arm,start=start,end=end,updated=time.time()))
                    subprocess.run([sys.executable,"-u",__file__,"train",arm,str(start),str(end)],check=True)
                    assert dest.is_dir()
                if start:
                    # A committed later checkpoint supersedes these optimizer moments.
                    (ab.checkpoint(arm,start)/"training_state.pt").unlink(missing_ok=True)
            assert (ab.checkpoint(arm,STEPS[-1])/"pretrained_model/model.safetensors").is_file()
        ab.write(ab.LOG/"queue.json",dict(state="complete",arms=["OFF","ON"],step=10000,updated=time.time()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["run","train"])
    parser.add_argument("arm",nargs="?",choices=["OFF","ON"])
    parser.add_argument("start",nargs="?",type=int)
    parser.add_argument("end",nargs="?",type=int)
    args=parser.parse_args()
    if args.mode=="run":
        run()
    else:
        if args.end == 10000 and (ab.STORE/args.arm/"final_resume").is_dir():
            finish_export(args.arm)
            ab.write(ab.LOG/args.arm/"status.json",dict(arm=args.arm,step=10000,state="saved",checkpoint=str(ab.checkpoint(args.arm,10000))))
        else:
            ab.train(args.arm,args.start,args.end,expert_run=sys.modules[__name__])
