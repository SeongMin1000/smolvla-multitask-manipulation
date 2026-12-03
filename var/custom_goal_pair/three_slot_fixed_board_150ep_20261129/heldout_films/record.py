"""Record all held-out rollouts with the original evaluation function and RNG seeds."""
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from lerobot.grad_project.simulation.panda_three_slots import ThreeSlots
from lerobot.grad_project.simulation.three_slot_experiment import evaluate_checkpoint

RUN=Path('/mnt/sda1/lerobot_experiments/panda_fixed_board_150_expert_only_30k_20261130')
OUT=Path(__file__).resolve().parent
MEDIA=Path('var/sites/panda-heldout-150/dist/media').resolve()


class Recorded(ThreeSlots):
    def start(self):
        self.frames=None
        obs=super().start()
        self.frames=[self.sim.get_state()]
        self.frame_step=0
        return obs

    def step(self,action):
        result=super().step(action)
        if getattr(self,'frames',None) is not None:
            self.frame_step+=1
            if self.frame_step%2==0:
                self.frames.append(self.sim.get_state())
        return result

    def film(self,target):
        if self.frame_step%2:
            self.frames.append(self.sim.get_state())
        tmp=target.with_suffix('.partial.mp4')
        args=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1024x512','-framerate','10','-i','pipe:0','-vf','scale=768:384','-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-threads','2','-crf','24','-movflags','+faststart',str(tmp)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
            try:
                for state in self.frames:
                    self.sim.set_state(state)
                    self.sim.forward()
                    proc.stdin.write(np.concatenate(self.images(),axis=1).tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(str(target))
        tmp.replace(target)


def film(shard):
    torch.set_num_threads(2)
    original={(int(r['layout_id']),r['task']):r for r in csv.DictReader((RUN/'final_test/episodes.csv').open())}
    def selected(i,slot):
        key=f'{i:02}-{slot}'
        return i%2==shard and not ((OUT/(key+'.json')).exists() and (MEDIA/(key+'.mp4')).exists())
    def saved(row,env):
        index=row['layout_id'];slot=row['task'];ref=original[index,slot];key=f'{index:02}-{slot}'
        assert np.array_equal(row['spawn'],json.loads(ref['spawn'])) and np.array_equal(row['center'],json.loads(ref['center']))
        assert row['seed']==int(ref['seed'])
        same=all(row[k]==(ref[k]=='True') for k in ('success','placed','returned','lifted')) and row['actual_slot']==ref['actual_slot']
        meta=dict(outcome_match=same,success=bool(row['success']),initial_match=row['initial_sha256']==ref['initial_sha256'],
                  step_delta=int(row['steps'])-int(ref['steps']),endpoint_delta_mm=float(1000*np.linalg.norm(np.array(row['final_xyz'])-json.loads(ref['final_xyz']))))
        env.film(MEDIA/(key+'.mp4'))
        (OUT/(key+'.json')).write_text(json.dumps(meta))
        print(key,meta,flush=True)
    if any(selected(i,s) for i,s in original):
        with TemporaryDirectory(dir=OUT) as tmp:
            args=SimpleNamespace(output=Path(tmp),device='cuda',layouts=25,offset=5,image_size=512,horizon=500,replan=10,eval_board_center=(-.1,0.))
            evaluate_checkpoint(args,'heldout',RUN/'checkpoints/030000',select_episode=selected,make_env=Recorded,on_episode=saved)

if __name__=='__main__':
    if len(sys.argv)>1:
        film(int(sys.argv[1]))
    else:
        with ThreadPoolExecutor(2) as workers:
            jobs=[workers.submit(subprocess.run,[sys.executable,'-u',__file__,str(i)],check=True) for i in range(2)]
            for job in jobs:job.result()
