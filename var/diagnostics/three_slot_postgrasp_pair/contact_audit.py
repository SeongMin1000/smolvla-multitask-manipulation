"""Measure table and gripper contact independently of the target footprint in failed evaluations."""
import csv
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.grad_project.simulation import three_slot_experiment as exp
from lerobot.grad_project.simulation.panda_three_slots import ThreeSlots, SLOTS, HZ, LINE, CELL

OUT = Path(__file__).resolve().parent
PRIVATE = Path("var/custom_goal_pair")
MODELS = {"vanilla": PRIVATE/"three_slot_off_30000",
          "corl": PRIVATE/"three_slot_25layouts_75ep_20261123/goal_xy_experiment/model"}

def geometry(env, task):
    pos = env.position()
    rotation = env.sim.data.body_xmat[env.body].reshape(3,3)
    extent = (np.abs(rotation) @ env.half)[:2]
    delta = pos[:2]-env.targets[SLOTS.index(task)]
    inner = (CELL-LINE)/2
    signed_overhang = (np.abs(delta)+extent-inner)*1000
    outer = (np.abs(pos[:2]-env.center)+extent-np.array([inner, inner+CELL]))*1000
    return dict(overhang_mm=float(max(signed_overhang)), outer_overhang_mm=float(max(outer)),
                dx_mm=float(1000*delta[0]), dy_mm=float(1000*delta[1]), xy_mm=float(np.linalg.norm(delta)*1000),
                center_out=bool(max(np.abs(delta))>inner), xyz=pos.tolist(),
                extent_xy_mm=(1000*extent).tolist(), tilt_deg=float(np.rad2deg(np.arccos(np.clip(rotation[2,2],-1,1)))),
                gripper_touch=bool(env.check_contact(env.robots[0].gripper,env.block)),
                table_support=bool(env.check_contact(env.block,'table_collision')))
class Traced(ThreeSlots):
    def start(self):
        self.recording=False
        obs=super().start()
        self.frame=0
        self.lift_frame=None
        self.touchdown=None
        self.first_open=None
        self.first_clear=None
        self.last_grip=None
        self.recording=True
        return obs

    def step(self,action):
        result=super().step(action)
        if self.recording:
            self.frame+=1
            if self.lift_frame is None:
                if self.position()[2]>self.board+self.half[2]+.02 and self._check_grasp(self.robots[0].gripper,self.block):
                    self.lift_frame=self.frame
            if self.lift_frame is not None:
                if self.first_open is None and action[-1]<0:
                    self.first_open=dict(frame=self.frame,**geometry(self,self.task))
                if self.touchdown is None and self.check_contact(self.block,'table_collision'):
                    self.touchdown=dict(frame=self.frame,**geometry(self,self.task))
                if self.touchdown and self.first_clear is None and self.check_contact(self.block,'table_collision') and not self.check_contact(self.robots[0].gripper,self.block):
                    self.first_clear=dict(frame=self.frame,**geometry(self,self.task))
            self.last_grip=float(action[-1])
        return result

def audit(name,run):
    with (run/'final_test/episodes.csv').open() as f:
        rows={(int(r['layout_id']),r['task']):r for r in csv.DictReader(f) if r['success']=='False'}
    dest=OUT/(name+'_replay.json')
    saved=json.loads(dest.read_text()) if dest.exists() else {}
    pending={key for key in rows if f'{key[0]:02}-{key[1]}' not in saved}
    if not pending:return
    selected=[k for k in rows if k in pending]
    schedule=iter(selected)
    def factory(layout,size):
        i,t=next(schedule)
        assert np.allclose(layout.center,json.loads(rows[i,t]['center']),rtol=0,atol=1e-12)
        env=Traced(layout,size)
        env.task=t
        return env
    def record(result,env):
        i,t=result['layout_id'],result['task']
        orig=rows[i,t]
        assert env.task==t and result['initial_sha256']==orig['initial_sha256'] and result['seed']==int(orig['seed'])
        last=geometry(env,t)
        displacement=float(np.linalg.norm(np.array(last['xyz'])-json.loads(orig['final_xyz']))*1000)
        saved[f'{i:02}-{t}']=dict(orig_failure=orig['failure'],replay_failure=result['failure'],end=last,
            original_displacement_mm=displacement,lift_frame=env.lift_frame,touchdown=env.touchdown,first_clear=env.first_clear,
            first_open=env.first_open,final_grip_action=env.last_grip,frames=result['steps'])
        temp=dest.with_suffix('.tmp')
        temp.write_text(json.dumps(saved))
        temp.replace(dest)
        print(name,len(saved),f'{i:02}-{t}',orig['failure'],result['failure'],round(last['overhang_mm'],1),flush=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        args=SimpleNamespace(layouts=25,offset=5,device='cuda',output=Path(tmp),horizon=500,replan=10,image_size=512)
        exp.evaluate_checkpoint(args,'matched',run/'checkpoints/030000',select_episode=lambda i,t:(i,t) in pending,
                                make_env=factory,on_episode=record)
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    for name,run in MODELS.items():
        audit(name,run)
        gc.collect()
        torch.cuda.empty_cache()
