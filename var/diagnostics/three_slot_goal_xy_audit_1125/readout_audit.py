"""Read-only crossed-layout inference at reset and gradients on fixed training samples."""
from pathlib import Path
import csv
import json
import torch
from lerobot.grad_project.simulation.panda_three_slots import ThreeSlots, Layout, layouts
from lerobot.grad_project.training.train_three_slot_off import load_hybrid_checkpoint, LeRobotDataset, make_smolvla_pre_post_processors
from lerobot.grad_project.training import three_slot_goal_xy as g

folder=Path(__file__).resolve().parent
data=Path('var/custom_goal_pair/three_slot_25layouts_75ep_20261123')
run=data/'goal_xy_experiment/model'
torch.set_num_threads(2)
def write_csv(name, rows):
    with (folder/name).open('w',newline='') as stream:
        w=csv.DictWriter(stream, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def initial_locations():
    ck=run/'checkpoints/030000'
    policy=load_hybrid_checkpoint(ck).eval()
    read=g.load_readout(ck,'cuda')
    ref={int(r['layout_id']):float(r['goal_xy_initial_error_mm']) for r in csv.DictReader((run/'final_test/episodes.csv').open())}
    rows=[]
    for (i, train),(j, test) in zip(layouts('train',25),layouts('eval',25,5),strict=True):
        for center_split, a in [('train',train),('test',test)]:
            for spawn_split, b in [('train',train),('test',test)]:
                env=ThreeSlots(Layout(a.center,b.spawn),512)
                try:
                    env.start()
                    rgb=env.images()[0]
                    with torch.inference_mode():
                        image=torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255
                        images,_=policy.prepare_images({g.CAMERA:image})
                        pred=read.head(policy.model.vlm_with_expert.embed_image(images[0]).float())[0]
                        xy=pred * g.SCALE_M + pred.new_tensor(g.ORIGIN)
                        delta=(xy-xy.new_tensor(a.center))*1000
                        dist=delta.norm().item()
                    if center_split==spawn_split=='test':
                        assert abs(dist-ref[j])<.1,(dist,ref[j])
                    rows.append(dict(train_id=i,test_id=j,goal=center_split,block=spawn_split,
                                     dx_mm=delta[0].item(),dy_mm=delta[1].item(),error_mm=dist))
                finally: env.close()
    write_csv('crossed_layouts.csv',rows)
    print('crossed layout inference complete',flush=True)

def gradients():
    ds=LeRobotDataset('local/panda_three_slots_75ep',root=(data/'lerobot').resolve(),video_backend='pyav',
                      delta_timestamps={'action':[i/20 for i in range(50)]})
    meta=json.loads((data/'lerobot/meta/three_slot_layouts.json').read_text())
    labels=g.episode_targets(data/'lerobot')
    samples=[]
    for t in range(3):
        for name,frame in [('grasp_descent',45),('branch',225),('release_rise',259)]:
            idx=[ds.meta.episodes[e['episode_index']]['dataset_from_index']+frame for e in meta if e['layout_id'] in (2,7,14,21) and e['task']==('left','center','right')[t]]
            samples.append((t,name,torch.utils.data.default_collate([ds[int(k)] for k in idx])))
    rows=[]
    for step in [2500,10000,30000]:
        ck=run/'checkpoints'/f'{step:06d}'
        model=load_hybrid_checkpoint(ck).train()
        read=g.load_readout(ck,'cuda')
        pre,_=make_smolvla_pre_post_processors(model.config,ds.meta.stats)
        shared=[p for n,p in model.named_parameters() if p.requires_grad and 'lora_' in n and ('vision_model' in n or 'connector' in n)]
        assert shared
        for t,phase,raw in samples:
            batch=pre(raw)
            torch.manual_seed(3317)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                (act,_),pred=read.run(model,batch,model)
            xy=torch.nn.functional.smooth_l1_loss(pred.float(),labels[raw['episode_index']].to('cuda'))
            a=torch.cat([v.flatten() for v in torch.autograd.grad(act,shared,retain_graph=True)])
            z=torch.cat([v.flatten() for v in torch.autograd.grad(.1*xy,shared)])
            rows.append(dict(step=step,task=t,phase=phase,grad_norm_ratio=(z.norm()/a.norm()).item(),
                             cosine=torch.nn.functional.cosine_similarity(a,z,dim=0).item()))
        del model,read,pre
        print('gradient probe',step,flush=True)
    write_csv('sample_gradients.csv',rows)

if __name__ == "__main__":
    initial_locations()
    gradients()
