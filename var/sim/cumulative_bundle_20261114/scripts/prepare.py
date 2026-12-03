import json,copy,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,mujoco,cv2
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('var/sim/cumulative_bundle_20261114');B=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');U=Path('var/sim/return_surface_texture_20261111');R=Path('var/sim/return_threeway_20261111');surf=ET.parse(U/'scene.xml').getroot();red=ET.parse(R/'red.xml').getroot().find("asset/material[@name='red']");cases=json.load(open(B/'cases.json'));checks=[]
for ep in [353,372]:
 out=P/f'ep{ep}';out.mkdir(exist_ok=True);tree=ET.parse(B/f'ep{ep}/scene.xml');root=tree.getroot();asset=root.find('asset')
 for child in surf.find('asset'):
  if child.get('name','').startswith('surface_'):asset.append(copy.deepcopy(child))
 replacements=[]
 for oldname,newname,mat in [('wrist_roll_follower_so101_v1','surface_mesh0','surface_mat0'),('moving_jaw_so101_v1','surface_mesh1','surface_mat1')]:
  gs=[g for g in root.iter('geom') if g.get('mesh')==oldname and g.get('class')=='visual'];assert len(gs)==1
  g=gs[0];old=copy.deepcopy(g.attrib);g.set('mesh',newname);g.set('material',mat);g.set('rgba','1 1 1 1');replacements.append({'before':old,'after':g.attrib})
 oldred=root.find("asset/material[@name='red']");oldred.set('rgba',red.get('rgba'));tree.write(out/'scene.xml')
 cfg=json.load(open(B/f'ep{ep}/config.json'));cfg['status']='Experimental cumulative appearance candidate; current physical/camera bundle + historical surface UV + red material; no default promotion';cfg['materials']['red']=list(map(float,red.get('rgba').split()));(out/'config.json').write_text(json.dumps(cfg,indent=2))
 a=SO101Environment(B/f'ep{ep}/scene.xml',cfg);b=SO101Environment(out/'scene.xml',cfg)
 fields=['body_pos','body_quat','body_mass','body_inertia','jnt_pos','jnt_axis','jnt_range','pair_friction','pair_solref','pair_solimp','actuator_gainprm','actuator_biasprm','actuator_forcerange','dof_damping','qpos0','cam_pos','cam_quat','cam_fovy']
 differences={k:float(np.max(np.abs(getattr(a.model,k)-getattr(b.model,k)))) for k in fields};assert max(differences.values())<1e-10,differences
 collision=(a.model.geom_contype!=0)|(a.model.geom_conaffinity!=0)
 for k in ['geom_pos','geom_quat','geom_size','geom_friction','geom_solref','geom_solimp']:
  assert np.allclose(getattr(a.model,k)[collision],getattr(b.model,k)[collision],atol=1e-12,rtol=0),k
 initial=next(c for c in cases if c['episode']==ep and c['stage']=='initial');a.reset(initial['state'],initial['blocks']);b.reset(initial['state'],initial['blocks']);maxdiff=0
 for i in range(100):
  cmd=np.array(initial['state']);cmd[:5]+=np.sin(i/20)*np.array([3,4,-3,2,3]);a.step(cmd);b.step(cmd);maxdiff=max(maxdiff,float(abs(a.data.qpos-b.data.qpos).max()))
 assert maxdiff<1e-10,maxdiff
 grids=[]
 for stage in ['initial','release']:
  opts=[c for c in cases if c['episode']==ep and (c['stage']=='initial' if stage=='initial' else c['stage']!='initial')];c=opts[0] if stage=='initial' else next(c for c in opts if c.get('frame') in [326,354])
  a.reset(c['state'],c['blocks']);b.reset(c['state'],c['blocks']);imgs=[a.image('wrist'),b.image('wrist')];grids.append(np.hstack(imgs))
 cv2.imwrite(str(out/'raw_render_comparison.jpg'),cv2.cvtColor(np.vstack(grids),cv2.COLOR_RGB2BGR))
 checks.append({'episode':ep,'physical_and_camera_array_maxdiff':differences,'same_commands_100steps_max_qpos_diff':maxdiff,'replacements':replacements});a.close();b.close()
(P/'compatibility.json').write_text(json.dumps(checks,indent=2));print('COMPATIBLE',flush=True)
