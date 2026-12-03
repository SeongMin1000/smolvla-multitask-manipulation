import ast,json,shutil
from pathlib import Path
import numpy as np,mujoco
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.calibration import MotorUnits
P=Path('/home/eslab/lerobot/var/sim/gripper_mapping_audit_20261113');B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';F=P.parent/'postgrasp_fork_20261113'
# Reuse the saved static-sweep function verbatim, adding one actuator-gain intervention.
source=(P/'scripts/so101_jaw_mapping_audit.py').read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run');fn=ast.get_source_segment(source,node);fn=fn.replace('def run(ep,cmd,offset_native=0):','def run(ep,cmd,offset_native=0,kp=80):');fn=fn.replace('for i in range(30):',"e.model.actuator_gainprm[aid,0]=kp;e.model.actuator_biasprm[aid,1]=-kp\n for i in range(30):");exec(compile(fn,'saved_static_sweep_with_gain_probe','exec'))
rows=[]
for ep in [353,372]:
 for kp in [5,10,20,40,80]:
  for cmd in [0,21.4]:
   r,t=run(ep,cmd,kp=kp);r['kp']=kp;rows.append(r)
(P/'gain_probe.json').write_text(json.dumps(rows,indent=2));shutil.copy2('/tmp/so101_jaw_gain_probe.py',P/'scripts/so101_jaw_gain_probe.py')
for ep in [353,372]:
 for kp in [5,10,20,40,80]:
  s=[r for r in rows if r['episode']==ep and r['kp']==kp];print(ep,kp,'feedback change',s[1]['feedback_native']-s[0]['feedback_native'],'hold',s[1]['held_last6'],'force',s[1]['mean_moving_normal_N'])
