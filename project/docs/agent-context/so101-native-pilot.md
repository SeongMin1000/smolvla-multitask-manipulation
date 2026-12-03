# SO-101 sim-native automatic demonstration pilot

2026-11-19. User requested a separate SO-101 feasibility test before replacing
the current Panda environment. Existing Panda training/data/config are unchanged.

## Named-pose workflow added (2026-11-19)

### Current default: dataset-direction grasp roll (2026-11-19)

User authorized changing basic wrist roll toward the recorded grasp direction.
`pose_recipe`/PoseFlow CLI now default `grasp_roll_offset_deg=-90`: rotate the
desired upright grasp frame around its axis, NOT add90deg blindly to all motor
commands or calibration. Observe/complete retain the previous saved mapping.
Before this change Observe native roll~-93deg, but Cartesian grasp solver set
~+30/-25deg for red/yellow. New grasp values~-68/-117deg (layout0). Existing
real-to-CAD roll offset~-86deg is an imperfect historical reference, not new
calibration; source dataset values must not be copied directly into native IK.

- Same local5mm preclose clearance,15mm lift, friction0.5 and native force limits.
- Task2 uses the new roll throughout upright central-hover/vertical descent.
- Task1 transports with the approved60mm arc and turns toward slot axes before
  release. Initial roll-only tests with block yaw+/-12deg slightly crossed the
 48mm slot bounds (submillimetre); they are retained in `roll90_slot1/2`. Final
  aligned variants pass. This is a placement change, not altered success criteria.
- Final six tests: `roll90_aligned_slot{0,1,2}`,`roll90_stack{0,1,2}`; all pass
 150/150frames=5sec final stability,12preclose approaches have zero block contact,
 min clearance lower bound4.808mm. Still2blocks/scripted sim, not5block collection.
- `--grasp-roll-offset-deg 0` reproduces approvedv2 controls/joints/block positions
 framewise exactly (`roll90_legacy_regression`). Both layout0 videos exactly match
 final scored traces. No physical robot/configuration/Panda training modified.
- Viewer: `http://127.0.0.1:8896/roll.html`; summary/source snapshot beside it.

New-roll adaptive grid screen attempted, but retained candidates were disconnected:
`zones_roll90_v1` and `zones_roll90_v2` failed connectedness validation. No new grid
adopted. Old16zones must NOT be reused as validated for the new roll. Grid CLI keeps
explicit historical0default for reproducibility; use `--grasp-roll-offset-deg -90`
to inspect the new candidate. Pitched rotation now optionally accounts for the
off-axis task point in radial-plane construction; this alone did not resolve the
remaining constraints. Actual tilted approach/closure/transport still unvalidated.

### Real575 grasp review requested by user

`inspect_575_grasps.py` exports actual Top/Wrist clips for Task1 ep0/176/352 and
Task2 ep353/464/574, all5colors (30grasps). Uses original575 prefix in the
original865 cache, excludes HIL/additional placements. Closure event: action
gripper<10 for>8frames, median observedgripper>10; exactly5per selected episode.
120approach/closing/closed/after frames visually reviewed; videos30fps1280x480,
all30framecounts verified. Report saves source/frame indices, action and follower
state, selection, video sync caveat and hashes. No model inference or sim replay.
Viewer: `http://127.0.0.1:8896/real575_grasps/index.html`.

Observed variable arm/wrist posture with near/far/lateral block positions and
oblique side-clamping approaches; not one fixed upright approach everywhere.
Some block/finger relative alignment changes during closing. Do not infer exact
table-relative pitch from wrist_flex alone: raw closed wrist_flex spans16.44..72.53
in these30examples, but shoulder/elbow and physical zeros also determine pose.
Therefore prior10/16zones are approach-recipe-limited results, NOT SO101 maximum
physical reach. Future expansion needs position-dependent approach/descent and
actual block/contact checks; arbitrary fixed10/20deg tilt is not a real-data fit.
Approved scripted central Stack Hover/vertical descent remains unchanged.

### SO-101 spawn zones (2026-11-19, after motion approval)

Update: user explicitly allowed tilted picking. `--approach-mode adaptive` now
searches one radial pitch per zone (0,-10,-20,-30,-40,-50,+10,+20,+30deg), preferring
upright. Rotation is Rz(radial azimuth)*Ry(pitch)*Rz(block yaw-radial azimuth).
The same pitch must pass all9micropositions,3block yaws and3heights; all original
FOV, native limits, margin, collision and symmetry filters remain. The actual
PoseFlow collector is unchanged: these poses are candidate approach plans, not
yet a connected tilted grasp-to-transport controller. Stack Hover and descent
stay upright. Source: `so101_grid_zones.py::adaptive_screen`.

Adaptive result:16zones (previous10 all retained), rows4/10/2; new zones require
-10 or-20deg pitch. Still no complete ring; far-side cells fail at least one
approach constraint. Results/screens: `var/so101_native_pilot/zones_tilt_v1/`;
viewer `http://127.0.0.1:8896/zones_tilt_v1/index.html`.1000random5block layouts
passed symmetry/connectedness/footprint/75mm spacing checks. No new physical
grasp success claim. Zone IDs are local to each report, NOT stable between grids.

User approved the revised motion and requested a grid for this separate arena.
`so101_grid_zones.py` uses the compiled 40x40x20mm block size, current painted
target geometry, fixed `top` external camera, native CAD joint limits and the
approved upright approach/65mm hover. No camera, target, motor or Panda changes.

- Cells: world-X75mm x world-Y62.5mm (1.875x1.5625 block widths), tiled exactly
  from a5mm gap outside the target's black border. Mirror axis world-Y=-5.2686mm,
  the actual target centre; row direction is world X, away from the robot.
- 52 paper-contained geometric candidates;10 accepted symmetric, connected
  cells. At world-X82.135mm: Z01-Z04,2left/2right; at157.135mm: Z05-Z10,3left/3right.
  Far side and adjacent side cells cannot meet this upright approach recipe;
  a full surrounding ring is NOT claimed. Rejected cells/reasons are retained.
- Per-cell filter: entire cell/block-height volume inside the external640x480
  FOV with2% image margin;9position samples(+/-4mm),3yaw samples(-15/0/+15deg),
  TCP heights11/26/65mm; bounded IK, >=0.5deg joint margin, robot/self/table
  penetration rejection at0.2mm. Static sampled feasibility, not grasp success,
  continuous path collision clearance, all possible yaw, or visibility under
  every robot occlusion. Centre-near microspawns only, not arbitrary cell points.
- Five-block sampler: distinct zones, +/-4mm offset, +/-15deg yaw, whole rotated
  block inside its cell with1mm padding, >=75mm centre distance.1000random layouts
  passed; minimum75.008mm, all10zones sampled. This is not a balanced scenario CSV.
- `SO101Environment.set_zone_overlay(bool)` displays projected boundaries/IDs
  on Top images only when `spawn_zones` is present. Default OFF. Overlay changes
  neither physics nor camera; off restores identical raw pixels. Debug display
  must stay off for training/collection. HTML also shows rejected cells and plan.

Artifacts: `var/so101_native_pilot/zones_v2/{report.json,example_config.json,
example_layout.json,index.html,top_zones.png,plan.png}`.
Viewer: `http://127.0.0.1:8896/zones_v2/index.html`.
Generate fresh outputs with `python -m lerobot.grad_project.simulation.so101_grid_zones
--output <new-directory>` using the existing flowvla interpreter/MUJOCO_GL=egl.
Next: physical scripted grasp/transport checks per zone before scenario collection.
Validation: grid sampler/geometry audits and overlay on/off physics/pixel identity
passed. Existing simulation/workspace pytest suite:17passed,1pre-existing failure
in the legacy default scene's observe gripper (27.207977 vs runtime45). Reproduced
with the pre-overlay environment implementation in memory; legacy config untouched.

### Latest motion revision: clearance and upright transport

User requested more finger clearance, upright Stack Hover/vertical descent,
short initial lift and continuous transport; Task1 should have a2–3block-height
arc. Current `so101_pose_flow.py` now implements:

- Approach TCP shifted5mm away from fixed finger, opening1.15rad (previous.95).
  Block-yaw alignment retained. Before closing, check all descent frames for
  block/robot contact and certify>=3mm separation on both fingers.
- Clearance uses a conservative lower bound: segmented mesh vertices transformed
  into the block's oriented frame, distance between containing bounds. MuJoCo
  mesh-distance queries sporadically returned false zero on parallel faces;
  failed diagnostic runs are preserved (`motion_v2*`, `smooth_stack2`).
- Lift15mm with.1s settling, then transport. Grasp guard checks bilateral/no-support
  contact above20mm for final3frames; this supersedes earlier45mm/.5s lift guard.
- Task1: held-block Cartesian parabola to final slot, exact planned peak centre
  height60mm (bottom~50mm),4s quintic timing. No separate horizontal traverse
  and final vertical-placement segment.
- Task2: a single upright transit to central block-centre(.27,0,.075), then
  straight vertical descent with no pitch change. This replaces17cm/-40deg hover;
  native wrist limits prevent keeping that old height with vertical fingers.
  Measured in-hand local offset converts block path to TCP commands.
- Actual joint controls/physical contacts only; friction0.5 and force limits
  unchanged. Observe/complete logic retained. Still2active blocks, not5.

Final scored runs: `smooth_verified_{slot,stack}{0,1,2}`; all6pass150frames/5s
final stability. All12approaches have0preclose contact frames; minimum fixed
finger clearance bound4.745mm. Across transport/descent max gripper tilt0.203deg;
Task2 downward segments maximum block lateral span0.149mm. Task1 peaks~59.8mm.
Two-block duration46.77s(slot),50.30s(stack). These are developmental physics
checks, not policy/generalization evaluation. A taller tower requires a new
reachable-hover/path audit;7.5cm is not enough for a5block tower.

Viewer: `http://127.0.0.1:8896/motion.html` (before/after videos, measured path plot,
pregrasp/hover/release snapshots). `smooth_summary.json`, `smooth_source.py`,
`smooth_manifest.json` preserve results/source. Videos from`smooth_{slot,stack}0`
are framewise exact matches for final controls, joints and block positions;
only the clearance diagnostic changed. Prior pose-flow outputs remain intact.

User subsequently requested original graduation-dataset poses/transitions.
Implemented separately in `src/lerobot/grad_project/simulation/so101_pose_flow.py`,
subclassing the native pilot. Outputs `var/so101_native_pilot/pose_flow_{slot,stack}{0,1,2}`;
viewer `http://127.0.0.1:8896/poses.html` has two full videos and a Top/wrist pose
selector. `pose_flow_summary.json` and per-run `pose_mapping.json` retain evidence.

- Observe and task_complete: saved `runtime.json` first5 motor values plus the
  existing `so101_cad_contact_hard.json` visual calibration offsets define native
  pose targets. Native wrist_flex bound requires -1.22486deg adjustment. Existing
  runtime and calibration files are read-only. Normal IK targets remain native
  radians; these offsets are not applied twice to the controller.
- Observe gripper45 maps to0.79487rad, completion gripper0 maps to-0.17453rad.
- Block Hover: per-object IK at65mm task-point height, yaw-aware; quintic joint
  transit from Observe, then Cartesian descent/grasp.
- Stack Hover: retargeted sim-native central TCP(.27,0,.17)m, pitch-40deg, yaw0.
  This is NOT an exact replay of saved stack_hover angles or a physically
  validated real pose. Smooth joint transit, then central Cartesian descent
  while rotating fingers upright, then precise release.
- Task1 goes directly to each assigned slot after grasp; no Stack Hover.
- After red, retreat vertically for clearance then return to Observe before
  approaching yellow. After yellow, return directly to task_complete while
  closing the gripper. No unnecessary intermediate final Observe pause.
- Both tasks now manipulate TWO blocks; task1 red/yellow slots at(.27,+/- .05),
  task2 red/yellow two-layer stack. Other colours still inactive.

All three development layouts passed both tasks, with150frames=5s stability.
Slot duration52.43s, stack61.9s. Max Observe/completion joint error0.0373deg;
central-hover TCP error<0.8mm. These are simulation tracking errors, not
real-to-simulation calibration accuracy. Videos for layout0 visually inspected.
IK nonmutation, CAD limits, friction0.5, no welds, phase ordering and final
stability were checked. No learned-policy test or new training dataset yet.

Run (choose a fresh output directory):

```bash
MUJOCO_GL=egl PYTHONPATH=src UV_NO_CACHE=1 uv run --no-project \
  --python /home/eslab/miniconda3/envs/flowvla/bin/python python \
  -m lerobot.grad_project.simulation.so101_pose_flow \
  --output var/so101_native_pilot/new_pose_stack --task stack --layout-index 0 --render
```

## Scope and implementation

- Source: `src/lerobot/grad_project/simulation/so101_native_pilot.py`.
- Output: `var/so101_native_pilot/`; `index.html` has two full videos;
  `summary.json` includes all six final development trials and earlier failures.
- Reuses existing SO-101 CAD and segmented finger contacts, a separate generated
  MuJoCo scene, and 4x4x2cm blocks. This is not a robosuite robot registration.
- Native CAD joint limits, zero historical encoder offsets. First five joints
  planned in radians. A separate `MjData` performs IK; live physics is advanced
  only with joint position actuators after reset. 30Hz controls, 600Hz physics.
- Existing motor kp80/kv4 and force bounds +/-3.35Nm retained. Gravity
  feedforward adjusts position commands using qfrc_bias/kp; actual controls are
  recorded. These are simulation priors, not identified real motor parameters.
- Finger/block sliding friction0.5. No object attachment, weld, teleport,
  external object force, or forced success. Zero equality constraints checked.
- Expert uses ground-truth block position/yaw and held-object offset. This is
  scripted demonstration generation, not an image policy or SmolVLA rollout.
- Other three blocks are inactive. Full five-block tasks remain untested.

## Results

Final three development layouts: base red(.20,-.075), yellow(.20,.075), yaw0;
offset(+.015,+.010), yaw+12deg; offset(-.010,-.010), yaw-12deg (metres).

| Task | Trials | Results | Simulated duration |
|---|---:|---|---:|
| Red pickup -> slot | 3 | 3 completed | 27.5s each |
| Red pickup/place -> yellow pickup/stack | 3 | 3 completed | 46.5s each |

- Lift: bilateral finger contact and no support, block centre above45mm for
  final0.5s of lift. Nine pickups across six final trials pass.
- Slot: whole block footprint inside48x48mm slot at(.27,-.05), uprightwithin10deg,
  on table, no robot contact, TCP clearance>80mm; all hold for5s.
- Stack: redwithin8mm of(.27,0), upper block xy error<6mm, z difference20+/-3mm,
  direct red/yellow support contact, upright/released/clear; all hold for5s.
- Final stability motion<2mm; observed maximum finger penetration across the
  final trials about0.24mm. This is solver overlap, not material compliance.
- These layouts were used during controller development; not unseen test data,
  statistical success rates, real-world validation, or learned model results.

Development failures retained:90mm retreat was IK-infeasible; changed to65mm.
Fixed yaw failed both rotated layouts; added block-yaw-aware IK without changing
friction or actuator forces. Result directories prefixed`final_` on rotated
layouts are historical failed fixed-yaw trials; `summary.json` explicitly lists
the final six (`final_slot0`, `yaw_slot1/2`, `final_stack0`, `yaw_stack1/2`).

Video `slot_video_v2/rollout.mp4` has exactly the same825 commands, actual joint
states and block positions as stricter scored `final_slot0`; checked framewise.
Stack video is directly from`final_stack0`. Visually inspected placement and
released stable two-layer stack. Source snapshot/hash retained in output.

## Reproduce

Use a new output directory; existing runs are never overwritten:

```bash
MUJOCO_GL=egl PYTHONPATH=src UV_NO_CACHE=1 uv run --no-project \
  --python /home/eslab/miniconda3/envs/flowvla/bin/python python \
  -m lerobot.grad_project.simulation.so101_native_pilot \
  --output var/so101_native_pilot/new_stack_run --task stack --layout-index 1 --render
```

Omit `--render` for physics-only. Use `--task slot` for one-block placement.
Next work if requested: five-block reachability/path planning and complete
task collection, then randomized demonstrations and newly trained policy.
