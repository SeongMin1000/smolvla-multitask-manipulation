# Custom slot / stack simulation pilot

## Training-layout diagnostic at100k (2026-11-19)

User requested evaluating the same100k checkpoint on training layouts after poor
held-out grasp performance. Existing25k/50k/75k/100k rollouts use validation EPs only.
New CLI: `lerobot.grad_project.simulation.evaluate_five_block_training_layouts`.
Run output: baseline run `train/rollout_train_100000`; log `train_layout_eval_100000.log`.
Five random training zone groups, one random EP/task/group, selection seed20361118.
Predeclared IDs: slot15,25,0,103,20; stack197,262,212,191,188. No outcome selection.
Weights, processors,50chunk/10replan,3600steps/180s limit and full-success criteria
match the existing100k validation. Initial state and both images must exactly
match the selected raw demonstration. Production training continues separately.
`project/scripts/gpu/report_five_block_layout_comparison.py` builds comparison.json
and a20-video page at `train/layout_comparison_100000/index.html`, served locally
on8895. It labels partial results until both summary.json files exist.
Lift proxy = block center>=20mm above first trace state for>=10 consecutive20Hz
steps. This is NOT contact-confirmed grasp or per-attempt success. Compare first
red per episode; later unattempted blocks are not grasp failures. Goal geometry
must hold0.5s for diagnostic goal counts; official full-success criteria unchanged.
Read summary/comparison/provenance before reporting final results.
Completed all10 training layouts in28.65min, without pausing production training.
First-red lift proxy: train slot4/5,stack5/5; validation slot1/5,stack3/5.
All-color lift counts: train14/25(slot),11/25(stack); validation2/25,6/25.
These denominators include unattempted blocks, so do NOT call them grasp-attempt
success rates. Full5-block success remains0/5 for each task and each split.
Best simultaneous correct placement/contiguous stack held>=0.5s is4 blocks for
both training tasks,2 for both validation tasks. Training stackEP191 visibly and
geometrically reaches4-tier stack around105s, then collapses during blue placement.
Training stackEP197 places red but then moves out of camera workspace before
yellow approach; do not classify all remaining blocks as grasp misses.
Small random5/task diagnostic suggests a seen/unseen layout performance gap but
does not isolate its cause or establish multi-task gradient interference.

## Batch 32 transition scheduled (2026-11-18)

User approved microbatch32 after isolated timing tests:8x4=0.747s/update,
16x2=0.673s,32x1=0.625s;32x1 peak PyTorch allocation8.95GiB.
Effective batch remains32 (16/task), with unchanged data, optimizer and LR schedule.
Production was paused around2980 updates without a disk checkpoint. It is resumed
at8x4 until the first atomic optimizer checkpoint at10000; the detached supervisor
`project/scripts/gpu/switch_five_block_microbatch.py` validates that checkpoint,
terminates only the original process group, and launches `--resume --microbatch 32`.
Inspect run-directory `batch_switch_status.json` and `batch_switch.log` before
claiming that32x1 is active. `ACTIVE_BATCH32` requires a successful resumed update.
After switching, training output is in `train_batch32.log`; queue.pid is updated.
Do not kill the original before a verified checkpoint exists. A few updates after
the checkpoint may be replayed on restart. Microbatch grouping changes floating
point reduction/RNG consumption, so this is a documented continuation, not a
bitwise-identical trajectory. Original run.json is archived at resume.
An isolated8-step smoke checkpoint successfully resumed at step9 with microbatch32,
restored AdamW state, finite loss, correct frozen/trainable gradients, and changed
trainable weights. This disposable check did not modify the production model.

## Expert-only baseline queued (2026-11-18)

User authorized grouped train/validation separation and 150,000-step baseline.
Run directory: `var/custom_goal_pair/expert_baseline_150k_seed20261118/`.
Launcher: `project/scripts/gpu/train_five_block_expert_baseline.sh`.
Read queue_status.json, queue_failed.txt, train/status.json and train/complete.json
before claiming that training has started or finished. Queue PID is in queue.pid.
Full conversion audit is still in progress at queue launch: production requires
conversion_verification.json passed=true, all276 episodes, all numeric/video check.

Split is immutable in split.json, grouped by unordered occupied five-zone set
across both tasks, ignoring color assignment/yaw/micro offsets:46groups of6EP.
Five held-out groups => validation15/task, training123/task (246EP,530259frames).
Numeric normalization uses training frames only; original converted dataset is
unchanged. Reserved independent test layout seeds900001..900040 are not yet
generated/evaluated and are not validation data.

Public base revision d9f33c94a60fb382c90dea2164c96845bd955e28; freeze VLM,
directly train Action Expert, state/action/time projections. No LoRA, PCGrad,
augmentation, RWFM or auxiliary loss. Effective batch32=16/task; micro8x4
accumulation; FP32 master parameters and BF16 autocast. LR1e-4,3000warmup,
cosine150k to2.5e-6. AdamW(.9,.95),eps1e-8,wd1e-10,gradclip10.
512RGBx2,20Hz,state8,action7,native chunk50,replan10. No joint-angle mapping.
Save every10k plus25k evaluation milestones; offline validation every5k using
240fixed frames/task with fixed noise/time. Rollout every25k on5held-out EP/task,
180s cap, original physics,5s goal stability,2mm motion,10cm retreat, ordered first
goal arrivals. Goal geometry is scorer-only. Final test remains separate.

Smoke8steps passed: frozen VLM gradients absent, trainable expert and projections
nonzero, weights change, finite loss, peak allocation4.80GiB. Saved processors
roundtrip native OSC actions. Reloaded checkpoint and2-step simulator smoke passed;
reset state and both512RGB views exactly match held-out raw demonstration frame0.
Smoke is NOT a performance test and is NOT the production parent. Split/task balance
and resume batch determinism checked. source_snapshot/provenance.json capture code
and versions; no upload. Resume via launcher --resume uses latest_optimizer.pt.

## Current extension: five-block automatic collection (2026-11-17)

User explicitly requested the full task environment while retaining Panda;
SO-101 visual or motor calibration is not required for this research setup.
The previous one-block pilot below is historical and unchanged.

- Source: `simulation/five_block_goal_pair.py`; editable scene definition:
  `project/config/simulation/five_block_goal_pair.json`.
- Five movable red/yellow/wood/green/blue blocks, all 4 × 4 × 2 cm. No enlarged
  green support block. Stack order bottom to top is red/yellow/wood/green/blue.
- 80 × 80 cm table; white target interior 20 cm along y and 10 cm along x;
  2 cm black border drawn OUTSIDE the inner dimensions. The robot-side interior
  edge is 25 cm from the robot-side table edge. Target centre (-0.10, 0).
- Five provisional colour slots in a 3+2 layout, full containment with gaps.
  Slot markings and the central stack dot are hidden under both instructions;
  only the black outer rectangle is visible. No guiding walls/collisions.
- Deterministic separated random positions, yaw +/-15 degrees. Spawn region was
  reduced after one v1 position had 17.7 mm hover tracking error; v1 is archived.
- External and wrist cameras; overhead camera additionally available for
  inspection. Configured observations contain robot state and camera images,
  not object coordinates. `geometry()` is for evaluation/tooling only.
- Both goal predicates require the full five-block configuration, physical
  support and no finger contact. Slot containment implies disjoint placements.
  Stack checks the colour order, height, contact, flatness and centre alignment.
  These are instantaneous checks. The automatic collector below additionally
  checks handling order, five seconds of stability and gripper retreat.

Preview:

```bash
PYTHONPATH=src MUJOCO_GL=egl NUMBA_CACHE_DIR=/tmp/numba-libero UV_NO_CACHE=1 \
uv run --no-project --python "$HOME/miniconda3/envs/flowvla/bin/python" python \
  -m lerobot.grad_project.simulation.preview_five_block_scene
```

Output: `var/custom_goal_pair/five_block_scene_v4/`, browser:
`http://localhost:8891/custom_goal_pair/five_block_scene_v4/`.
Ten initial layouts and two **constructed goal illustrations**. The goal images
are explicitly not robot demonstrations or learned-policy results. The separate
collector below now produces physical action rollouts. No MimicGen augmentation
or learned-policy training has been performed. Initial paired tasks must have
identical images and physics.

### Automatic five-block collector

`simulation/collect_five_block_demos.py` uses an OSC pose controller and exact
simulator object coordinates to approach, grasp, lift, align, transport, release
and retreat for each colour. Object coordinates are expert-only; policy inputs
are external/wrist RGB and state8. No post-reset teleport, weld or attachment.

```bash
bash project/scripts/tools/collect_five_block_demos.sh \
  --seeds 0 1 2 --tasks slot stack \
  --output var/custom_goal_pair/my_new_five_block_collection
```

Output directory must be new. Default 256x256 RGB from agentview and
robot0_eye_in_hand, vertical flip only, 20 Hz; image size is configurable.
`--physics-only` runs controller/success checks without images and deliberately
leaves accepted.json empty. Do not use it as a vision-training dataset.

Each attempt has HDF5, JSON metadata and (when rendered) a two-camera MP4.
The HTML page includes all attempts, including failures; summary.json gives
their results and accepted.json lists successful rendered demonstrations.
protocol.json records source hashes, package versions and collection settings;
scene_config.json snapshots the scene. COMPLETE means all requested attempts
finished, not that all succeeded.

HDF5 is a custom audit schema, **not yet a LeRobot or MimicGen dataset**:

- `action`: [N,7], relative OSC pose6 plus gripper (+1 close / -1 open).
- `state`: [N,8], end-effector xyz, axis-angle and two finger joint positions.
- `obs/{camera}_image`: [N,H,W,3] uint8 RGB, aligned PRE-action with state.
- `physics`: PRE-action full simulator state, for replay only.
- `geometry_json`: POST-action diagnostic geometry; phase/color/events are
  expert annotations, not policy features.
- `train_end_exclusive`: ends after the fifth release/retreat/check. Final
  100 frames (5 seconds) are acceptance-only and must be excluded on export.

Acceptance requires successful ordered placements of all five blocks, final
predicate true on every frame of the last five seconds, <=2 mm displacement
over that hold, and >=10 cm final gripper distance from every block. Failed
attempts remain on disk but are excluded from accepted.json.

Verifier (same Python environment/PYTHONPATH as launcher):
`python -m lerobot.grad_project.simulation.verify_five_block_demos DIRECTORY`.
It checks observation/action lengths, goal checks, colour order, video lengths,
then replays every stored action from reset without forcing states. Paired
tasks must have identical initial images/physics and byte-identical observations,
states and actions through the first red grasp/lift. Later scenes naturally
diverge as the blocks are placed at different goals. `--skip-replay` only skips
the physical replay, and its report marks episodes as not replayed.

Before training, expand the initial-layout pool, split by layout seed (keeping
both tasks together), and export successful RGB/state/action/prompt episodes
to LeRobot. Pilot success is collector feasibility, not SmolVLA success.

User authorized moving from SO-101 visual calibration to a custom goal pair on
the robosuite physics backend used by MimicGen. The original SO-101 dataset is
not retargeted. Existing LIBERO datasets, weights, runtime, and evaluations stay
separate.

## Historical one-block pilot scope

- Current stage: one movable red block and one green support block; two tasks
  have exactly the same scene, with both targets visible.
- Red block: 4 × 4 × 2 cm. Green support: provisional 5 × 5 × 2 cm, deliberately
  a little wider for the first placement feasibility check.
- Target rectangle: 20 cm along world y, 10 cm along world x, centred at
  `(0.08, 0)` metres. Its outline and slot are visual-only sites, not walls.
- Slot centre `(0.08, -0.065)`; stack support centre `(0.08, 0)`.
- Seeded red starting positions: x in [-0.14, -0.05], y in [-0.10, 0.10].
  Block rotation is currently fixed, not randomized. Robot is Panda, not SO-101.
- Task prompts: `put the red block in the red outlined slot` and
  `stack the red block on the green block`.
- Cameras: native robosuite agentview and wrist; 256 × 256 RGB, vertical flip
  only. Do not copy LIBERO's 180-degree preprocessing blindly.
- State8: end-effector xyz, axis-angle, two gripper joint positions. Action7:
  normalized relative OSC pose (6) plus gripper (+1 close / -1 open), 20 Hz.

## Demonstrations and evaluation

`simulation/custom_goal_pair.py` defines physics and support/contact checks.
`simulation/collect_custom_goal_pair.py` drives the robot through OSC commands.
Only the demonstration generator uses object ground truth. No object teleport,
attachment, or forced post-reset state is used during recording. This is NOT a
SmolVLA policy result and NOT yet MimicGen trajectory augmentation.

420 control steps = 21 seconds per attempt. First 200 actions/states, including
approach, grasp, and lift, are asserted byte-equal within each task pair. Initial
camera and simulator-state hashes must also match.

Success requires the intended support contact, full oriented footprint within
the slot/support bounds (2 mm tolerance for the support footprint), flat block,
no gripper contact, the last 40 steps (2 seconds) continuously successful with
less than 2 mm block displacement, and final gripper retreat >10 cm. Both goal
predicates are logged. This is stricter than a one-frame centre-distance test.

HDF5 `attempts.hdf5` preserves all attempts, including failures. Only
`mask/success` lists candidate successful demonstrations. It is a project audit
schema, NOT a drop-in LeRobot or MimicGen dataset. `states` holds policy inputs;
`physics` holds simulator states. Observations and images are PRE-action;
geometry is POST-action. `final_physics` records the final state. Do not train
on geometry, scripted phase, simulator state, or target coordinates.

All initial layouts must be split by seed before augmentation; descendants of
one source demonstration/layout should stay in the same split. Ten pilot
layouts are implementation checks, not a training set or generalization claim.

## Run

Use the existing flowvla environment (robosuite 1.4.0). The launcher does not
install or upgrade packages. Outputs must be new directories.

```bash
bash project/scripts/tools/run_custom_goal_pair.sh \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --output var/custom_goal_pair/my_new_pilot
```

## Next gates

1. Review paired videos, physical success, observation/action alignment and
   exact action replay before admitting data to training.
2. Add source-demo conversion and task interface for pinned MimicGen generation;
   MimicGen is not installed in the current flowvla environment. Do not silently
   upgrade the existing LIBERO environment to install it.
3. Fix train/validation/test layout pools, add rotations and a larger sample,
   validate successful generated episodes and export to LeRobot.
4. Only then compare single-task and joint SmolVLA training, with source/base,
   normalization, exposure and evaluation protocol recorded.
5. Increase from the one-block branch to sequential multi-block tasks after
   the pilot demonstrates stable task-conditioned learned execution.

`pilot_v1` is an archived single-layout debug run with an off-centre support
at y=0.045. `pilot_v2` uses the central support and is the first intended pilot.


### 2026-11-17 Slot marker visibility

User requested removal of coloured slot markings. Added `show_slot_markers: false`
to the five-block config; coordinates and success criteria are unchanged. Black
outer border and central stack marker remain. Current preview is
`http://localhost:8891/custom_goal_pair/five_block_scene_v3/`. Earlier preview
directories are preserved.


### 2026-11-17 Hide stack centre marker

User requested centre dot removed as well. Added show_stack_marker=false; only outer target rectangle remains visible. Goal coordinates and predicates unchanged. Preview: http://localhost:8891/custom_goal_pair/five_block_scene_v4/. No five-block demonstrations or training started.


## 2026-11-17 Five-block automatic demonstration collector

Added collect_five_block_demos.py, verify_five_block_demos.py and
project/scripts/tools/collect_five_block_demos.sh. Same unmarked five-block
scene, Panda OSC controller, exact object coordinates used only by the expert.
Both tasks start from the same seeded layout and share the first grasp/lift;
then slot placements vs central five-high tower. No learned policy, MimicGen
augmentation, teleport/weld or changed block sizes/contact physics.

Validation completed:
- collector_physics_v1: seeds0..9, slot10/10 and stack10/10; ordered five-block
  placement plus5s stable, <=2mm displacement and >=10cm final retreat. Max
  final-hold displacement0.084841mm. Structural/order/pair-prefix audit passed;
  no replay or RGB in this physics-only set; accepted.json intentionally empty.
- collector_video_v1: seeds0..2, both tasks,6/6successful; two256x256RGB cameras,
 20Hz, full MP4 and pre-action state8/action7/physics/RGB in per-attempt HDF5.
  Exact action replay of all6 from reset passed with max physics/state/object
  errors0.0. Video frame counts and pair image/action/state prefix equality
  passed (prefix lengths255,242,246frames). First-grasp/first-placement/final
  frames visually inspected. These are6 episodes on3layouts, not6newlayouts
  beyond the10-layout physics set. No learned-policy success claim.

Collector retains failures and excludes them from accepted.json; final100-frame
stability hold excluded by train_end_exclusive. Custom raw HDF5 is not yet
LeRobot/MimicGen compatible. Larger seed pools, split by layout before any
augmentation/export, and LeRobot conversion remain before model training.

Browser http://localhost:8891/custom_goal_pair/collector_video_v1/ verified200.
Reports: var/custom_goal_pair/{collector_physics_v1,collector_video_v1}/verification.json.
3changed/newPythonASTs, sceneJSON and newlaunchershellsyntax passed. Existing
LIBERO/SO101 data and models unchanged; no training or upload. Shared active.env
absence remains a pre-existing unrelated project setup issue.

## Dynamic symmetric grid spawning (2026-11-17)

Current config selects `spawn_mode: grid`. Archived scene snapshots without this
key retain their continuous sampler. The old `spawn_bounds` only applies to
continuous mode. Grid mode does not specify a zone count.

Implementation: `simulation/grid_zones.py`, `grid_zone_overlay.py`, and
`preview_grid_zones.py`. Square side = max physical block x/y size multiplied
by `grid_zones.size_factor` (validated in [1.5,2.0]; current 4cm ×2 =8cm).
The regular lattice is anchored at the existing central destination. It keeps
the maximal valid symmetric subset of that lattice; it does not claim a global
continuous packing optimum. Grid X is world Y (left/right), grid Y is world X
(depth). The mirror line is world Y=target_center[1], currently0. Task goals and
slot/stack success predicates are unchanged.

Filters, in order:
1. Whole cells inside the tabletop margin, outside the destination rectangle
   plus its black border and clearance.
2. Full cell volume at block height projected through actual fixed camera
   extrinsics/fovy/aspect, with image-edge margin. Default camera is agentview;
   a robot-mounted camera cannot define a fixed spawn workspace and is rejected.
3. Private-MjData IK at a3×3 array of positions per cell, grasp/hover heights and
   three yaw values. Joint-limit margin, minimum scaled Jacobian singular value,
   and robot-table/self penetration checks are required. Live state is untouched.
4. An isolated real-controller pickup/lift/alignment/slot placement probe at
   each candidate centre for three yaw values, starting from central hover.
   Unrelated blocks are parked for this workspace calibration, not saved as demos.
5. Keep a cell only if its reflected partner passes too; axial cells may remain.

This is conservative sampled validation, not a guarantee for every continuous
trajectory, contact, held-object configuration or temporary camera occlusion.
Full task rollout failures remain logged by the collector. The controller probe
was added because IK-only admission included a near-base cell where grasping
turned the block on its side and alignment then failed. v1 debug output retains
that failure; it must not be reported as the final validated grid.

Result has stable row-major Zone IDs and a console/JSON report with total,
row/column/world coordinates, left/centre/right counts and rejected-cell reasons.
Process/disk caches are derived artifacts under var/custom_goal_pair/grid_cache;
scene/model/source hash and camera aspect changes invalidate the cache. First
construction is slower because it executes the controller probes.

Each task block occupies a distinct zone. `start_zone` optionally fixes one
specified `target_block` (default red); others are randomized in remaining zones.
Optional `distractor_count` adds grey nuisance blocks, not additional task goals.
Default count is0. Both tasks share the same layout seed. Yaw is sampled first;
rotated half-extents determine the permitted offset range, bounded by max_offset
and an edge padding. Minimum centre separation is enforced across ALL objects.
The destination and chosen source zone cannot receive another block.

`env.set_zone_overlay(True/False)` changes non-colliding floor lines/labels only.
The config switch is `show_zone_overlay`, default false. Labels Z01... and
Target Area render from the actual cameras; preview HTML also provides a toggle.
The collection CLI rejects an enabled overlay rather than recording debug marks
into training images. Generated label textures live under var, not source assets.

```bash
# Preview / 1000-layout geometric audit, including two extra distractors:
PYTHONPATH=src MUJOCO_GL=egl UV_NO_CACHE=1 \
uv run --no-project --python "$HOME/miniconda3/envs/flowvla/bin/python" python \
  -m lerobot.grad_project.simulation.preview_grid_zones \
  --distractors 2 --output var/custom_goal_pair/my_new_grid_preview

# Ordinary paired collection, or force red's source to a reported Zone ID:
bash project/scripts/tools/collect_five_block_demos.sh \
  --image-size 512 --seeds 0 1 2 --start-zone Z01 --target-block red \
  --output var/custom_goal_pair/my_new_grid_collection
```

The collection saves grid_report.json and per-episode spawn_layout/zone IDs.
To add nuisance objects for collection, use a separate scene config with
`distractor_count` set and pass --config; leave the training protocol's count
fixed across single/joint task comparisons. A debug preview is not a dataset.


## 2026-11-17 Dynamic grid zones / spawn system

User requested physically sized, FOV/reachability-limited symmetric zones,
explicit target source, nuisance blocks and a debug overlay. Current five-block
config now selects spawn_mode=grid; existing archived snapshots retain continuous
sampling. Block4cm -> zone8cm, no configured zone count. The central destination
is unchanged. Grid X=worldY; grid Y=worldX. Symmetry about worldY=0.

Candidate66 -> FOV reject38 -> IK/joint-limit reject13 -> actual controller
pickup/align/place probe reject1 -> unmatched mirror reject2 -> final12 zones.
Rows worldX=-.18,-.10,+.06,+.14m contain2,2,5,3zones (L/C/R=1/0/1,
1/0/1,2/1/2,1/1/1). Whole-cell3x3 IK probes at two heights and three yaws;
actual controller probes at each admitted candidate centre. Global continuous
packing optimum and universal collision/occlusion freedom are not claimed.

IK-only grid_collector_probe_v1 exposed near-base pickup tipping the block
90degrees and failing alignment; this motivated the automatic controller filter.
v1 is retained, v2 was interrupted while fixing redundant cache computation;
use v3 outputs. Physical/model/source fingerprints cache workspace calibration;
XML text is not used as a cache fingerprint because rendering/serialization can
change it. Current cache covers control helper and simulator dependency versions.

Validated grid_zones_v3:1000seeded layouts with5taskblocks+2grey distractors;
rotated footprint stays inside each cell, destination empty, minimum centre
spacing>=75mm, unique occupied zones, explicit source-zone placement,
repeatability and exact symmetry. Overlay toggle preserves full simulator state;
Task1/2 initial physics and spawn metadata identical. Camera previews512px,
Zone IDs and Target Area labels inspected; page HTTP200:
http://localhost:8891/custom_goal_pair/grid_zones_v3/

Full task smoke grid_collector_probe_v3:2layouts x2tasks,4/4success including
all5placements and final5s stability. This small check has0extra distractors;
the1000-layout distractor audit is geometric, not1000full-rollout success.
Collector now records spawn_layout and grid_report, accepts --start-zone and
--target-block, rejects debug overlays for training capture. No dataset expansion,
LeRobot export, training, dependency upgrade or changes to existing model weights.

8unit tests passed; compileall,31JSON and32shellsyntax checks passed. Shared
check_antigravity_setup still fails only at pre-existing missing active.env.
No physical hardware/network motor regression is applicable to this simulator.
See custom-goal-pair.md for APIs and commands.

Final v3 replay audit: all4 saved action sequences reproduced physics/state/object trajectories exactly (maximum differences0.0); task-pair common prefixes matched. verification.json status=passed. Physics-only probes are not RGB training episodes.


## 2026-11-17 User correction: contiguous target-border grid (CURRENT)

Supersedes the sparse12-zone layout. User wants a gap-free connected surround
only5-10mm outside the target's BLACK OUTER BORDER, within camera view and arm
reach, without conservative collector-specific exclusions making large holes.

Added layout=target_border. Algorithm searches clearance5-10mm and integer hole
subdivisions such that each rectangular cell dimension is1.5-2.0times block
width. Current result: gap5mm, worldX size75mm/worldY size62.5mm, target hole2x4
cells. Doubled lattice indices preserve exact left/right symmetry for even hole
counts. Whole-cell camera-frustum checks use agentview only with2% edge margin
(user clarification: top camera means external agentview, NOT auxiliary topview). IK checks the actual bounded spawn-centre envelope (9points,
2heights,3yaw values), not unreachable empty corners where centres cannot spawn.
controller_validation=false for current layout: collector-specific probe failures
do not delete otherwise reachable cells; failed data collection remains excluded
from accepted.json. This does NOT assert every cell/yaw succeeds at grasping.

Final46zones (23left/23right), contiguous and fully covering all4sides of the
reserved target rectangle. Row worldX=-.2875,-.2125,-.1375,-.0625,+.0125,+.0875,
+.1625m counts4,10,6,4,8,8,6. Candidate100:48FOV rejects,6IK/joint rejects.
No isolated islands or interior gaps along the target perimeter in the final
filtered grid. Existing camera poses, target geometry and block sizes unchanged.

Grid_size is now rectangular: Zone.dimensions and optional size_y; old scalar
Zone.size and archived centered configs remain supported. Spawn extents and
floor outlines use both dimensions. Offsets remain bounded by rotated footprint,
edge padding and max6mm; the narrower side can allow less offset. Occupied zones
still enforce75mm centre spacing, so touching zones need not all be occupied.

Validation:9unit tests; compileall and projectJSON pass. grid_dense_v2 checks
1000ordinary5-block layouts plus1000layouts with2extra distractors. Final-grid
connectivity/full-perimeter coverage, exact mirrors, containment, spacing and
initial Task1/2 physics equality passed; overlay preserves physics. Actual512px
camera frames and unobstructed plan.png visually reviewed. HTTP200:
http://localhost:8891/custom_goal_pair/grid_dense_v2/

Full-task smoke grid_dense_collector_v1: seed0 slot+stack both successful,
5blocks and5s stability (2281/2168frames); structural/common-prefix verification
passed with --skip-replay. This turn did not run exact replay or validate every
zone's physical grasp. No large dataset collection or training started.

Camera terminology clarification (2026-11-17): user calls the external agentview
“top camera”. grid_zones.camera_names now ["agentview"]; topview is only an
auxiliary inspection view. Rebuilt grid keeps all46 zone records identical
(JSON-normalized comparison) to grid_dense_v2. 1000 spawn layouts passed
geometry/connectivity checks; evidence: var/custom_goal_pair/grid_agentview_check.json.
No camera pose or robot geometry changed.

### 2026-11-17 Balanced 138-episode shooting scenarios

User requested scenario CSVs for the current46 external-agentview zones. Generated
`var/custom_goal_pair/scenarios_138ep/Task1_138ep_Scenario.csv`,
`Task2_138ep_Scenario.csv`, and `Task1_Task2_138ep_Scenarios.xlsx` (two sheets).
Generator: `src/lerobot/grad_project/simulation/generate_grid_scenarios.py`.
Seed20261117. Input frozen in grid_snapshot.json; input/source/output hashes and
all contingency counts in validation_report.json. UTF-8 BOM CSVs; EP/order sorted.

Algorithm: randomized cyclic exact zone/order coverage; binary MILP feasibility
for color and micro labels; bipartite AllDifferent matching for a global Task2
zone permutation. Per task138EP/690rows; each EP5colors/5orders/5distinct zones;
each zone/color, zone/order, zone/micro exactly3. Between-task same-EP zone SET
intersection0 for all138EP (not merely different zone for the same color).
Global color/order/micro pairs each27or28; triples each5or6. Within-zone pair
counts at most1. Exact statistical independence is arithmetically impossible:
138/5 and690/125 are nonintegers. Do not describe the sampling as exact statistical
independence or a uniform draw from all feasible schedules.

Validation:4unit tests; exported CSV round-trip checked; all1380XLSX data rows
match CSVs. Six corruptions (row loss/color duplicate/zone duplicate/invalid micro/
Task overlap/order sorting) rejected by validator. This is a shooting script,
NOT collected demonstrations or a successful physical rollout. No training/run.

IMPORTANT: User now requests variable color/pick-order combinations. Existing
collector/env/prompts have fixed red-yellow-wood-green-blue order. To execute this
scenario later, adapt per-EP order, prompt, color-slot mapping and stack goal
semantics together. CSV micro labels have no numeric offsets/yaw assigned yet;
use external agentview for eventual direction convention and retain footprint/
spacing checks. Distinct zones alone do not guarantee gripper clearance.

### 2026-11-17 CSV scenario collector integration (CURRENT)

New runner: src/lerobot/grad_project/simulation/collect_grid_scenarios.py
Launcher: project/scripts/tools/collect_grid_scenarios.sh
Layout resolver: src/lerobot/grad_project/simulation/scenario_layout.py

Consumes both validated138EP CSVs and grid_snapshot.json; compares live grid
IDs/coordinates/sizes exactly. Never reassigns a CSV zone or skips an EP while
claiming coverage complete. Default directional micro offset2mm, center0mm;
left/right/up/down are external agentview screen directions via inverse local
projection Jacobian onto table XY. Random yaw within existing +/-15deg, seeded
per task/EP/attempt; retries preserve CSV zone/order/micro categories.

Env separates fixed color-to-slot mapping from per-EP manipulation order. Task1
slots stay color-specific even as CSV order varies. Task2 stack order and success
predicate follow CSV order bottom-to-top. Per-episode language prompt follows the
same order. Scene cfg/order remains canonical for model construction and slots;
set_episode_plan stages layout for RESET ONLY. No post-reset teleport/weld.

Collector saves named task_epNNNN_attemptNN.hdf5/mp4/json, order/prompt/plan,
pre-action RGB/state/action and physics diagnostics. Final5s stability excluded
from training portion. Accepted only after all5 placements and drift<=2mm and
final end-effector retreat>=10cm. Physics-only never creates accepted image demos.
Existing original collection CLI retained. Verifier reads per-EP order and plan;
scenario mode does NOT require Task1/Task2 equal initial states/common prefix,
because the CSV explicitly requires disjoint source zones. Verifies copied CSV,
HDF5 record, language, layout, frame dimensions and exact physical action replay.

Resume: file lock, immutable protocol/source/config/CSV/grid checksums, per-attempt
names including incomplete artifact reservations, individual JSON recovery,
successful EP skip, bounded max-attempts (default3,total including previous
attempts). progress.json lists ALL uncollected EPs, plus selected subset status.
COMPLETE written ONLY when all276 image episodes succeed. Incomplete requested
collection exits2; plan-only reports invalid plans without stepping the expert.

IMPORTANT preflight: original balanced CSV did not enforce physical center
spacing. Current75mm minimum blocks46 Task1 and42 Task2 plans =88/276. Grid cells
can be62.5mm apart. Do not silently reduce clearance or change original CSVs.
All frozen plans and rejection reasons saved in preflight.json.188 plans pass
spawn geometry; this does NOT imply188 successful full demonstrations. Full276
collection remains pending a geometry-aware scenario revision or explicit change
to the spacing criterion. Adjacent unique zones alone do not prove clearance.

Validation:17unit tests (micro screen direction, fixed color slots, footprint/
spacing rejection, CSP/CSV/XLSX and existing grid tests). Shell syntax/compile pass.
Physics smoke_v2: Task1EP1 succeeds2305frames; Task2EP2 succeeds2254frames;
Task2EP1 fails align after first lift on attempts1/2 (404/407frames). Task1EP2
blocked before stepping. verify_five_block_demos replayed all4 attempts with
max physics/state/object error0. Earlier reused-env v1 had tiny replay drift;
fresh environment per attempt removes observed drift without relaxing tolerances.

RGB smoke in var/custom_goal_pair/scenario_smoke_rgb_v2 uses512px,20Hz, external
agentview + wrist camera. Video page:
http://localhost:8891/custom_goal_pair/scenario_smoke_rgb_v2/
Raw HDF5 ONLY; no new LeRobot exporter, no Hub upload, no training or bulk276run.

Commands (project root):
# New isolated test; output must not exist.
bash project/scripts/tools/collect_grid_scenarios.sh --output var/custom_goal_pair/my_scenario_test --tasks slot --episodes 1 --max-attempts 1
# Resume/add EPs with identical config/seed/image settings.
bash project/scripts/tools/collect_grid_scenarios.sh --output var/custom_goal_pair/my_scenario_test --tasks stack --episodes 2 --max-attempts 1 --resume
# Inspect all276 plans without collecting; original CSV has88 rejections.
bash project/scripts/tools/collect_grid_scenarios.sh --output var/custom_goal_pair/my_scenario_plan --plan-only
# Omit --episodes/--tasks for full list, AFTER resolving the reported geometry blockers.

Final RGB verification (2026-11-17): scenario_smoke_rgb_v2 has2accepted image EPs:
slot EP1 2305frames (BLUE,YELLOW,RED,WOOD,GREEN), stack EP2 2254frames
(GREEN,YELLOW,BLUE,WOOD,RED).512x512x2cameras@20Hz. Both action-replayed with
physics/state/object error0, full video frame counts/CSV-plan consistency passed.
Resume added slot to existing stack output; second resume of completed stack EP2
created no extra attempts (still exactly2HDF5s). COMPLETE absent because274EPs
remain. Local HTML/video page returned HTTP200. Full coverage not collected;
88original CSV plans remain blocked by unchanged75mm spacing.

### 2026-11-17 User correction: FIXED color order and rotated Task1 slots (CURRENT)

User supersedes variable pick order: always red -> yellow -> wood -> green -> blue
for BOTH tasks and ALL episodes. Canonical scene adds scenario_order_mode=fixed;
env and resolver reject a variable-order plan in this scene. Archived configs
without this setting still support their historic replay semantics.

Canonical Task1 slot_offsets are now:
red[+.025,+.070], yellow[+.025,0], wood[+.025,-.070],
green[-.025,+.040], blue[-.025,-.040], relative to target[-.1,0].
The old red slot projected to external agentview upper-left. To satisfy the
user's explicit destination (robot-facing upper-left / external image lower-right),
both offsets were negated (180deg around target centre, not a single-axis reflection).
Robot faces world+X, so red now has+X/+Y relative to target (forward/left).
External screen layout is blue/green in upper row, wood/yellow/red in lower row.
Projected red pixel(621.74,474.88) at1024px is right/down of target centre;
actual rendered preview visually checked. Board/cameras/source-zone geometry unchanged.
New reachability/grid build remains the identical46zone IDs and coordinates.

New CSV/XLSX directory: var/custom_goal_pair/scenarios_fixed_order_138ep/
Both tasks remain138EP/690rows. Converted original CSV by replacing ONLY each
row's color with the fixed order color; EP/order/zone/micro rows unchanged.
Old scenarios_138ep retained as historical variable-order schedule, not current.
Generator --from-scenarios provides audited conversion; default output/order mode
now fixed. Collector DEFAULT_OUTPUT automatically selects new directory and fixed
validator rejects old variable-order CSV. Per-zone color/order/micro each3 and
same-EP task-zone intersection0 maintained. Color and order are intentionally
coupled; old independent color/order and125triple balance claims NO LONGER APPLY.
Micro/color and micro/order pair counts remain27/28; repeated zone/color visits
use three different micro labels. All1380rows re-read and checked against originals.

Current preview: http://localhost:8891/custom_goal_pair/fixed_order_slots_preview/
This is a STATIC goal arrangement, not a rollout success video. Diagnostic site
group0 hidden for preview only; target outline retained. positions.json contains
world/pixel coordinates; canonical scene config snapshotted beside preview.

18unit tests passed. New fixed_order_slots_physics_v1: Task1EP1 successful5-slot
placement, Task2EP2 successful5-stack, both events red/yellow/wood/green/blue;
Task2EP1 still fails align after first lift. No bulk collection/training/upload.
Spacing preflight remains88rejections (Task1 46,Task2 42) because source placements
were preserved. Previous variable-order RGB smoke videos are historical and
must not be mixed into a new fixed-order/rotated-slot dataset.

Fixed-order/rotated-slot follow-up: all3saved physics attempts replayed exactly (physics/state/object errors0), including slotEP1success2307frames, stackEP2success2254frames and stackEP1failure404frames. Static preview hides non-target diagnostic sites only; canonical camera/render settings unchanged.

### Current fixed-order conversion pilot (2026-11-17)

User authorized bypassing the 75 mm center-distance heuristic for a few episodes.
`var/custom_goal_pair/conversion_smoke_config.json` is an isolated copy with both
center-distance settings zero. Canonical scene config is unchanged. Boundary,
target exclusion and rotated-footprint collision checks remain enforced;
`scenario_layout.py` now has an independent separating-axis overlap check.
All 276 planned layouts pass preflight under this pilot configuration.

New RGB collection: `var/custom_goal_pair/conversion_smoke_raw/` (512x512,20Hz).
Task1 EP1 and EP2 succeeded (2207/2159 training frames). Task2 EP2 succeeded
(2154 frames); EP1 failed align on both attempts (~288 mm tracking error).
Failures are retained, not accepted. All five attempts replay exactly, including
physics/state/object positions (maximum difference0); see verification.json.
The successful episodes use the latest red/yellow/wood/green/blue order and
rotated Task1 slots. No historical variable-order episodes were reused.

Converter: `simulation/convert_five_block_to_lerobot.py`.
Verifier: `simulation/verify_five_block_conversion.py`.
Output: `var/custom_goal_pair/conversion_smoke_lerobot/`, LeRobot v3.0,
3 episodes/6520 frames. It trims ONLY each final100-frame stability-check suffix;
all placement and retreat commands remain. camera1=agentview, camera2=wrist;
state8=eef xyz/axisangle/two gripper joints; action7=relative normalized OSC pose6
and gripper(+1close). This is Panda OSC data, not SO101 joint targets.
HDF5 already contains upright RGB: no additional flip/rotation/resizing.
Video uses H264 CRF0 YUV444; RGB conversion rounding is measured, not called
pixel-lossless. Original HDF5 remains available. Chunk-aligned HDF5 reads avoid
repeated decompression of145-frame image chunks.

Verification compares every action/state and every encoded video frame, checks
20Hz timestamps, source hashes, task labels, episode boundaries and50-action
padding through LeRobotDataset. Official per-episode float32 stats are recomputed
and matched; independent float64 mean/std differences are reported separately.
SmolVLA's actual cached-tokenizer/preprocessor and action-normalization roundtrip
are tested on a two-episode batch. No model forward/backward training or Hub upload.
Final results: conversion_verification.json inside the converted dataset.
Seven focused unit tests pass. This is a conversion pilot, not a training corpus
or a claim that all138 scenarios can be collected successfully.

```bash
PYTHONPATH=src UV_NO_CACHE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  HF_DATASETS_CACHE=/tmp/five-block-hf-cache OMP_NUM_THREADS=2 \
  uv run --no-project --python /home/eslab/miniconda3/envs/flowvla/bin/python python \
  -m lerobot.grad_project.simulation.convert_five_block_to_lerobot \
  --source var/custom_goal_pair/conversion_smoke_raw --output <NEW_LOCAL_DIRECTORY>
# Audit after conversion; same env variables/interpreter:
# python -m lerobot.grad_project.simulation.verify_five_block_conversion <NEW_LOCAL_DIRECTORY>
```

Final pilot verification PASSED: all6520 state/action vectors exactly equal raw
(maxdifference0); both cameras all13040 images checked, maximum RGB channel error
2/255 and mean0.343–0.367/255. Fifteen loader samples cover starts/midpoints/ends,
50-action padding, prompt alignment. Official stats recomputation matches;
SmolVLA preprocessor and normalization roundtrip pass. Raw1.7GiB, converted945MiB.

### Initial full collection with75mm minimum (2026-11-17; finished incomplete)

User now requires >=75mm block-center spacing for the full276 episodes.
Canonical five_block_goal_pair.json retains75mm. The earlier waiver pilot is
historical and is NOT reused in this run. A new spacing-aware CSP schedule:
`var/custom_goal_pair/scenarios_fixed_order_75mm_138ep/`.
All138EP/task retain fixed red/yellow/wood/green/blue order, exact3visits per
zone/color/order/micro, and zero same-EP source-zone overlap between tasks.
Min-conflicts search finds a circular46-zone ordering whose every5-zone window
is separated; three cyclic rounds preserve exact coverage. A23-place cycle
shift maps Task2 zones bijectively. Micro labels use the existing MILP.
Worst-case pair distance after independent2mm offsets is >=93.628mm (>75mm).
Both output-level spacing audit and actual simulator resolve_plan preflight
pass all276 episodes, zero blocked. No zones were removed or target slots moved.

Launcher: project/scripts/tools/collect_five_block_75mm_full.sh.
Started detached PID362949; inspect PID/status/log rather than assuming alive.
Log/status/PID: var/custom_goal_pair/collection_75mm_276.{log,status,pid}.
Raw output: var/custom_goal_pair/collection_75mm_276/.
Planned converted output: var/custom_goal_pair/lerobot_75mm_276/.
Starts EP1/2 for both tasks, then resumes all138/task under the same protocol.
Each scenario gets up to3seeded yaw attempts; failures remain missing, never
relabelled as success or replaced by duplicate easier episodes.
The physics gate runs each attempt without RGB first. Failures save physics/
metadata only; success is re-executed fresh with512x512 two-camera RGB20Hz.
Rendered action/state/physics must match the gate byte-for-byte before acceptance.
Checks20GiB free before each attempt. No parallel collectors or model training.
If all276 succeed, raw integrity validation, local LeRobot conversion and full
conversion verification run automatically; otherwise status becomes INCOMPLETE
and conversion is not promoted. No upload. Full source/CSV/config hashes fixed
in protocol; do not edit active collector sources in place during this run.
Initial Task1EP1 failed alignment on3attempts; Task1EP2 passed the physics gate
and entered RGB recording. Thus full276 coverage is NOT yet assured.
14focused tests pass (spacing cycle/zero overlap, gate rejection and exact-match
checks, scenario geometry). This is an active long-running collection, not complete.

### Missing-episode recovery (2026-11-18)

The above PID362949 finished:221 accepted RGB episodes (slot113/stack108),
55missing (slot25/stack30),390attempts,5.74hours. It did NOT convert or upload.
Parent raw directory is preserved unchanged.
All53 last-attempt alignment failures involve Z01/Z02: blocks tip~90degrees
during grasp descent, before the alignment phase. Source images/physics show
this is not merely a yaw-label ambiguity. Grasp approach yaw -90degrees in
these two zones passed six previously failing full-five-block physics probes.
Two other failures are tower collapse at last-blue placement (stack102/137).
Release clearance3mm/6mm did not fix them; production retains1mm.
Stack102 also succeeded with unchanged approach on retry6; more retries now allowed.

Recovery launcher:project/scripts/tools/collect_five_block_75mm_supplement.sh.
Active detached PID516617; initial shell-background launch516253 did not persist.
Inspect status rather than assuming alive.
Log/status/PID:var/custom_goal_pair/collection_75mm_supplement.{log,status,pid}.
Raw supplement:var/custom_goal_pair/collection_75mm_supplement/.
Only parent-missing55scenarios; same CSV/scene/spacing/micro/cameras/20Hz512RGB.
Z01/Z02 approach -90deg for53alignment failures. Separate last-blue grasp -90deg
in Z09/Z10 for stackEP102/137 passed BOTH physics probes atattempt1;
these2RGB episodes go to collection_75mm_stack_supplement/ sequentially after53.
Up to8yaw-seeded attempts/EP. Physics gate + exact RGB
rerun remains required. No success criterion, block size, friction or target changed.
New per-record collector_settings and source_snapshot retain expert provenance.
All55must succeed before hardlink merge of3sources into collection_75mm_276_completed/,
raw verification, local lerobot_75mm_276 conversion and full conversion audit.
An incomplete run stops without promoting a partial276dataset. No training/upload.
Merge rejects duplicate/missing scenarios; hardlinks avoid copying original100GB.
Conversion manifest preserves per-episode collector settings and all source protocols.
Conversion verifier now retains only first/last sampled RGB tensors rather than
5samples/EP, while still checking every requested sample and every video frame.
19focused tests passed. Production recovery is in progress, NOT complete.

### Last10 episode recovery (2026-11-18 afternoon)

Previous recovery PID516617 finished45successes (slot17/stack28); stopped on8slot
failures before its stack2stage. Original221 +45 =266. This was not complete.
User requested additional collection. Separately collected stackEP102/137 with
Z09/Z10 grasp -90deg; BOTH accepted RGB with exact physics-gate match in
collection_75mm_stack_supplement/. Unique total now268 (slot130/stack138).

Slot failures36/43/44/67/81/91/108/130: placed yellow pushes red, or placed wood
pushes yellow, during RELEASE (about5mm). Saved physics replay forEP43attempt8
confirms contact red_g0 <-> gripper0_finger2_collision. Prior grasp -90deg leaves
finger opening direction facing the neighbouring slot. New optional
--slot-placement-yaw-degrees90 physically rotates the held square block in air
in Z01/Z02 before transport; preserves4x4cm footprint and vertical direction.
No teleport/weld, goal relaxation, spawn/slot movement, camera or physics change.
Default0 preserves other collectors. Per-record and protocol record this option.
20focused tests passed, including quarter-turn footprint preservation and
unchanged stack/nonselected-zone placement. Initial2failed-slot physics probes
now pass (36/43); all8probe output:slot_placement_quarterturn_probe/.

Production final8 launcher:project/scripts/tools/complete_five_block_75mm_collection.sh.
Log/status/PID:var/custom_goal_pair/collection_75mm_final.{log,status,pid}.
Raw last8:collection_75mm_slot_final/; sameCSV,75mm,512RGBx2,20Hz, max8attempts.
When all8accepted, merges4sources (221+45+2+8) with hardlinks into
collection_75mm_276_completed/, validates raw, converts to lerobot_75mm_276/,
then full conversion audit. No training or upload. Check live status before
claiming276success or conversion completion. Source snapshots preserve eachrun.

All8 quarter-turn physics probes passed atattempt1. Same-initial-physics paired
comparison against previous attempt1: neighbour movement~5.0-5.7mm before versus
<0.005mm after (rounded0.00mm); evidence slot_neighbour_release_diagnosis.json.
This is scripted collector geometry improvement, NOT learned policy improvement.
Final8 RGB job detached PID548252; monitor collection_75mm_final.status/log.

### Full276 raw collection COMPLETE (2026-11-18 13:11 KST)

Last8slot RGB all passed atattempt1 with exact physics-gate equality; stack2
also passed atattempt1. Four sources221+45+2+8 hardlinked into
var/custom_goal_pair/collection_75mm_276_completed/ (276accepted,138/task).
Failures excluded; originals unchanged. Raw full collection is complete.
coverage_verification.json passes: unique276, fixed red/yellow/wood/green/blue,
every color-zone3visits/task, every zone-micro3visits/task, sameEP Task1/2zones
disjoint, all5spawn zonesdistinct, minimumactualcenter distance94.145mm>=75mm.
All276HDF5/videos exist. Status at13:11=VERIFYING_RAW; detached PID548252
continues raw file/video integrity then local LeRobot conversion and full conversion
audit. Conversion is NOT yet complete; inspect status/verification outputs.
Page (existing server8891):/custom_goal_pair/collection_75mm_276_completed/.
