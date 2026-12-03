# Panda 46-zone motion pilot (2026-11-19)

User chose to return from the isolated SO-101 pilot to the existing Panda
five-block environment. SO-101 grid expansion is paused. No existing datasets,
training jobs, scene dimensions, physics parameters or legacy collectors changed.

## Current Task2: fixed central hover (2026-11-19)

User requested Task2-only correction after real-motion comparison. All colours
now target the SAME world-space block centre at target XY and table+0.15m.
This is a simulation design height, not the measured real SO-101 hover height
or an identical joint configuration. Grasp-offset compensation still changes
the tool target slightly to level the held block. Release XY stays at the target
centre; release Z follows the measured support block height. Task1 unchanged.

Config: stack_hover_block_center_height_m=0.15 in discrete-yaw config.
Logs include target/actual hover and release positions for each colour.
Three mixed-angle layouts plus four forced-angle cases pass7/7 full Task2
episodes (35placements and5s final stability). Task1 seed0 action/state/physics/
phase/color are bitwise identical to the prior version. This does not certify
all46zones. Artifacts: smooth_fixed_stack_hover_v1, smooth_fixed_stack_hover_angle*,
smooth_fixed_stack_hover_task1_check. Review: smooth_fixed_stack_hover_review.
250+250collection remains deferred; do not restart it without user instruction.

## Current default: approach, then align to one of four block angles

Latest user request supersedes fixed orientation at grasp. The pilot now defaults
to `--orientation-mode adaptive` and the separate
`project/config/simulation/five_block_goal_pair_discrete_yaw.json` config.
Spawn yaw is sampled from exactly0/20/45/75degrees. It is reproducible by seed,
not quota-balanced; existing recorded datasets have not been changed.

Approach uses the settled observe orientation. At table+100mm, rotate for0.8s
to the nearest square-equivalent face, then descend and close.75degrees uses
approximately-15degrees of relative rotation. Placement chooses the square-
equivalent level block pose with the gripper nearest observe, avoiding90degree
jumps at45degree ties. Smooth transport, partial release, vertical retreat and
return to observe remain in place. Object poses are read by the scripted expert,
never teleported after reset. This is not a learned-policy improvement result.

`panda_46_zones.json` freezes the approved46zone IDs and geometry. Current FOV
and scene dimensions are checked. Re-running the old conservative IK checker
with the new angles yielded34cells, so that renumbered trial was not adopted.
Historical reachability is not certification of every new angle/motion pair;
`new_motion_reachability_verified=False` is explicit in the grid report.

45degree blocks occupy56.57mm in the62.5mm cell direction. Only the new config
changes cell-boundary padding from4mm to0.9mm so the existing2mm micro-offsets
fit. Rotated corners remain inside cells; minimum centre spacing stays75mm.
Random45degree lateral offsets are limited to~2.066mm by the footprint check.

Final physics tests (all full five-block episodes and5s stability):
- `smooth_angles_46_mixed_v2`: seeds0/1/2, both tasks,6/6success,13unique zones.
- `smooth_angles_46_force{0,20,45,75}`: seed0both tasks per angle,8/8success.
- Maximum final5s block displacement across these runs:0.068mm.
- Logged preclose contact0/70approaches; Task1 non-target contacts0/7episodes.
  Task2 block-block supporting contacts are expected for stacking.
- `scenarios_four_angles_preflight`:276/276CSV layouts valid, no collection.
-20tests pass in test_block_angles/test_grid_zones/test_scenario_layout.

Review: `http://127.0.0.1:8897/smooth_angles_review/`.
Videos are in `smooth_angles_46_video`. Review includes angle-annotated preview
CSVs (attempt1 angles; retries may resample); original six-column CSVs unchanged.
Earlier mixed_v1/automatic34zone runs are retained as development evidence and
are excluded from these totals. The production HDF5 collector still uses the
legacy motion; enable RGB retention and wire SmoothCollector explicitly before
bulk collection. This change validates the motion pilot, not a new dataset.

## Previous default: hold the initial gripper orientation (2026-11-19)

User requested no wrist turning during picking or placing. The new pilot now
defaults to `--orientation-mode home` (class default also `home`). It preserves
the complete settled observe rotation, including its approximately7.3degree
pitch, throughout approach, grasp, transit, release and return. This is a fixed
world-frame gripper orientation, not fixed wrist joint coordinates. The Panda
joints still move to maintain that orientation. Use `--orientation-mode block`
to reproduce the earlier block-aligned rotating motion described below.

Simply fixing orientation with the old full-open release (`smooth_fixed_home_v1`)
made Task1 fail3/3: releasing yellow pushed the already placed red. Task2 passed3/3.
The adopted correction opens only enough to release, lifts80mm vertically, then
opens fully during return. Panda sign-action increments are used normally:
open until its normalized finger target reaches0.2 (~24mm per finger), zero
action to hold through release/retreat. No actuator/gripper/object state is forced.

`smooth_fixed_home_v2`: same seeds0/1/2, both tasks,6/6 full episodes succeed
under unchanged geometric and5s stability criteria. Task1 non-target contact
logs are empty for all3episodes. `smooth_fixed_home_edges`: Z01/Z04/Z41/Z46,
red-only placement and return, both tasks,8/8 success. These do not establish
coverage of all46zones. Metrics are saved beside both sets of results.

`smooth_fixed_home_video` records the fixed-orientation seed0 full episodes;
`smooth_fixed_home_review` is the new comparison page on localhost8897.
The earlier `smooth_review` page remains a historical rotating-motion result.
Existing production data collection has not been switched to the pilot.

Final fixed-home videos: Task1 2173frames, Task2 2189frames,1024x512 at20fps.
Both action/state/physics/phase/color traces exactly match their physics-only
runs. All six old/new comparisons have identical initial physics/layouts.
Maximum measured gripper-orientation deviation from observe is1.755deg; maximum
descent block tilt0.897deg. All final5s tails pass, maximum block movement0.066mm.
Preclose contact0/38 sampled approaches; Task1 non-target contacts0/3episodes.
Review URL: `http://127.0.0.1:8897/smooth_fixed_home_review/` (HTTP200 checked).

## Implementation

`src/lerobot/grad_project/simulation/panda_smooth_pose_flow.py` subclasses the
existing scripted collector. It runs ordinary OSC actions and contact physics;
object transforms are never assigned after reset. It is not a learned policy.

- Open-gripper approach, smooth descent, closure, then 15mm initial lift.
- Quintic time interpolation, in-hand rotation-aware block offset and Slerp.
- Task1 parabolic transport with block-centre peak60mm above table, finishing
  at35mm above the destination before the final vertical placement segment.
- Task2 direct transition to destination+55mm hover, level held block, then
  vertical descent. Hover increases with stack height, up to145mm nominal.
- Fixed red/yellow/wood/green/blue order. Return to the settled reset EEF pose
  after every placement. Close gripper at home after the fifth block.
- Original strict slot/stack geometry checks and5s stability <=2mm.
- Pilot stores MP4, JSON, NPZ action/state/physics traces; deliberately clears
  RGB buffers, so it is **not yet a replacement LeRobot dataset collector**.
  Do not wire it into production HDF5 collection without retaining RGB buffers.

Run through `bash project/scripts/tools/run_panda_smooth_pose_flow.sh
--output var/custom_goal_pair/<new-directory> --seeds 0 1 2 --physics-only`.
Omit `--physics-only` and use `--image-size 512` to save two512px camera views.

## Results and limits

- `smooth_pilot_v1`: Task1 seed0 failed at green; the very low approach pushed
  existing placements. Task2 passed. Retained as an auditable failed attempt.
- `smooth_contact_probe`: same failure, gripper-only contact log did not account
  for block-block collision. The subsequent audit includes both contact kinds.
- `smooth_legacy_control`: original collector, same seed0 Task1, passed.
- `smooth_pilot_v2`: seeds0/1/2, both tasks, all6 full five-block episodes pass.
  Original slots, target, randomizer and46zone definitions unchanged exactly
  against `scenarios_fixed_order_75mm_138ep/grid_snapshot.json`.
- `smooth_edge_probe_v2`: red only from Z01/Z04/Z41/Z46, both tasks,8/8 pass.
  This does not validate all five blocks at those layouts.
- Full episodes cover11 distinct source zones; edge probes add4. This is not
  an exhaustive46-zone new-motion success-rate evaluation.
- Preclose block contact:0/38 approaches at logged20Hz instants, not an audit
  of every physics substep. No claim of continuous collision-free clearance.
- Task1 actual peak block-centre height58.6–59.0mm. Task2 descent block tilt
  <=0.555deg; descent XY extent up to4.56mm despite nominal vertical targets
  (controller/grasp tracking). Do not call actual descent mathematically exact.
- All final5s tails stable, max movement0.081mm, final gripper/block distance
  >=122.7mm (audited independently from recorded state against the old100mm rule).
- Some short Task1 blue/wood contact remains at placement; seed2 also has a
  brief green/red contact. Final slot geometry passes, but inspect before bulk
  collection. Task2 support contact between stacked blocks is expected and
  appears in the same diagnostic contact list.

Artifacts live under `var/custom_goal_pair/`. `smooth_pilot_v2/metrics.json`
contains detailed values. `smooth_video_v2` contains seed0 full videos and
source snapshot. Browser review page: `http://127.0.0.1:8897/smooth_review/`.
Local HTTP root is `var/custom_goal_pair`, bound only to127.0.0.1.

Both seed0 videos were checked against the physics-only runs: action, state,
full physics state, phase and color arrays match exactly. Files contain2266
and2256frames respectively,1024x512 at20fps. Final images were inspected.
After filming, the independently checked>=100mm final-retreat predicate was
also added to `run()` for future attempts; this changes acceptance diagnostics
only, not motion. The filmed source remains available as `smooth_video_v2/source.py`.

Four-angle videos completed: both succeed; action/state/physics/phase/color exactly
match the final physics-only runs. Frame counts and FPS are in
`smooth_angles_review/video_verification.json`.

## Collection paused for real-motion comparison (2026-11-19)

User authorized250successful episodes per task with automatic retries, then
explicitly deferred collection to compare with original real demonstrations.
No250EP schedule or collection job has been launched. Streaming RGB storage
support was added to Collector but has not yet been smoke-tested; do not claim
production readiness. The intended raw disk has639GB free at/mnt/sda1, versus
~26GB on the project filesystem. Do not resume collection merely because this
comparison is finished.

`var/custom_goal_pair/real_motion_comparison/` contains a browser review,
20original575episode audit,100cycle landmarks, source and provenance.10episodes
per task are evenly spaced over0..352 and353..574; actual Top/Wrist frames from
5episodes visually reviewed.50/50Task2cycles reach the same historical arm5
hover command (RMS~7e-7deg). Actual state at that instant differs from the target
by median2.03deg, so this establishes a fixed commanded pose, not exact measured
Cartesian equality.2/50Task1release events are unlocated by the>=35threshold.

Important mismatch: real Task2 recorder ignores layer_idx for taught hover and
interpolates joints to that fixed pose; manual alignment/descent follows.
Panda uses layer-dependent hover and Cartesian transport with orientation
interpolation: measured block-centre hover heights6.44/8.45/10.43/12.31/14.27cm
above the table in seed0. Task1 real transport was manual, not a measured60mm
parabola. Both workflows return to observe, but Panda adds explicit80mm retreat.
No trusted cross-robot3D metric or similarity percentage has been established.
Review:http://127.0.0.1:8897/real_motion_comparison/ (HTTP200 verified).

Fixed-hover full video completed: 2386frames at20fps; all5trace arrays
match physics-only seed0 exactly. Red/green/blue hover and final tower images
visually inspected. Review URL returnsHTTP200.

## 250+250 collection resumed (2026-11-19)

Supersedes the paused-collection status above. User explicitly authorized collection
again after the Task2 fixed-hover correction. Task1 is unchanged; Task2 visits a
fixed block-centre waypoint150mm above the table for every colour, then descends
vertically to the current layer. This is not a replay of SO-101 joint commands.

- CSVs: `var/custom_goal_pair/scenarios_adaptive_250ep/Task{1,2}_250ep_Scenario.csv`.
  Original138EP six-column rows preserved;112added. Fixed red/yellow/wood/green/blue.
  Every colour/zone occurs5or6times and sees all4yaw angles0/20/45/75degrees.
  Each colour has63/63/62/62angle counts and50of each micro-position label.
  Every pair in every planned episode meets75mm centre spacing. No same-EP
  source-zone overlap between tasks. All500actual rotated layouts passed preflight.
- Runner: `project/scripts/tools/collect_adaptive_scenarios.sh` / module
  `lerobot.grad_project.simulation.collect_adaptive_scenarios`.
- Production raw output:
  `/mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_500ep_20261119`.
- Durable user unit: `panda-adaptive500-20261119.service`.
  Log: `/mnt/sda1/lerobot_experiments/panda_adaptive500_20261119.log`.
  Inspect `systemctl --user status panda-adaptive500-20261119` and `progress.json`.
  Resume only with matching source/config/CSV hashes using the same command plus
  `--resume`; do not launch a duplicate writer (also protected by file lock).
- Review: http://127.0.0.1:8897/collection_adaptive_500/ . Refresh for new videos.
  This serves a symlink to the external disk, not another copy of the raw data.
- Preproduction smoke: `panda_adaptive_fixedhover_smoke_20261119` on the same disk;
  review http://127.0.0.1:8897/collection_adaptive_smoke/ . Both full5-block tasks
  passed on EP1. Slot2460frames (2360train); stack2502frames (2402train).
  Rendered actions/states/physics exactly matched the physics gate. Converter
  `checked_record` passed both. Smoke runtime103/105seconds per episode, gzip1.
- Production streams512x512RGB per camera at20Hz to HDF5 gzip3 losslessly, plus
  side-by-side MP4 for review. Gzip3 preserves pixels; it saves~9% versus gzip1 in
  the smoke sample. Smoke data retained separately; production starts afresh to
  keep its source/storage manifest consistent. Actual production speed/size must
  be measured, not assumed identical to the smoke.
- Failure handling: physics-screen first, only successful physics is rerun with
  RGB; require exact action/state/physics equality. Accept only full5placements
  and returns,5seconds stable<=2mm, final retreat>=10cm, and valid RGB/action
  lengths/numerics. Failed attempts stay auditable but excluded from accepted.json.
  Missing EPs retried round-robin, preserving zone/colour/order/yaw/micro direction;
  retry offset magnitude0.5..2mm (first2mm).20attempt cap per EP, then stop with
  explicit missing list rather than fabricate completeness.30GiBdisk reserve.
- Converter now accepts the smooth collector's `placed_and_returned` events only
  with its explicit `smooth_fixed_hover_v1` marker; old `placed` records unchanged.
  No LeRobot conversion, upload or model training launched by this collection job.
- Validation:16targeted tests passed (retry invariants, physics gate rejection,
  lossless streamed pre-action RGB alignment, conversion, square-angle utilities).
  The two successful smoke episodes do not establish success across all46zones.

## User-requested30Hz transition (2026-11-19 evening)

User explicitly requested30fps and fixed SmolVLA chunk_size50.20fps is supported
by SmolVLA; it was not a model incompatibility. However50actions cover2.5seconds
at20Hz versus~1.667seconds at30Hz. Collection now uses a separate30Hz scene config,
`project/config/simulation/five_block_goal_pair_30hz.json`, leaving old data intact.
The20Hz user service was stopped with45slot+43stack accepted episodes (88total).
One interrupted attempt is retained and is not in accepted.json.

The new environment advances20physics substeps at600Hz per30Hz action. Merely
setting control_freq30with the old500Hz integration truncates to16substeps in
this Robosuite version, which is32ms rather than33.333ms; this is explicitly fixed.
A local Panda600HzGripper subclass preserves the former normalized opening speed
per physical second. Source library files were not modified.20Hz defaults remain
available for old environments. Tests check actual simulator time for both rates.

Smooth collector path sampling, holds, settle, release, tracking timeouts and final
5-second stability window follow active FPS. Video, raw record FPS, dataset
conversion metadata and50-action verification timestamps use the same rate.
Chunk50is a downstream learning/inference contract, not a limit on raw episode
length. Raw data contains every pre-action observation and corresponding action.
The legacy276EP training script still belongs to the old20Hz baseline; do not
reuse its hardcoded dataset/root and i/20timestamps for this new dataset.

Raw RGB now uses lossless gzip3 chunks of15frames x32x32pixels with bounded batch
buffering. It remains a standard(N,H,W,3)uint8 HDF5 array; no resampling or lossy
RGB conversion.19targeted tests passed, including last partial batch, exact RGB,
pre-action alignment,20/30Hz simulation timing and physical gripper rate.
An initial CPU-render test in /tmp was stopped; it is not accepted production data.
Production uses the original NVIDIA3090EGL renderer. Full GPU smoke results and
service status are recorded below when completed.

30Hz GPU smoke completed successfully: Task1EP1=3700frames, Task2EP1=3766frames;
training suffix cuts150stability frames (3550/3616train frames). Both rendered
traces exactly match physics screening; actual timestep error<3.1e-14seconds and
both MP4 streams report30/1FPS. Size including review video:0.765/0.803GiB;
wall time130.90/140.84seconds. Two-episode extrapolation~392GiB for500episodes,
with~534GiB free at resume. These are early estimates, not guaranteed final totals.

30Hz production resumed from those two successes under user service
`panda-adaptive500-30hz-20261119.service`, PID3783898 at launch.
Output: `/mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_30hz_500ep_20261119`.
Log: `/mnt/sda1/lerobot_experiments/panda_adaptive30_20261119.log`.
Same wrapper with `--output <above> --resume` resumes it if stopped; do not start
concurrent writers. New default scene config is30Hz; protocol includes chunk50
contract. The default collector output uses GPU NVIDIA3090EGL outside sandbox;
inside the tool sandbox EGL silently uses Mesa llvmpipe, so do not mix those RGBs.

Viewer: http://127.0.0.1:8897/collection_adaptive_30fps/ . The previous
`collection_adaptive_500` alias now also points to30fps. Preserved20fps data:
http://127.0.0.1:8897/collection_adaptive_20fps/ . No20fps episodes are relabelled,
resampled or mixed into30fps collection.30GiB free-space stop guard remains.

One30Hz episode was also converted locally to `/tmp/panda30hz_lerobot_smoke`
for a full numeric/video/50-action loader audit. This is a disposable smoke dataset,
not bulk conversion or model training; raw data remains on the external disk.

30Hz LeRobot smoke audit PASSED:3550training frames, all numeric/video frames,
50-step action windows and boundary padding, dataset stats, and actual SmolVLA
preprocessing shape(2,50,7). Video RGB/YUV conversion max pixel difference2;
raw HDF5 remains lossless. No training or upload performed. Evidence:
`var/custom_goal_pair/validation_30hz/conversion_verification.json` and `tests.log`.
Verifier uses writable HF_DATASETS_CACHE=/tmp/panda30hf-datasets with offline Hub.

### 2026-11-19 21:52 KST: user selected original20fps collection again

Supersedes30Hz production above. Stopped30Hz service with8accepted episodes
(slot4/stack4), preserved separately; progress marks stopped_for_20hz_resume.
Resumed original20Hz dataset from88accepted (slot45/stack43), target250each.
Use `project/scripts/tools/resume_adaptive_20fps_collection.sh`: verifies hashes
and loads the original10simulation modules from the dataset source_snapshot
via simulation package search path. It does not use the current30Hz collector
or bypass the original protocol equality check. Original512square cameras,
20Hz controller, scene/CSV/seed/motion and physics/RGB acceptance are unchanged.
Original88raw files audited;500layout preflight passed; collecting missing
slotEP44attempt2 at21:52. Failed attempts excluded and missing EPs retried.
Service: panda-adaptive500-20hz-resume-20261119.service
Log: /mnt/sda1/lerobot_experiments/panda_adaptive20_resume_20261119.log
Output: /mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_500ep_20261119
Viewer collection_adaptive_500 alias restored to20fps; collection_adaptive_30fps
still links preserved30fps artifacts. Previous STOPPED_FOR_30HZ marker renamed
HISTORY_STOPPED_FOR_30HZ. No upload/training/deletion. Futuretraining chunk50
at20Hz spans2.5seconds; do not mix these raw frames with30Hz data.

### 2026-11-20: adaptive500 completion, approved old-data cleanup, conversion/training queue

Original20fps collection completed250slot+250stack at12:40KST. Independent raw
validation passed all500,1,168,253training frames: numeric values/time/coverage,
75mm spacing, ordered lifts/placements/returns, final5s stability and retreat;
three RGB frames per view checked, full RGB verification deferred to converter.
Report: var/custom_goal_pair/adaptive500_preflight_20261120/raw_audit.json.

User explicitly approved deleting the old276EP dataset to fund new conversion.
Deleted only collection_75mm_276, collection_75mm_supplement,
collection_75mm_stack_supplement, collection_75mm_slot_final,
collection_75mm_276_completed, lerobot_75mm_276 under var/custom_goal_pair.
Freed209.232GiB on systemdisk.871metadata/source/CSV files archived first under
archive_276_metadata_before_cleanup_20261120; cleanup_plan.json records deletion.
Old expert_baseline_150k_seed20261118 weights and evaluation videos preserved,
but old raw-dependent re-evaluation is no longer possible from those removed files.
New500 raw and30fps8EP archive untouched. Recompression pilot was isolated only;
no original raw file was repacked and no NAS transfer occurred.

Pipeline started14:09KST under panda-adaptive500-convert-train-20261120.service.
Launcher: project/scripts/gpu/prepare_train_adaptive500.sh
Dataset: /home/eslab/lerobot/var/custom_goal_pair/lerobot_adaptive500_20fps
Run: /mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120
Status/log: var/custom_goal_pair/adaptive500_preflight_20261120/pipeline_status.json
and pipeline.log. Source hashes archived in pipeline_source_snapshot.
CURRENT at launch: CONVERTING, not yet verified or training.
Queue: convert -> all-frame numerical/RGB+loader verification -> grouped split
->8step training/save/reload smoke ->2step reset/image/action interface smoke
for each task ->fresh public-base Expert-only150k, batch32, seed20261120.
No LoRA/PCGrad/RWFM/augmentation; LR1e-4 to2.5e-6,3000warmup; chunk50/replan10,
20Hz,512square2views; same baseline optimizer/precision. Each task225train/25val,
exact grouped zone-set split(no group shared), training-only normalization.
Actual92groups passed deterministic exact50EP holdout; conversion and split unit
tests4passed.150k produces4.8M frame samples (~4.6train-frame equivalents), not
proof of convergence; intermediate validation and25k rollouts remain enabled.
All stages fail closed on errors. No upload. Full conversion/smoke/model success
must be checked from artifacts; not claimed by queue launch.

### 2026-11-20 20:42KST: user-requested shorter verification and one video repair

Conversion completed all500. Full audit stopped after219 episodes passed when
user requested skipping the long verification to train. Full audit NOT complete.
Replaced with all numeric values/timestamps, all1000video metadata counts,
five RGB/50-action/padding/task loader samples per episode and normalization
checks. Explicit --allow-sampled-verification required; no full-pixel claim.
Metadata scan found one real conversion defect: episode462(slot233attempt1),
camera2 had2406 rather than2407frames. Original log confirms encoder queue
overflow dropped1frame; raw intact. Re-encoded that video synchronously from
raw, checked all2407RGBframes(max rounding2) and20Hz timestamps. Rebuilt its
duration, per-episode and aggregate camera2stats; numeric stats unchanged.
Old video/meta preserved in adaptive500_preflight_20261120/repair_episode462.
Repair report and short-audit source snapshot retained in preflight directory.
Original service inactive; restarted as
panda-adaptive500-sampled-train-20261120-retry.service.
Log sampled_pipeline.log and same pipeline_status.json. Short audit -> grouped
450train/50val ->8step smoke ->2step/task interface smoke ->fresh Expert-only
150k(batch32). Training has not started as of queue restart; consult live status.
The previously reported zero errors is superseded: current500conversion had
one dropped-video-frame defect, now repaired. No raw deletion or upload.

20:46KST update: sampled audit PASSED all500EP/1,168,253 numeric frames,
1000video metadata entries and2500loader samples; stats/processors passed.
Train split225+225EP=1,050,571frames, validation25+25EP.8step GPU smoke passed,
both task reset images/states and2step rollout interfaces passed (not success
rate tests). Fresh production training actually started20:46:16KST and reached
step20 with finite loss/gradients; peak allocated GPU8.95GiB, batch32 without
accumulation. No OOM observed. Consult train/status.json for later progress.

### 2026-11-21:125k training-layout evaluation

User requested checking seen training layouts after validation full success0/5
per task. Started panda-adaptive500-train-layout-125k-20261121.service alongside
ongoing production training (13.4GiB GPU free before evaluation).
Existing frozen-checkpoint evaluator selected5random training zone groups,
one EP/task/group, before outcomes: slot[180,258,390,478,294],
stack[47,267,325,415,481]. Selection and checkpoint hash saved in
train/rollout_train_125000.plan.json. Same180s/20Hz/chunk50/replan10 asvalidation.
Output train/rollout_train_125000. Completion must be read from summary.json;
launch does not imply completion or success. Comparison report auto-updates
via panda-adaptive500-train-layout-report-20261121.service (30s interval).
Local viewer: http://127.0.0.1:8897/adaptive500_rollouts/layout_comparison_125000/
No inference/controller changes applied. All50return_observe segments in the
10selected raw demonstrations exist,2.8–2.85s each; this rules out missing
return labels in these examples only, not an explanation of policy failures.
Source return audit saved in var/custom_goal_pair/adaptive500_rollouts/.

2026-11-21 return diagnosis: replayed saved125k policy actions unchanged for
train slot180/390 and validation stack50 without rendering. All3600steps/EP
matched logged block coordinates exactly(max error0), enabling reconstruction
of EEF/gripper contacts. None entered20mm of raw observe XYZ after first red
correct-goal event. Late20s median home distances:220.7/186.1/68.7mm;
close-command fractions99.25/100/100%; red-contact fractions100/0/0%.
Hence distinct failures: recontact/regrasp nearred, or empty closedgripper
stopping after partial retreat. Source tenEP contained all50return segments.
This diagnoses output behavior, not a proven learning cause or taskinterference.
Current select_action consumes10of50then recomputes; future-chunk phase changes
have NOT been inspected; do not claim replan10 causes the stall.
Artifacts/viewer: var/custom_goal_pair/adaptive500_rollouts/return_diagnostic/;
return_diagnostic_frames.jpg shows20,30,60,150s. Training-layout evaluation
continues independently; no training or controller parameters changed.

### 2026-11-21 20:21KST: historical chunk-tail and matched horizon probe

Task1 training EP180/390: reconstructed16full50-action chunks at original
20,30,30.5,31,31.5,32,60,150seconds. Same pre-action observation and original
CUDA noise schedule; every first10 action exactly matched historical log.
Late chunks often contain upward/home-directed motion while first10stay near
zero or adjust gripper. Consecutive30s probes show postponement on replan10.
Task2 validation EP50 historical strict check rejected at20s(maxerror.00182645);
recorded historical_probe_status.json; no false exact-reproduction claim.

Executed matched counterfactuals at original30s,20s duration, horizons10/50,
for EP180/390/50. Both modes had identical initial state/images hashes and
identical first50 predictions. Physics replay prefix matched all blockpositions
exactly. Fixed time-indexed noise shared across conditions. Subsequent inputs
follow actual executed actions. No weight/physics/camera/controller changes.
First2.5s EEF rise(mm),10vs50: EP180 .4vs79.0; EP390 .4vs77.5;
EP50 1.3vs.3. Closest distance to rawobserveXYZ(mm),10vs50:
180214.7vs145.9,390185.3vs147.7,5068.0vs74.4.
All6failed to enter20mm ofhome or lift yellow during20sextra execution.
Thus execution truncation suppresses planned retreat in theseTask1 examples,
but50execution alone did not recover full return/next-block behavior.
Task2 paired runs valid mutually matched reruns, but first10 vs historical
at30s differ max.008219; do not call them exact historical continuation.
No full-episode success-rate improvement is claimed from this diagnostic.
Artifacts/code/videos: var/custom_goal_pair/adaptive500_rollouts/chunk_tail_probe/.
HTTP viewer /adaptive500_rollouts/chunk_tail_probe/. Production remainsreplan10.
Training-layout125k evaluation also completed5/task,fullsuccess0/5both; comparison
page available at /adaptive500_rollouts/layout_comparison_125000/.

### 2026-11-21: expert vs policy post-release input diagnosis

User authorized checking whether successful expert post-release inputs produce
return commands while policy-generated inputs produce descent. Implemented
`src/lerobot/grad_project/simulation/probe_postrelease_return.py`; artifacts and
viewer: `var/custom_goal_pair/adaptive500_rollouts/postrelease_input_probe/`.
Fixed checkpoint125000, same prompts/processors, three common noise seeds
20261121/22/23; 36 predictions across EP180/390(train Task1), EP50(validation
Task2), expert release-end/return-start/return-middle and policy post50 inputs.
Six physical continuations execute all50 actions at20Hz using first noise seed.
No training/model/default evaluation settings changed.

All three expert return-start simulator replays matched raw state AND both raw
images exactly. Learned continuations from these states (not expert actions)
returned to within3.80/3.67/2.61mm of observe XYZ, with actual EEF ascent
111.72/111.49/111.90mm respectively. From policy-generated Task1 inputs the same
checkpoint/noise instead closed and descended42.29/34.85mm, ending177.30/175.14mm
from observe. All three inference noise seeds agree on the sign of Task1 ascent
vs descent and opening vs closing. Task2 policy input ascended16.20mm but closed,
ended147.84mm from observe. This Task2 input is NOT matched return-start phase:
the previous50-action branch had descended, so do not label it ascent-complete.

Task1 expert vs policy input EEF differences11.89/11.57mm and orientation
0.50/0.55deg. Finger qpos absolute sums (not contact-surface gaps): expert49.69mm
both, policy29.78/41.36mm. Images differ as a result, with differing block poses
also possible. This supports sensitivity to policy-induced state deviation,
not failure to learn any return behavior. Which feature causes the mode change
(EEF, jaw, image, block state) remains unresolved; no causal attribution to jaw
alone or Task1/Task2 interference. These are local2.5s interventions, not full
task success tests; only first seed physically executed. HTTP comparison page
contains paired raw inputs and learned continuation videos plus JSON evidence.
