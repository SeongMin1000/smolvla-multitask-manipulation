# Hardware, Network, Paths, and Variables

Last synchronized: 2026-08-06

## Machines

| Role | Known hardware and responsibility |
| --- | --- |
| Robot/client PC | No training GPU; connects SO-101 follower/leader and three cameras; records data; runs async client and safety loop |
| GPU PC | RTX 3090 24 GB VRAM, 32 GB RAM; trains models and runs async policy server |
| Network | Tailscale between robot PC and GPU PC; current GPU endpoint `100.85.69.64:8080` |
| Final edge device | Jetson Orin Nano; handles robot/camera-side work and communicates with evaluation server |
| Evaluation server | Provided by course staff; team must deliver a Docker image; `nvidia-driver-580-open` is planned |

The Tailscale address is an active-profile value, not a permanent constant.

## Robot and camera devices

| Purpose | Stable device path |
| --- | --- |
| SO-101 follower | `/dev/so101_follower` |
| SO-101 leader | `/dev/so101_leader` |
| Top camera | `/dev/cam_top` |
| Wrist camera | `/dev/cam_wrist` |
| Belly / Side camera (Deprecated) | `/dev/cam_belly` (Unused) |

Camera contract:

- `640 x 480`
- 30 FPS
- MJPG
- camera count: two (`top`, `wrist`; side/belly camera unused)
- Top camera (`/dev/cam_top`) V4L2 hardware controls set to hardware defaults:
  - `brightness=0`, `contrast=40`, `saturation=64`, `hue=0`, `gamma=300`, `sharpness=50`
  - `white_balance_automatic=1` (Auto White Balance enabled), `power_line_frequency=1`
  - `auto_exposure=3` (Aperture Priority Mode), `backlight_compensation=0`

Use stable udev aliases above. Do not replace them with transient `/dev/videoN`
paths in committed scripts.

## Software baseline

- LeRobot version: `0.5.2`
- Python: `>=3.12`
- Conda environment used across all machines (PC and Jetson edge): `lerobot` (Python 3.12, conda-forge CPU PyTorch 2.11.0 on Jetson)
- Hugging Face namespace: `eslab1234`
- Primary policy: SmolVLA
- Async transport: gRPC/TCP-style LeRobot async inference over Tailscale

Run local CLI help before using flags:

```bash
conda activate lerobot
cd ~/lerobot
lerobot-train --help
python -m lerobot.grad_project.recording.smolvla_record_observe_return --help
python -m lerobot.async_inference.policy_server --help
python -m lerobot.async_inference.robot_client --help
```

## Canonical paths

| Item | Repository-relative path |
| --- | --- |
| Project Python | `src/lerobot/grad_project/` |
| Async client/server | `src/lerobot/async_inference/` |
| SO-101 follower safety | `src/lerobot/robots/so_follower/` and `src/lerobot/robots/utils.py` |
| Runtime poses | `project/config/runtime.json` |
| OpenCV detector | `project/config/detector.json` |
| Target verifier | `project/config/target_verifier.json` |
| Detector background | `project/assets/opencv/top_background.png` |
| Empty target reference | `project/assets/opencv/target_empty_reference.png` |
| Active experiment profile | `project/config/experiment-profiles/active.env` |
| GPU launcher | `project/scripts/gpu/run_smolvla_red_policy_server.sh` |
| Robot launcher | `project/scripts/robot/run_smolvla_red_observe_inference.sh` |
| Fixed historical safety wrapper | `project/scripts/robot/run_smolvla_red_latest_safe.sh` |
| Runtime regression entry point | `project/scripts/tools/check_runtime_regressions.sh` |
| 5-Block one-take recorder (v3) | `src/lerobot/grad_project/recording/hybrid_record_5blocks_onetake_v3.py` |
| 5-Block recorder launcher | `project/scripts/robot/run_hybrid_5blocks_onetake_v3_record.sh` |
| 34-Point ruler calibration | `project/config/grasp_pixel_to_robot_record.json` |
| 34-Point ruler samples backup | `project/config/ruler_calibration_samples_record.json` |
| 45-Point 2-step joint teacher | `project/scripts/tools/teach_block_hover_joints.py` |
| 45-Point demonstration samples | `project/config/hover_demonstration_samples_record.json` |
| Taught RBF joint model | `project/config/hover_joint_model_record.json` |
| Leader wrist roll calibration | `project/config/calibration/teleoperators/so_leader/leader.json` |
| Generated artifacts | `var/` |

`run_smolvla_red_latest_safe.sh` intentionally assigns fixed values and will
override previously exported profile values. Use the general observe launcher
when evaluating `active.env`; use the fixed wrapper only to reproduce its
named 126-episode configuration.

## Core environment variables

| Variable | Meaning |
| --- | --- |
| `LEROBOT_ROOT` | Absolute repository root; normally `$HOME/lerobot` |
| `HF_USER` | Hugging Face namespace, `eslab1234` |
| `LEROBOT_RUNTIME_CONFIG` | Canonical runtime JSON override |
| `LEROBOT_DETECTOR_CALIB` | Canonical detector JSON override |
| `RUNTIME_CONFIG` | Compatibility alias used by some launchers |
| `ROBOT_PORT`, `TELEOP_PORT` | follower and leader serial aliases |
| `TOP_CAM`, `WRIST_CAM`, `BELLY_CAM` | camera aliases |
| `WIDTH`, `HEIGHT`, `FPS` | camera/control rate |
| `SERVER_ADDRESS` | robot-client destination as `host:port` |
| `POLICY_SERVER_HOST`, `POLICY_SERVER_PORT` | GPU bind address and port |
| `INFERENCE_LATENCY` | server target latency; current reference `0.033` s |
| `OBS_QUEUE_TIMEOUT` | server observation wait timeout; current reference `1.0` s |
| `MODEL_PATH` | active Hugging Face model/checkpoint |
| `TASK` | exact task instruction used by the dataset/checkpoint |
| `CAMERA_KEY_MODE` | `dataset` for `top/wrist/belly`, `policy` for `camera1/2/3` |
| `ACTIONS_PER_CHUNK` | number of predicted actions consumed per response |
| `CHUNK_SIZE_THRESHOLD` | client queue refill threshold |
| `AGGREGATE_FN_NAME` | current reference `latest_only` |
| `MAX_RELATIVE_TARGET` | maximum coordinated command-vector step |
| `MAX_TRACKING_ERROR` | watchdog command-to-feedback error threshold |
| `TRACKING_ERROR_GRACE_STEPS` | consecutive error steps before abort |
| `INFERENCE_SECONDS` | `0` means run until stop/watchdog |
| `DISABLE_TORQUE_ON_DISCONNECT` | keep `false` unless arm is supported and behavior is intended |
| `SKIP_CONFIRM` | keep `false` for physical runs |

Training variables live in the same profile but are not direct LeRobot CLI
flags. The training skill must translate them only after inspecting
`lerobot-train --help`.

## Camera-key contract

Two valid naming layers exist:

| Mode | Raw observation keys | Use when |
| --- | --- | --- |
| `dataset` | `top`, `wrist` (historical 3-cam: `top`, `wrist`, `belly`) | Checkpoint preprocessor contains a saved rename map to policy keys |
| `policy` | `camera1`, `camera2` (historical 3-cam: `camera1`, `camera2`, `camera3`) | Checkpoint declares those canonical image features directly |

Do not guess. Inspect checkpoint `config.json`, processor config, dataset
features, and policy-server log of the effective rename map. A mismatch can
raise `KeyError` or route the wrong camera into a policy input.

## Current preprocessing contract

- Camera transport may produce uint8 `[0,255]` or float `[0,1]`.
- `prepare_image` normalizes to float `[0,1]` exactly once.
- Async helper does not force SmolVLA to a square image.
- SmolVLA performs aspect-ratio-preserving resize and zero padding to
  `512 x 512` (`resize_imgs_with_padding`).
- ACT and other fixed-shape policies may use the async helper's fixed resize.
- Bilinear interpolation uses `align_corners=False`.

Run the regression tool after changing any part of this route.

## Current runtime pose snapshot

`project/config/runtime.json` currently contains this observe pose:

| Joint | Value (degrees) |
| --- | ---: |
| `shoulder_pan.pos` | `-0.9670` |
| `shoulder_lift.pos` | `-87.4286` |
| `elbow_flex.pos` | `16.6593` |
| `wrist_flex.pos` | `95.4725` |
| `wrist_roll.pos` | `-7.0330` |
| `gripper.pos` | `45.0` |

Read-only recheck on 2026-11-02: current `runtime.json` uses gripper45.0;
older recorded Task1 observe frames used about27. The runtime pose itself was
not changed during the simulator audit. The offline simulator now starts from
this current observe pose, with five free blocks on the table and no held block.

An older discussed observe candidate was around pan `-7.6923`, lift
`-101.0549`, elbow `20.8791`, flex `99.5165`, roll `-1.4945`, gripper `27.0`.
Do not replace the canonical pose with that historical candidate without a
physical verification and explicit user decision.

## Secret-handling rule

Profiles may store public repo IDs, device aliases, ports, and non-secret
hyperparameters. Never store access tokens, API keys, passwords, SSH private
keys, cookies, or signed download URLs.


## Offline MuJoCo workspace snapshot (2026-11-02)

- **USER-CONFIRMED TOP CAMERA LOCK (2026-11-03):** `project/config/simulation/so101_top_camera_locked_20261103.json` is the full approved scene recipe; `.camera.json` alongside it stores Top only. Top pose/FOV must remain unchanged unless the user explicitly requests a change. Source: `var/sim/target_toward_robot8mm_20261103_005035/config.json` (no later saves found in top_alignment_target_shift_01). Active `so101_dataset_v1.json` now matches this recipe; default launcher opens the approved camera/geometry. Frozen XML: `var/sim/so101_top_camera_locked_20261103/scene.xml`. Target white inner edge24.2cm from robot-side board edge;checker width80.5cm/depth80cm;paper width79.5cm/depth14cells. Wrist remains independent. This visual user approval is not independent physical calibration. Older camera candidates and25cm target placement descriptions below are historical.

- Alignment overlay update: align_top_camera starts with real-image opacity30percent (70percent transparent). `Real opacity %` slider spans0..100;0=simulation only,100=real only. Click top-right OVERLAY button or O to toggle. Bottom zoom uses the same opacity. S now also saves overlay.png and records opacity in alignment.json. Camera parameters unaffected by overlay display settings; this supersedes the older fixed50percent description below.

- Interactive whole-view alignment: `PYTHONPATH=src DISPLAY=:1 MUJOCO_GL=egl python -m lerobot.grad_project.simulation.align_top_camera --config <current-view-config> --image <640x480-real-top.png> --points <saved-point-list.json> --output-dir var/sim/top_alignment_manual_01`. Sliders adjust forward/height at0.1mm and down pitch at0.01deg relative to input; position toward base is positive forward. O toggles50percent overlay; bottom60rows shown at2x in both axes. A enables pairing visible checker intersections: click yellow marker in RIGHT simulation then same physical intersection in LEFT real frame; U removes last added pair. F jointly fits all clicked target/checker pairs over forward/height/pitch with fixed FOV/geometry; add spatially spread checker points before relying on F. R resets camera sliders; S saves separate save_<timestamp>/config.json/XML/points/report/comparison without modifying input; Esc exits. --render-only saves baseline preview headlessly. Robot/block poses are unchanged diagnostic scene, so use static landmarks for this alignment.

- Latest user dimensional correction: checker width80.5cm (depth80cm retained),24.2cells across => square0.805/24.2=0.03326446280991736m. White width79.5cm, depth14cells=46.5702479339cm; side margins0.5cm. Rear first-cell35percent retained and lateral motif scaled about board center. Active/recommended recipes updated; current manually adjusted Top camera retained in a separate fresh checker805mm_<timestamp>/current_view candidate. Older81cm descriptions below are historical.

- `fit_top_corners --evaluate-only --config <current-view-config> --target-edge outer` clicks real landmarks and measures current Top projection without camera fitting. Black outside24x14cm corners require outer; white inside20x10cm uses inner. Outputs points/report/overlay/evaluated_config only; no scene or input changes. At least one point suffices; S skips unavailable corners. Reports per-point sim-minus-real dx/dy, Euclidean distance, mean/max/RMS pixel distance. Latest manual-view candidate at time of addition: `var/sim/checker35_top_down05_20261102_232511/config.json` (rear cell35percent, total2.5cm toward robot and1.5deg down from outer-corner fit).

- Landmark Top fitting: `PYTHONPATH=src DISPLAY=:1 python -m lerobot.grad_project.simulation.fit_top_corners --image var/sim/so101_rebuild_20261030/clean_ep353_f0_top.png --output-dir var/sim/top_corner_fit_01`. Default fits four WHITE inner target corners at fixed current FOV; `--fit-group paper` instead fits paper corners if all visible. Order: rear-left, rear-right, front-right, front-left (rear=robot side; left=negative Y), then other group as checks. S skips invisible points, Backspace undoes, Enter fits, Esc cancels. Original uncropped640x480 required. Writes points/report/overlay and candidate `scene/config.json`/`scene.xml`; input config never overwritten. Reuse/edit annotations with `--points <points.json>` (list of label/xyz_m/pixel/use_for_fit). Other known landmarks may be added there. Fixed intrinsics and assumed registration remain limitations.

- Current white-paper dimensions: user specified width79.5cm and depth14checker cells, hence depth46.8595041322cm at cell81/24.2cm. Applied to active/recommended configs, retaining rear alignment with fixed base and lateral centering (0.75cm board margin per side). Camera/joint parameters and target datum retained; old paper-size descriptions below are historical.

- Current checker comparison: active project JSON and `var/sim/workspace_80cm_20261102/recommended/config.json` use assumed width81cm and24.2cells across it, hence cell0.03347107438016529m. Depth80cm, paper bounds, pattern origin/phase, cameras and joint calibration are retained. This supersedes the earlier3.2cm proportional hypothesis; not independent physical metrology. Fresh scenes/backups: `var/sim/checker_81cm_24p2_20261102_223421/`. Earlier80x80cm descriptions below are historical snapshots.

- User-confirmed checkerboard80x80cm beneath white paper (corrected from85cm on2026-11-02); blocks4x4x2cm.
- White target inner20x10cm; painted border2cm, hence outer24x14cm.
-25cm from the ROBOT-SIDE board edge to the first WHITE target edge; nearest black outer edge is23cm. This is not the image-front edge.
- Active offline config: project/config/simulation/so101_dataset_v1.json; fresh GUI launcher: bash project/scripts/tools/open_so101_sim.sh.
- Paper size/pose and checker3.4cm motif/phase are image-derived; camera, motor/contact and nominal registration remain draft. See var/sim/so101_measured_workspace_20261102/final_validation.json. These numbers do not validate real policy success.


## Live policy simulation (2026-11-02)

```bash
bash project/scripts/tools/open_so101_sim.sh --model 865
```

The local GUI loads the original865150k preset paused. F5:575285k / F6:865150k, Space:run/pause, R:reset,1/2:change task+reset, T/W/3:Top/Wrist/free view. No video required or saved. --model also accepts a checkpoint directory; its own processors are default. Task2/300seconds are defaults (maximum300sim seconds per reset). CUDA-enabled desktop needed; no physical robot/server/active.env. Actual camera editing pauses inference and discards stale chunks. The launcher now defaults to the2026-11-03 asynchronous settings described below; `--control sync --refresh 35` restores the earlier physics-paused35-action comparison.


### Current base/paper registration (2026-11-02)

User confirmed rear of fixed base housing flush with robot-side paper edge. Active CAD prior uses base_so101_v2 rearX=-0.0223647122m for paper/board back; target centerX=0.277635288m preserves25cm to first white edge. Board is80x80cm after user correction, target20x10cm inner plus2cm paint. Top is leveled/recentered (goal centeru320; equal rear side margins12.62px); shadowOFF. Nearby five-block rowX0.163562809m,Y-0.16/-0.08/0/0.08/0.16m. Prior world-coordinate placements remain in old frozen scenes; this is a changed nominal registration, not updated offline FK evaluation or physical calibration.


### Calibrated offline inspection recipe (2026-11-02)

The active project JSON remains the original user leveled view. Inspect improved pickup replay geometry separately:

```bash
bash project/scripts/tools/open_so101_sim.sh --config var/sim/workspace_80cm_20261102/recommended/config.json --save-config var/sim/workspace_80cm_20261102/recommended/config.json --model 865 --task 2 --seconds 180
```

Starts paused; Space starts. Same pinned native865,50chunk/35refresh. No historical async latency/mixing. Recommended original joint-only calibration reproduces24/30check pickups versus6/30before, not full slot/stack tasks. Experimental joint+wrist alternate in joint_wrist_fit/pixelscale20/config.json gives22/30replay pickups but somewhat more policy progress in3noise seeds; not adopted as physically superior. See summary.json and verification.json in same root. All initial3Dblock positions are RGB-inferred.


### Board-size correction to80x80cm — 2026-11-02

User corrected85x85cm to80x80cm. Active simulation JSON updated atomically, old bytes retained in var/sim/workspace_80cm_20261102/active_before_80cm.json. Preserve robot-side rearX=-.0223647122m, goal center/25cm-to-white datum,20x10cm inner+2cm paint,4x4x2cm blocks, cameras, native initial state and each recipe's joint conversion. Board front retracts5cm and both lateral edges2.5cm; update redundant half-extents/center. Prior paper side extents were inferred from board, now clipped within80cm; paper size itself still not independently measured. Old frozen85cm simulation/model results retained and NOT relabeled as80cm results. New calibrated inspectable recipe: var/sim/workspace_80cm_20261102/recommended/config.json; default project JSON also uses80cm but preserves its own prior motor/camera choices. GUI launched originally with --task2;1/2 changes task+resets, so no claim about unknown prior keypresses.21workspace/simulation/camera tests pass with existing dimensional expectations updated to80cm. Actual new calibrated scene geometry checked80cm extents,25cm white-edge and5freeblocks supported after2s; Top screenshot in same root. JSON parsing/project compilation/shell syntax and scoped whitespace checks passed. No model training or physical robot use.


### Current default viewer includes restored joint calibration — 2026-11-03

User requested restoring the previously improved joint offsets. The canonical default project/config/simulation/so101_dataset_v1.json now combines them with the latest USER-LOCKED Top camera and current stage; do not substitute the older recommended recipe wholesale. Start with `bash project/scripts/tools/open_so101_sim.sh --model 865 --task 2 --seconds 180`; Space starts/pauses, Rresets the already-loaded scene. Changing a JSON requires fresh launch, not just R. Backup and verification: var/sim/grasp_restore_20261103_182625/restore.json. Two180s native checks restore red pickup but do not complete placement/stacking or advance to other colors. Gripper-zero/span experiments remain unadopted.

### Asynchronous simulation queue — 2026-11-03

The initial async trial supplied `--control async --chunk-size-threshold 0.8 --latency-ms 120`; the current launcher uses threshold0.2 after the descent test below. Native chunk remains50; aggregation is latest_only. Threshold0.8 means **40remaining**, so the first refresh is requested after10actions, NOT40consumed. User recalled about120ms but could not confirm whether it included inference; treat it as an assumed lumped processing/transport delay. At30Hz the response first becomes available after4ticks=133.33ms; server mailbox waiting and unfinished real GPU work can add observation age. This is an emulator, not a recording of historical network timing.

While a GPU future runs, physics continues consuming prior actions; an empty queue holds the last target while physics continues. Latest-only replacement drops incoming timestamps<=last executed action, matching current RobotClient. Server-side one-slot latest-observation mailbox, duplicate timestamp filtering, native-state L2<1 filtering, and must-go empty-queue override mirror local source. The GUI uses the background GPU worker; deterministic offline comparisons compute predictions immediately in wall time and delay their availability in simulation time. No fake release, attachment, GT feedback, or model changes. The launcher accepts trailing overrides, e.g. `--control sync --refresh 35` or `--latency-ms 240`. Direct Python viewer CLI retains sync default for backward compatibility.

Fresh launch: `bash project/scripts/tools/open_so101_sim.sh --model 865 --task 2 --seconds 180`. Saved scene metadata `live_policy.json` records mode/threshold/latency and checkpoint; `async_events.json` records the current episode's queue events on clean viewer exit. Reset clears the current episode's event history. Source: `src/lerobot/grad_project/simulation/async_policy.py`. Geometry/config/locked Top are unchanged.


Current async default after descent diagnosis (2026-11-03): `--control async --chunk-size-threshold 0.2 --latency-ms 120`, native50/latest_only. Threshold0.2 means10remaining(first request after40consumed). Controlled3seed tests recover red descent/opening around20–22s, but next-color progression remains failed; this is not a validated real-world setup. Keep original locked Top and restored joint calibration. Use explicit0.8only to reproduce the earlier trial. Source code AsyncLiveRollout constructor/standalone viewer defaults remain0.8 for compatibility; launcher passes0.2explicitly. See `var/sim/async_latest50_threshold02_delay120_20261103/`.


-2026-11-03 wrist-view provisional update: canonical `cameras.wrist` now camera-only screenshot compromise, FOV74.18deg; native observe and Top locked camera retained. Exact rollback config: `var/sim/wrist_camera_only_20261103/canonical_before_exact.json`. Before/after image `before_after.jpg`; no policy efficacy validation.

-2026-11-03 superseding wrist correction: FOV42.594deg replaces provisional74.18deg; fixed finger/target approximate image fit; moving jaw still unresolved. Latest before/after and rollback under `var/sim/wrist_fixed_finger_refit_20261103/`. Native observe and Top unchanged.

-2026-11-03 latest wrist preset supersedes42.594deg: ep0-reference camera FOV44.749deg and simulation initial jaw27.207977; first5observe/global mappings/Top retained. Current runtime.json jaw45 is intentionally overridden only in simulation initial preset; source is actual original865 ep0 state, not identified user-photo telemetry. Artifacts/rollback `var/sim/wrist_reference_ep0_refit_20261103/`. Background target alignment remains unresolved.


### User-reference wrist camera angle correction — 2026-11-03

Supersedes ep0-reference camera extrinsics only: active wrist FOV44.013234deg, local position[-0.015531627,0.051629995,-0.034561122]m; exact axes in canonical JSON. Fit used manual finger outlines and three visible target inner corners from the user's latest934x704 real screenshot, with current initial jaw27.207977 and all other native joints fixed. Goal tilt now follows the reference direction; right fingertip height still differs, CAD finger appearance and close test-block layout remain different. Approximate visual fit, not uniquely identified calibration or improved policy performance.

Only cameras.wrist changed. Initial state/global joint offsets, jaw mapping, locked Top and physics unchanged. Reset Top pixels and30identical-command qpos/final Top pixels were byte-identical. No model rollout evaluation. Artifacts and exact rollback: var/sim/wrist_user_angle_refit_20261103/{before_after.jpg,after.png,verification.json,canonical_before_exact.json}. Fresh launch required to load JSON.


### Optional hard-filament CAD contact comparison — 2026-11-03

Default remains so101_dataset_v1.json. To open the separate unvalidated CAD/contact comparator:

```bash
bash project/scripts/tools/open_so101_sim.sh --config project/config/simulation/so101_cad_contact_hard.json --save-config project/config/simulation/so101_cad_contact_hard.json --model 865 --task 2
```

Uses current cameras/poses and native865 async/latest50/.2/120ms, initially paused. S writes only this comparator camera config. Segmented CAD contacts reduce numerical overlap but replay lift count20/30vs26/30and self-alignment unresolved; do not call this an improved grasp model or validated physical calibration. User confirmed HARD printed filament. Start without --config to return to existing default.


### Interactive wrist overlay editor — 2026-11-04

Added simulation/align_wrist_camera.py, project/assets/simulation/wrist_alignment.html and project/scripts/tools/open_wrist_alignment.sh. Local single-thread HTTP server127.0.0.1:8877 owns OSMesa renderer;7recorded preclose wrist images and exact observation.state. Camera-local startup translation3axes (0.1mm), XYZ angle offsets (0.1deg), vertical FOV and client overlay opacity. Switching references preserves camera controls. Static block layout is inferred INITIAL layout, not reconstructed post-action state. No image registration/warp, no robot pose edits, no policy inference; cannot identify motor/calibration errors from visual fit alone.

Source scene is frozen manual_friction05_return_20261104; current running simulator remains unchanged. Candidate saves only edited wrist camera plus audit metadata to var/sim/wrist_alignment_20261104/edits/candidate_config.json with timestamped backups; NOT automatic default/current-viewer update. UI also saves last_edit.json and saved_overlay50.png. Startup script defaults depend on preserved local diagnostic assets; supports CLI overrides. Tests:7scene render, changed pixels, exact reset, unchanged Top pixels/qpos, saved other config fields preserved, invalid inputs rejected; HTTP info/render smoke and browser launch successful. JSON and shell syntax checks run. No hardware/model tests because camera-only offline tool.


### Top browser alignment with initial layouts — 2026-11-05

User explicitly requested HTML Top controls, multiple references restricted to initial poses, and matching blocks. Extended existing align_wrist_camera.py/browser UI with optional camera and reference manifest; legacy wrist CLI preserved. New open_top_alignment_browser.sh runs localhost8878. Six references: original865 episodes0/20/48/353/372/400 frame0 RGB plus exact recorded state[0]. No post-grasp frames or common substituted observe pose. Thirty block centers/yaws inferred from previously reviewed/corrected frame0 color rectangles using startup Top projection at20.1mm top plane,4x4x2cm blocks; centerZ10.1mm. Positions remain fixed during camera edits, are camera-dependent image estimates, not independent calibration landmarks. Use target/paper/checker for calibration. Six initial50percent overlays visually checked; small silhouette differences remain.

Source latest wrist_candidate_applied_20261104 frozen scene/config preserves saved user wrist camera. Shared UI supports camera-local XYZ translations/rotations,FOV,opacity,scene switch,reset and separate save. Top save includes selected reference initial_state/initial_blocks and all reference layouts separately; updates OpenCV Top metadata through CameraEditor. Input defaults/current MuJoCo viewer untouched. Artifacts var/sim/top_browser_alignment_20261105/references.json,starting_config.json,six_initial_overlays.jpg,launch.json,server.log; user candidates under edits/. Tests:6initial renders; Top changes pixels but not wrist/qpos; candidate keeps wrist and selected initial layout; existing wrist render/save regression retains Top/initialstate; shell/AST syntax; HTTP info/render and browser open. No policy or physical robot tests.


### User base translation — 2026-11-05

User requested whole arm0.5cm to Top-view right in live simulator and Top browser editor. Applied worldY+0.005m to fixed base body (Top right approximately+Y), keeping baseX/Z, all local joints, cameras, blocks, motor gains/force limits and friction0.5 unchanged. Wrist world camera follows translated robot; local mount unchanged. Frozen scene/config and backups/verification under var/sim/base_right5mm_20261105/. Verified base/gripper/movingjaw world positions translate exactly[0,.005,0]; Top world pose and blocks remain identical. scene.build now supports finite3-vector robot_base_position_m (absent retains legacy CAD base). Canonical and Top editor starting config receive base position only; no unrelated camera adoption. Fresh builder verification passed.

Reopened865Task2async/latest50/threshold0.2/120ms viewer paused and Top8878 server with new scene; all6frame0 reference layouts retained. Existing wrist8877 tool not restarted. Top browser reopened; unsaved browser controls remain client-side in existing tab and are resubmitted on next interaction, newly opened tab starts baseline. Default contact box/motor geometry unchanged; support mount-clearance region retained.
