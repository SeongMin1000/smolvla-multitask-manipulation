# Five-block slot / stack conversion pilot

Synthetic scripted demonstrations in the custom Panda simulation; no learned policy.

- 3 successful full episodes, 6520 frames at 20 Hz.
- Fixed red, yellow, wood, green, blue order. Failed attempts are excluded.
- camera1: external agentview; camera2: wrist; upright RGB, no extra flip.
- State8: end-effector xyz (metres), axis-angle (radians), two gripper joints (metres).
- Action7: normalized relative OSC pose6 plus gripper (+1 close, -1 open).
- Replay with the same Panda OSC controller and 20 Hz environment. These are not SO-101 joint commands.
- Final 5-second stability-check suffix is omitted; placement and retreat are retained.
- H264 CRF0 YUV444: RGB/YUV conversion may round pixel values. Original HDF5 is retained.
- 75 mm heuristic center spacing disabled only for this pilot; footprint checks remain enabled.
- No train/validation split; this small dataset is a format smoke test.
- See conversion_manifest.json for per-episode provenance and scene configuration.
- Conversion checks are complete only when conversion_verification.json reports passed.
