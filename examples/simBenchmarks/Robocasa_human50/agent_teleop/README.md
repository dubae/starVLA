# Agent teleoperation for RoboCasa Human-50 (`exp/robocasa_agent`)

Question: trained on the same scenes, does a policy learn better from **human teleoperation**
or from **agent teleoperation** (LLM-written scripted controllers)? Everything except the
action trajectory is held fixed: per Human-50 demo `demo_k` we restore its exact scene and
let an agent policy produce new actions; the agent dataset keeps the demo name `demo_k`.

What is identical to Human-50: task, kitchen layout/style, fixtures, objects and their
initial poses, initial robot state, randomized camera poses, generative textures, language
instruction, robot, controller, action space, 128x128 3-camera rendering, 50 demos per task.
What differs: the action trajectory (and therefore the visited states/images and length).

PoC scope: the 16 non-pick-and-place tasks (`scene.POC_TASKS`).

## Pipeline

1. `match_textures.py`: recover each demo's generative-texture index (not stored in the HDF5)
   by matching the first frame; restored first frames match the stored ones to < 0.2/255 mean error.
2. `policies/<Task>.py`: agent-written policy, `run(api)` (see `api.py`).
3. `collect.py --dev`: iterate on the policy without rendering; `collect.py`: record the HDF5.
4. `convert_human50_to_lerobot.py --raw-root <AGENT50_RAW>`: same LeRobot conversion as human.

## Rules for task policies

- Move the robot **only** through `api.step()` / `api.move_to()` / `api.gripper()` / ... .
  Never write sim state (`set_state`, `qpos`, `set_door_state`, teleporting, changing model
  parameters such as friction or joint limits). The recorded actions must physically produce
  the trajectory.
- Reading privileged state is allowed (fixture joint angles, handle/button/knob site or geom
  positions, object poses, `env._check_success()`), as a human teleoperator can see the scene.
- Never read the human demos' actions or states beyond what `api.demo` exposes (scene only).
- One policy per task that works on every scene: derive targets from the state, no per-demo
  constants. `api.rng` may add variation across retries.
- Arm + gripper only (base motion 0, control mode -1, gripper +-1), like the human demos.
  Stay within the task horizon; avoid pointless oscillation. After success `collect.py`
  idles 10 steps automatically.
- Target: >= 48/50 scenes succeed in `--dev` with `--attempts 3`.
