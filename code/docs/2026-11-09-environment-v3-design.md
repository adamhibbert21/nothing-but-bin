# Environment v3 design: office, five-joint arm, chair swivel, AC wind

Agreed with Adam on 2026-11-09. The proposal (`../../proposal/main_proposal.tex`, Sections 3.1 and 3.2) is the public version of this design. Items marked **[Claude's call]** were not decided by Adam and can be changed.

## Intent

Environment v3 turns the planar prototype into the environment the experiments will run on. The arm should be closer to a real human arm, because the open research question asks whether human-like throwing emerges (H2, shoulder-to-wrist sequencing). The agent has to aim at bins off to the side, and an air conditioner's crosswind tests whether it learns to aim into the wind (H3). Adam will make the final video from this scene, so it also has to look like an office on camera.

## Goals, non-goals, anti-goals

- **Goals:**
  - a five-joint human-like arm and a chair swivel, both with the existing muscle-like actuation;
  - bins at a distance and an angle;
  - an AC crosswind with a switch for whether the agent senses it;
  - a believable small-office scene;
  - the v2 planar arm still available as a setting.
- **Non-goals:** a trunk that rotates on its own; forearm twist; side-to-side wrist bending; finger joints; a deformable or tumbling paper ball; rim bounces; a learned or turbulent wind field.
- **Anti-goals:**
  - breaking reproducibility of the v2 results (the planar setting must still reproduce them);
  - an arm that can pass through the body or desk;
  - visual detail that changes the physics (visual geoms must have no mass and no contacts);
  - an observation size that differs between the wind-observed and wind-hidden conditions, which would make the two conditions use different networks.

## Constraints

- Python 3.12, MuJoCo, Gymnasium, Stable-Baselines3; CPU only. The existing `Final Project/prototype` package, tests and `.venv` are kept.
- Control at 50 Hz with 75 steps per episode. The release mechanics, flight simulation, goal format `(x, y, landed)`, sparse and shaped rewards and HER compatibility are unchanged.
- The existing 36 tests must still pass with the planar setting.
- Week 1 ends 2026-11-15. The feasibility checks have to finish this week.

## Decided by Adam

- **Room:** a small private office, about 3.5 × 4 m. The person sits in a swivel chair at a desk, and the bin is on the far side, 1.0–2.5 m away at up to ±45° from straight ahead. An AC unit sits in a window on the side wall, halfway between chair and bin, blowing across the throw.
- **Arm look:** like a real human arm (sleeve, rounded shoulder and elbow, a hand with fingers curled around the paper).
- **Arm joints (5):** shoulder flexion/extension (forward/back), shoulder abduction (out to the side), shoulder internal/external rotation (twist), elbow flexion, wrist flexion/extension. The chair swivel is a sixth control, and release is the seventh action.
- **Actuation:** every joint, the chair included, uses the v2 model: a 40 ms first-order activation filter, then torque scaled by the Hill torque-velocity curve.
- **Joint count is a setting:** the v2 three-joint planar arm stays available as a fallback.
- **Collisions** between the arm and the torso, desk and chair are simulated.
- **Wind:** a steady crosswind with random strength each episode, planned maximum levels of 0, 0.75 and 1.5 m/s. A switch sets whether the agent observes it: observed is the main condition, hidden is the comparison.
- **Checks this week:** every bin and wind combination is reachable, and a short SAC run starts learning on the five-joint arm.
- **Wind direction (decided 2026-11-09):** the wind blows one way only, away from the window, with `w_y` drawn from `U[0, w_max]`, since a real AC cannot blow backwards. The proposal has been updated to match.

## Claude's calls

- **Body frame:** the chair, torso, head and arm hang from one vertical hinge (the swivel) at the chair's centre, so turning the chair turns everything above the seat. Goals are measured from the swivel axis. The right shoulder is about 0.18 m to the side of the torso's centre line.
- **Chair swivel:** it turns slowly because it carries the whole upper body. The rotational inertia comes from the attached bodies (around 1 kg m², an estimate), with an estimated torque limit of about 20 N m, about what feet pushing on the floor can give, plus damping. It has a joint range of ±90°.
- **Joint ranges and limits:** estimates from typical adult ranges of motion, all to be calibrated with cited values in week 2. These are starting values for the builder to tune for feasibility:
  - shoulder flexion −60° to 180°;
  - abduction 0° to 150°;
  - rotation −90° to 70°;
  - elbow 0° to 145°;
  - wrist −70° to 80°.
- **Torque limits (estimates):** shoulder flexion 30, abduction 25, rotation 15, elbow 20 and wrist 6 N m. Each joint also gets a Hill maximum speed `v_max` (estimates).
- **Wind and drag:** drag uses the paper's velocity relative to the air, `v − w`, as in proposal Eq. (4). The wind acts only during flight, not on the held paper.
- **Fixed observation size:** the observation always has a wind slot. When wind is hidden, that slot is 0.
- **Observation layout for the five-joint arm:**
  - six joint angles, normalised by π;
  - six joint speeds, scaled;
  - hand position (3) and velocity (3, scaled);
  - six activations;
  - time left;
  - wind `w_y`.

  That is 26 values. The planar setting keeps its v2 layout (14 values) plus the wind slot.
- **Collision handling:** contacts are on for arm geoms against the torso, head, desk and chair. Adjacent arm links do not collide with each other, and the paper and all visual geoms have no contacts. A collision does not end the episode; the arm is just physically stopped.
- **Visual-only geoms:** sleeve, hand, fingers, walls, window, AC box and so on, all massless and without contacts (MuJoCo `contype=0 conaffinity=0`, `group` set for rendering). Physics geoms keep their current masses until week-2 calibration.
- **Camera:** a fixed camera that frames chair, AC and bin for the video. The existing render camera stays available.
- **Settings:** new `EnvConfig` fields, for example:
  - `arm` (`"planar3"` | `"human5"`, default `"human5"`);
  - `bin_angle_max` (degrees, default 45; 0 gives the v2 straight-ahead bins);
  - `wind_max` (m/s);
  - `observe_wind` (bool).

  The planar setting with `bin_angle_max=0` and `wind_max=0` must reproduce v2 behaviour exactly.
- **Scene files:** one MJCF file per arm, or one file with the arm included from a sub-file. This is left to the builder, as long as both arms share the office scene.

## Feasibility checks (this week)

1. **Reachability:** open-loop CMA-ES (extended from `scripts/check_feasibility.py`) hits bins at the corners of the goal range: distances 1.0 and 2.5 m, angles 0° and ±45°, and wind 0 and 1.5 m/s.
2. **Random policy:** report the random policy's success rate and release-speed spread on the five-joint arm.
3. **Short SAC + HER run:** 3 seeds of `scripts/train_smoke.py` on the five-joint arm with the shaped reward and full bin and wind ranges. The check passes if success rises above zero.
4. **Report** results in the prototype README, next to v1 and v2.

If reachability fails, raise the torque or joint-speed estimates and record why, as was done for v2. If SAC does not learn at all, report that before the week-2 work, because it decides whether the experiments fall back to the planar arm.

## Tests to add

- Changing the swivel angle rotates the hand's position about the vertical axis.
- An arm commanded into the torso or desk does not pass through it.
- Goals cover the full distance and angle range, and differ across seeds.
- Drag with wind: a paper released with zero velocity in wind drifts in the wind's direction; with `wind_max=0` the flight matches v2.
- The observation size is the same with wind observed or hidden, and the wind slot is 0 when hidden.
- The planar setting, with zero bin angle and no wind, reproduces v2 episodes exactly.
- Visual geoms add no mass: the total body mass is the same with and without them.
- The Gymnasium environment checker passes for both arms.

## Left to the builder

- Exact MJCF structure, geom shapes and colours.
- Exact observation scaling constants.
- How the visual hand curls around the paper.
- Camera placement for the video.
- Code organisation inside `paper_throw/`.
