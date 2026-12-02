# Leader arm tools (left, right or both)

These tools share this repository and its root `.venv` with the Hexfellow controller,
simulator and robot assets. Run the commands below from the repository root. They do
not depend on a particular username, absolute checkout path or previous run output.

The leader arm's model is done by [Reno Zhao](https://github.com/RenoZhao19/Hexfellow-Teleop-Leader-Arm-Design.git).
## Installation

Follow the main README to install the simulation environment and native extension,
then add the leader dependencies:

```bash
uv pip install --python .venv/bin/python --no-build-isolation -e '.[sim,dev,leader]'
```

The `leader` extra includes dynamixel-sdk 4.1.0 and pyserial 3.5. An existing working
environment does not need to be recreated. The launcher uses `mjpython` for GUI
commands on macOS and Python on Linux.

## Usage

The left arm uses XM430-W210 motors for IDs 1–2 and XC330-T288 motors for IDs 3–7,
at 1 Mbps with Protocol 2.0. The default port is `/dev/cu.usbserial-FTAAMPJG`;
use `--port` to select the device on another computer.

DYNAMIXEL Wizard 2 owns hardware health checks. Disconnect Wizard before opening the
port with a reader or viewer, and run only one serial client at a time. Leader
communication uses only PING, READ and SYNC_READ; it does not change motor settings
or command motor motion.

```bash
# Read raw counts without a GUI or a saved calibration.
# bash scripts/leader.sh preview --read --seconds 10
# Optional stationary raw capture; this does not update the mapping.
# bash scripts/leader.sh preview --read --seconds 5 --capture left_reference.json
# Display live pose, raw counts, relative changes and mapped joint angles.
bash scripts/leader.sh preview --live
# Capture a software reference and continue in the same live viewer.
bash scripts/leader.sh preview --live --reset
# Follow the mapped joint angles in the dynamics simulator.
bash scripts/leader.sh simulate --live
```

Run one serial client at a time. In a live preview, press **R** with the viewer
focused to reset the reference without closing the window. `--reset` starts the
same operation on launch. Place the arm in the intended hanging pose and hold it
steady: the operation allows three seconds to prepare and five seconds to capture.
It checks the final approximately one second for a stationary reference. If that
window is unstable, the old reference remains active; press R to retry. Closing
the viewer before capture completes cancels the pending reset.

A successful reset backs up the mapping, preserves previous references and updates
the preview immediately. It assigns the current physical pose to the existing
model reference angles `[90,90,90,0,0,0,0]` degrees, retaining direction signs
`[+1,+1,-1,+1,-1,-1,+1]`. It does not move the arm or change motor registers.
Preview and simulation share the saved mapping; restart an already running
simulation to load the new reference. Check pose alignment visually after resetting.

### Right arm and two-arm following

Each arm has its own mapping and reference in `configs/local/leader_arm/`
(`left_mapping_draft.json`, `right_mapping_draft.json`). The right arm uses servo IDs
11–17 for J1–J7 (IDs 8 and 18 are the grip triggers and are not read). Both arms can
share one U2D2 bus; if the right arm has its own U2D2, pass `--right-port`.

```bash
# 1. Right arm only: check every joint direction, then capture its reference.
bash scripts/leader.sh preview --side right --live --reset
# 2. Follow both arms in the dynamics simulator (position mode, as for the left).
bash scripts/leader.sh simulate --live --arms both --leader-mode position
# Offline check without a serial port: both J4s bend 15 degrees and return.
bash scripts/leader.sh simulate --demo --headless --arms both --leader-mode position
```

The right reference pose is the mirror image of the left one:
`[-90,90,-90,0,0,0,0]` degrees. In the Hexfellow URDF, right joint angles
`(-,+,-,+,-,+,-) × left` give the exact mirror image of a left configuration;
`test_bimanual.py` checks this with forward kinematics. The example right signs
`[+1,-1,-1,-1,-1,+1,+1]` are **derived, not measured**: they assume each right servo
is the CAD's rotated (not mirrored) copy of the left one. Before following, move one
right joint at a time in the preview and confirm that the model moves the same way. If
a joint moves backwards, flip its sign in `right_mapping_draft.json` and restart.

With `--arms both`, the start-pose gate requires all 14 joints within ±5° of their
references at the same time. The terminal lists the joints still outside the window
as `LJ4 +12`, `RJ2 -7` and so on. Position gains from `position_gains.yaml` and
`--no-gravity-compensation` apply to each followed arm. The arm that is not followed
stays at its startup pose, as the right arm does in a left-only session.

### Physical left-arm reference example

![Physical left leader arm in its hanging reference pose](docs/left_reference_pose.png)

The photo above was supplied with the second reference capture (`left_reference_02`)
on November 27, 2026. It illustrates the intended hanging pose: the upper arm and
forearm hang downward, with the wrist and end bracket aligned as shown. Support
the shoulder/base in its intended orientation and hold the arm stationary during
capture. This is a visual pose example, not a precise angle measurement or a set
of encoder values to copy to another assembly.

"Zeroing" means recording this physical pose as the software reference. Its model
coordinates are `[90,90,90,0,0,0,0]` degrees, not seven zero angles. Encoder reference
counts depend on the assembly and must be captured locally.

`preview` displays the seven joint angles directly in a kinematic model. By default,
it builds a temporary model from repository assets. Live preview automatically
records raw samples under `runs/leader_arm/`; `--log path/to/new.jsonl` selects a
new log file. The terminal shows raw `counts`, `delta_deg` relative to the first
sample, and mapped `q_deg`. Only `q_deg` uses the saved reference and direction
signs. `--read --help` lists the terminal reader's rate, duration, log and capture
options. The old `read` and `reset` commands remain available for compatibility.

`simulate` drives MuJoCo through the MIT servo. Choose the reference source at launch:

```bash
bash scripts/leader.sh simulate --live --leader-mode qp
bash scripts/leader.sh simulate --live --leader-mode position
```

Live simulation starts in ALIGN LEADER. Move the physical leader until all seven
mapped angles are within 5 degrees of the saved starting pose for 0.3 seconds.
The viewer and terminal show signed offsets from that pose. Following starts
automatically. Space pauses and Enter resumes; Enter cannot skip startup alignment.

The default `qp` mode generates constrained joint references. In `position`
mode, the latest mapped left-arm angles become the MIT position targets on
the next control tick and stay there until the next sample. Desired velocities
are zero and gravity compensation uses measured joint positions by default.
Pass `--no-gravity-compensation` with `--leader-mode position` to set the
left arm's MIT feedforward torque to zero during tracking and HOLD.
The right arm and lift continue to support their weight. Both modes
keep the right arm and lift at their startup targets and hold the base stationary.
Edit `leader_tools/position_gains.yaml` to tune left-arm MIT gains in position
mode, then restart. Each entry names a joint (J1–J7) and sets kp, kd, or both.
Omitted values come from the motion profile. Use `--position-gains PATH` to
try a separate file. The resolved gains are saved in `backend_metadata.json`.

The QP left-arm reference tracking gain defaults to 4 s⁻¹. To compare the previous
response, run `bash scripts/leader.sh simulate --live --leader-joint-gain 1`.
The gain applies to J1–J7 position error inside the constrained controller.
Leader targets default to 100 Hz in `position` mode and 20 Hz in `qp` mode.
Use `--leader-hz 20` or `--leader-hz 100` to compare the two rates in the same mode.
Each run saves the gain as
`interface.control.leader_joint_gain_s_inv` in `launch_config.yaml`.

The window and terminal display each joint's target angle minus its measured angle.
Press Space for HOLD, Enter to resume, or Q to quit. In position mode, HOLD
or input expiry latches the measured left-arm angles. Left position targets
can step between samples, so QP reference velocity, acceleration, and jerk
limits do not shape these steps. The actuator still checks joint range, measured
speed, feedback freshness and feedforward effort. In position mode MuJoCo caps
the mirrored arm's total output torque at the joint limit on each physics
step, so the follower can lag during fast movements. The right arm and QP
mode retain predicted-effort checks. The selected simulation profile disables QP
self-collision avoidance. The run's `invocation.json` records the selected mode.

### Recording NEXT training data

Add `--record-next` to any `simulate` run to log free-motion samples for
[FACTR 2 NEXT](https://github.com/philiphan0109/factr2_next):

```bash
uv pip install --python .venv/bin/python -e '.[next]'     # h5py, once
bash scripts/leader.sh simulate --live --leader-mode position --record-next
.venv/bin/python -m hexfellow_deploy.next_export runs/leader_arm/sim_left_* -o data/free_motion.h5 --arms left
```

The backend writes `next_samples.f64` and `next_samples.json` in the run directory:
one row per feedback sample (about 250 Hz) with measured q, q̇ and joint torque for
both arms, plus the MIT command (position, velocity, feedforward, kp, kd) that was
active when the sample was read. In simulation the torque is MuJoCo's arm actuator
force; on hardware it is the SDK motor-status `eff`, mapped to model joint order and
sign. Recording is off by default and never feeds back into control; other launchers
enable it with `--set interface.backend.record_next=true`.

`next_export` resamples to 100 Hz by holding the latest sample at each tick, splits
episodes at feedback gaps over 25 ms or samples without torque, and writes the
factr2_next H5 layout (`ep_0000/left_joint_pos/data`, `.../timestamps`, ...). It prints
the per-joint range and peak speed of each episode so coverage can be checked, and the
`train.yaml` data section to use (`arm_mode: both`, `arms: [left]`). For a usable model,
FACTR 2 collects about 10 minutes: each joint across its range, then multi-joint
motion, both slow and fast.

"Active" means the latest command handed to the driver before the sample was read,
as factr2_next's own recorder pairs each observation with the latest command. In
simulation a sample can land between that hand-off and the next physics step; in a
12 s test this affected 1 of 3004 rows.

## Configuration and Git

- `leader_tools/examples/`: tracked example configurations. Encoder reference counts
  are placeholders and must not be used directly with a physical arm.
- `configs/local/leader_arm/`: calibration, captured reference counts and backups for
  the current arm; excluded by the root `.gitignore`.
- `runs/leader_arm/`: acquisition and simulation logs; excluded from Git.
- `.venv/`, caches and compiled artifacts: not committed.

On first use, the tools create local configuration from the examples. After a fresh
clone, run `preview --live --reset` before using a physical leader; a new assembly also requires
verification of joint directions. Existing calibration on this computer was preserved
during repository consolidation, so relocation alone does not require recalibration.

To intentionally share a calibration, save it in a designated tracked directory and
select it with `--mapping path/to/mapping.json`. Include the file named by
`reference_file` as well as the mapping itself.

Angles are computed as:

```text
q_ref + sign * (unwrapped_counts - reference_counts) * 2π / 4096
```

At startup, the mapping selects the equivalent encoder turn nearest the saved
reference, then continuously unwraps successive samples. Start within 180 degrees
of the reference on each axis; physical motion between consecutive samples must
also be less than 180 degrees. The mapping does not automatically zero an arbitrary
starting pose, and logs retain the raw encoder counts. The 90-degree J3 reference
is a model-coordinate offset, not a motor fault or an additional physical rotation.

## Offline validation

```bash
bash scripts/leader.sh test -v
bash scripts/leader.sh preview --headless
bash scripts/leader.sh simulate --demo --headless
bash scripts/leader.sh simulate --demo
```

None of these commands opens the serial port. `--demo` runs a small J4 bend-and-return
trajectory over 20 seconds. To replay a raw reader log:

```bash
bash scripts/leader.sh simulate --replay path/to/reader.jsonl
```

The controller accepts `joint_target` requests only when `leader_joint_control` is
explicitly enabled and the backend is simulation. Requests have a lease of at most
250 ms; expired input transitions to HOLD. This input path does not authorize
physical Hexfellow execution.

Mechanical design:
[Hexfellow Teleop Leader Arm Design](https://github.com/RenoZhao19/Hexfellow-Teleop-Leader-Arm-Design).
The 65% geometric scale does not apply to joint angles.
