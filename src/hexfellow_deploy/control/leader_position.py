"""Absolute joint-position mirroring for the simulated left arm."""
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from ..robot.joints import JOINTS, LEFT, RIGHT
from ..robotics.control.mit_command import MitCommand


def left_position_servo(servo, overrides):
    if not isinstance(overrides, Mapping):
        raise ValueError('Position gains must map left joint names J1..J7 to kp or kd')
    gains = dict(kp=list(servo.kp), kd=list(servo.kd))
    left_indices = {f'J{i+1}': i for i in range(len(LEFT))}
    for joint, settings in overrides.items():
        if joint not in left_indices or not isinstance(settings, Mapping) or not settings:
            raise ValueError(f'Invalid left joint gain entry: {joint}')
        for name, value in settings.items():
            if name not in gains or isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'Invalid MIT gain for {joint}: {name}={value}')
            gains[name][left_indices[joint]] = value
    return replace(servo, **gains)


class SimLeaderPosition:
    def __init__(self, ik, *, kp, kd, left_gravity_compensation=True):
        self.ik = ik
        self.left_gravity_compensation = left_gravity_compensation
        self.kp, self.kd = kp, kd
        self.hold_positions = dict(ik.joint_hold_reference)
        self.was_tracking = False
        self.arm_indices = [ik.indices[n] for n in LEFT + RIGHT]

    def tick(self, measured):
        ik = self.ik
        now = ik.control_clock()
        if ik.joint_deadline is not None and now >= ik.joint_deadline:
            ik.hold()
        tracking = ik.joint_targets is not None
        if self.was_tracking and not tracking:
            # Capture once on HOLD or lease expiry. Reusing the last leader
            # target here would keep driving toward it after the operator stops.
            for name in LEFT:
                self.hold_positions[name] = measured['joint_positions'][name]
        self.was_tracking = tracking
        positions = dict(ik.joint_targets if tracking else self.hold_positions)
        gravity = ik.core.gravity_model.evaluate(ik.vector(measured['joint_positions']))
        torque_ff = gravity[self.arm_indices]
        if not self.left_gravity_compensation:
            torque_ff[:len(LEFT)] = 0.
        mit = MitCommand(LEFT + RIGHT, [positions[n] for n in LEFT + RIGHT],
                         np.zeros(len(LEFT + RIGHT)), torque_ff, self.kp, self.kd, now)
        command = dict(joint_positions=positions, base_velocity_body=[0., 0., 0.],
                       gripper_open=dict(left=None, right=None))
        status = 'TRACKING' if tracking else 'HOLD'
        if not tracking and max(abs(measured['joint_velocities'][n]) for n in LEFT) > .02:
            status = 'BRAKING'
        diagnostic = dict(mode='leader_position' if tracking else 'hold', ik_status=status, base_stopped=True)
        return command, diagnostic, mit, dict.fromkeys(JOINTS, 0.)
