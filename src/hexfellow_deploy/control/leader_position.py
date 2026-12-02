"""Absolute joint-position mirroring for the simulated leader-driven arm(s)."""
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from ..robot.joints import JOINTS, LEFT, RIGHT, leader_arm_joints
from ..robotics.control.mit_command import MitCommand


def left_position_servo(servo, overrides):
    return leader_position_servo(servo, overrides, ('left',))


def leader_position_servo(servo, overrides, arms):
    """Apply J1..J7 gain overrides to the same joint of every leader-driven arm.

    The two leader arms mirror each other, so one table serves both.
    """
    if not isinstance(overrides, Mapping):
        raise ValueError('Position gains must map joint names J1..J7 to kp or kd')
    leader_arm_joints(arms)
    gains = dict(kp=list(servo.kp), kd=list(servo.kd))
    joint_indices = {f'J{i+1}': i for i in range(len(LEFT))}
    offsets = [0 if side == 'left' else len(LEFT) for side in arms]
    for joint, settings in overrides.items():
        if joint not in joint_indices or not isinstance(settings, Mapping) or not settings:
            raise ValueError(f'Invalid leader joint gain entry: {joint}')
        for name, value in settings.items():
            if name not in gains or isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'Invalid MIT gain for {joint}: {name}={value}')
            for offset in offsets:
                gains[name][offset+joint_indices[joint]] = value
    return replace(servo, **gains)


class SimLeaderPosition:
    def __init__(self, ik, *, kp, kd, left_gravity_compensation=True, leader_arms=('left',)):
        self.ik = ik
        # Historical name: the flag applies to every leader-driven arm.
        self.left_gravity_compensation = left_gravity_compensation
        self.leader_joints = leader_arm_joints(leader_arms)
        arm_order = LEFT + RIGHT
        self.leader_mask = np.array([n in self.leader_joints for n in arm_order])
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
            for name in self.leader_joints:
                self.hold_positions[name] = measured['joint_positions'][name]
        self.was_tracking = tracking
        positions = dict(ik.joint_targets if tracking else self.hold_positions)
        gravity = ik.core.gravity_model.evaluate(ik.vector(measured['joint_positions']))
        torque_ff = gravity[self.arm_indices]
        if not self.left_gravity_compensation:
            torque_ff[self.leader_mask] = 0.
        mit = MitCommand(LEFT + RIGHT, [positions[n] for n in LEFT + RIGHT],
                         np.zeros(len(LEFT + RIGHT)), torque_ff, self.kp, self.kd, now)
        command = dict(joint_positions=positions, base_velocity_body=[0., 0., 0.],
                       gripper_open=dict(left=None, right=None))
        status = 'TRACKING' if tracking else 'HOLD'
        if not tracking and max(abs(measured['joint_velocities'][n]) for n in self.leader_joints) > .02:
            status = 'BRAKING'
        diagnostic = dict(mode='leader_position' if tracking else 'hold', ik_status=status, base_stopped=True)
        return command, diagnostic, mit, dict.fromkeys(JOINTS, 0.)
