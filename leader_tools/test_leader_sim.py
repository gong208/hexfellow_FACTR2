"""Run with the deployment Python environment; no serial or physical endpoint."""
import copy
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from leader_sim_input import TargetMapper, LeaderSimInput, StartPoseGate
from hexfellow_deploy.robot.joints import JOINTS, LEFT, RIGHT, LIFT

from paths import ROOT as DEPLOY


class LeaderSimTests(unittest.TestCase):
    def setUp(self):
        self.metadata = dict(robot=dict(urdf=str(DEPLOY/'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf'),
                                       assembly=str(DEPLOY/'configs/robot/maver_gp80.yaml')))
        self.measured = dict(joint_positions=dict.fromkeys(JOINTS, 0.), gripper_state=dict(left='open', right='open'))
        self.measured['joint_positions'][LIFT] = .3
        self.measured['joint_positions'].update(zip(LEFT, np.deg2rad([90,90,90,0,0,0,0])))
        self.measured['joint_positions'].update(zip(RIGHT, np.deg2rad([-90,90,0,0,0,0,0])))
        self.mapper = TargetMapper(self.metadata, self.measured)

    def test_reference_matches_measured_fk_without_mutating_feedback(self):
        original = copy.deepcopy(self.measured)
        action = self.mapper.action([90,90,90,0,0,0,0], self.measured)
        errors = self.mapper.errors(action, self.measured)
        self.assertEqual(original, self.measured)
        self.assertLess(errors['left']['position_mm'], 1e-8)
        self.assertLess(errors['left']['rotation_deg'], 1e-8)
        self.assertIsNone(action['navigation'])

    def test_elbow_bends_forward_and_right_target_stays_fixed(self):
        original = self.mapper.action([90,90,90,0,0,0,0], self.measured)
        changed = copy.deepcopy(self.measured)
        changed['joint_positions'][RIGHT[3]] += .2
        target = self.mapper.action([90,90,90,15,0,0,0], changed)
        self.assertGreater(target['left']['position_m'][0]-original['left']['position_m'][0], .05)
        self.assertEqual(target['right'], original['right'])
        self.assertGreater(self.mapper.errors(target, changed)['right']['position_mm'], 1)

    def test_hardware_backend_rejected_before_any_initialization(self):
        with self.assertRaisesRegex(ValueError, 'simulation-only'):
            LeaderSimInput('test', None, None, None, None, None, None, '.', 'x', 'live', backend='hardware')


class StartPoseTests(unittest.TestCase):
    def test_requires_all_joints_and_continuous_unpaused_samples(self):
        pose = [90, 90, 90, 0, 0, 0, 0]
        gate = StartPoseGate(pose)
        for i in range(6):
            self.assertFalse(gate.check(pose, i * .05, False)[1])
        offsets, ready = gate.check([*pose[:-1], -5.1], .30, False)
        self.assertEqual(offsets[-1], -5.1)
        self.assertFalse(ready)
        self.assertFalse(gate.check(pose, .35, False)[1])
        self.assertFalse(gate.check(pose, .70, False)[1])
        for i in range(5):
            self.assertFalse(gate.check(pose, .75 + .05*i, False)[1])
        self.assertFalse(gate.check(pose, 1., True)[1])
        for i in range(6):
            self.assertFalse(gate.check(pose, 1.05 + .05*i, False)[1])
        self.assertTrue(gate.check(pose, 1.36, False)[1])

    def test_five_degree_boundary_is_inclusive_for_every_joint(self):
        gate = StartPoseGate([0.] * 7)
        angles = [5., -5., 5., -5., 5., -5., 5.]
        for i in range(8):
            _, ready = gate.check(angles, i * .05, False)
        self.assertTrue(ready)
        for joint in range(7):
            outside = angles.copy()
            outside[joint] *= 1.001
            self.assertFalse(gate.check(outside, .4, False)[1])


class JointCommandTests(unittest.TestCase):
    def make_adapter(self):
        from hexfellow_deploy.control.umi_ik import UMIPinkIK
        adapter = UMIPinkIK.__new__(UMIPinkIK)
        adapter.indices = {n:i for i,n in enumerate(JOINTS)}
        adapter.control_clock = lambda: 10.
        adapter.core = SimpleNamespace(model=SimpleNamespace(
            nv=15, lowerPositionLimit=np.full(15,-10.), upperPositionLimit=np.full(15,10.)),
            request_stop=Mock())
        adapter.initialized = True
        adapter.joint_hold_reference = dict.fromkeys(JOINTS,.2)
        return adapter

    def test_leader_gain_only_scales_left_reference_axes(self):
        adapter = self.make_adapter()
        adapter.configure_left_leader_gain(4.)
        for name, index in adapter.indices.items():
            self.assertEqual(adapter.leader_posture_gains[index], 4. if name in LEFT else 1.)
        for invalid in (0., -1., float('nan'), float('inf')):
            with self.subTest(gain=invalid), self.assertRaises(ValueError):
                adapter.configure_left_leader_gain(invalid)

    def test_joint_target_keeps_each_axis_and_rejects_expired_input(self):
        adapter = self.make_adapter()
        target = {n:.01*i for i,n in enumerate(JOINTS)}
        adapter.track_joints(target, expires_s=10.2)
        self.assertEqual(adapter.joint_targets,target)
        self.assertTrue(adapter.tracking_requested)
        with self.assertRaises(ValueError):
            adapter.track_joints(target,expires_s=9.9)
        with self.assertRaises(ValueError):
            adapter.track_joints(target,expires_s=11.)
        invalid=dict(target); invalid[LEFT[1]]=float('nan')
        with self.assertRaises(ValueError):
            adapter.track_joints(invalid,expires_s=10.2)
        adapter.hold()
        self.assertIsNone(adapter.joint_targets)
        adapter.core.request_stop.assert_called_once()

    def test_absolute_position_bypasses_solver_and_latches_hold_on_expiry(self):
        from hexfellow_deploy.control.leader_position import SimLeaderPosition
        adapter = self.make_adapter()
        adapter.core.gravity_model = Mock()
        adapter.core.gravity_model.evaluate.return_value = np.arange(15) * .01
        kp, kd = np.full(14, 2.), np.ones(14)
        mirror = SimLeaderPosition(adapter, kp=kp, kd=kd)
        target = dict(adapter.joint_hold_reference)
        target.update(dict.fromkeys(LEFT, .3))
        adapter.track_joints(target, expires_s=10.2)
        measured = dict(joint_positions=dict.fromkeys(JOINTS, .21), joint_velocities=dict.fromkeys(JOINTS, 0.))
        _, _, mit, velocity = mirror.tick(measured)
        expected_ff = adapter.core.gravity_model.evaluate.return_value[mirror.arm_indices]
        np.testing.assert_array_equal(mit.torque_ff, expected_ff)
        no_gravity = SimLeaderPosition(adapter, kp=kp, kd=kd, left_gravity_compensation=False)
        zero_ff = np.r_[np.zeros(len(LEFT)), expected_ff[len(LEFT):]]
        np.testing.assert_array_equal(no_gravity.tick(measured)[2].torque_ff, zero_ff)
        np.testing.assert_array_equal(mit.kp, kp)
        np.testing.assert_array_equal(mit.kd, kd)
        np.testing.assert_array_equal(mit.position, [target[n] for n in LEFT+RIGHT])
        np.testing.assert_array_equal(mit.velocity, np.zeros(14))
        self.assertFalse(any(velocity.values()))
        adapter.control_clock = lambda: 10.21
        command, diagnostic, _, _ = mirror.tick(measured)
        self.assertEqual(diagnostic['ik_status'], 'HOLD')
        np.testing.assert_array_equal(no_gravity.tick(measured)[2].torque_ff, zero_ff)
        self.assertEqual(command['joint_positions'][LEFT[0]], .21)
        measured['joint_positions'][LEFT[0]] = .22
        self.assertEqual(mirror.tick(measured)[0]['joint_positions'], command['joint_positions'])

    def test_left_command_anchors_other_axes_instead_of_measured_drift(self):
        from hexfellow_deploy.control.executor import PoseExecutor
        import hexfellow_deploy.control.executor as module
        from unittest.mock import patch
        executor=PoseExecutor.__new__(PoseExecutor)
        executor.ik=self.make_adapter()
        executor.startup=executor.manual_base_command=None
        values={n:.03*i for i,n in enumerate(LEFT)}
        with patch.object(module,'validate_sensor_packet'):
            executor.submit_left_joints(values,{},expires_s=10.2)
        self.assertEqual({n:executor.ik.joint_targets[n] for n in LEFT},values)
        self.assertTrue(all(executor.ik.joint_targets[n]==.2 for n in (*RIGHT,LIFT)))
        self.assertIsNone(executor.target)


if __name__ == '__main__':
    unittest.main()
