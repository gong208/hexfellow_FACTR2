"""Run with the deployment Python environment; no serial or physical endpoint."""
import copy
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from leader_sim_input import TargetMapper, LeaderSimInput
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


class JointCommandTests(unittest.TestCase):
    def make_adapter(self):
        from hexfellow_deploy.control.umi_ik import UMIPinkIK
        adapter = UMIPinkIK.__new__(UMIPinkIK)
        adapter.indices = {n:i for i,n in enumerate(JOINTS)}
        adapter.control_clock = lambda: 10.
        adapter.core = SimpleNamespace(model=SimpleNamespace(
            lowerPositionLimit=np.full(15,-10.), upperPositionLimit=np.full(15,10.)),
            request_stop=Mock())
        adapter.initialized = True
        adapter.joint_hold_reference = dict.fromkeys(JOINTS,.2)
        return adapter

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
