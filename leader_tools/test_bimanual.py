"""Right arm and two-arm following. Run with the deployment Python environment; no serial port."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from arms import DEFAULT_IDS, RIGHT_MIRROR_SIGNS, ROBOT_JOINTS, parse_arms
from leader_sim_input import TargetMapper, reader_groups
from paths import HERE, ROOT as DEPLOY
from preview_leader import load_mapping, positions
from read_leader import Reader, reference
from hexfellow_deploy.robot.joints import JOINTS, LEFT, RIGHT, LIFT, leader_arm_joints

EXAMPLES = HERE/'examples'


def both_arm_sample(t=0., right_offset=0):
    motors = [dict(id=i, position=2048) for i in DEFAULT_IDS['left']]
    motors += [dict(id=i, position=1000+right_offset+i) for i in DEFAULT_IDS['right']]
    motors += [dict(id=8, position=7), dict(id=18, position=9)]  # grip triggers are ignored
    return dict(monotonic_s=t, motors=motors)


class ArmSelectionTests(unittest.TestCase):
    def test_parse_arms_orders_sides_and_rejects_unknown(self):
        self.assertEqual(parse_arms('both'), ('left', 'right'))
        self.assertEqual(parse_arms(['right', 'left']), ('left', 'right'))
        self.assertEqual(parse_arms('right'), ('right',))
        for invalid in ('middle', [], ['left', 'left'], ['left', 'up']):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                parse_arms(invalid)
        self.assertEqual(leader_arm_joints(('right', 'left')), LEFT+RIGHT)
        with self.assertRaises(ValueError):
            leader_arm_joints(())

    def test_shared_bus_needs_distinct_ids_but_separate_ports_do_not(self):
        ids = dict(left=DEFAULT_IDS['left'], right=DEFAULT_IDS['right'])
        groups = reader_groups(('left', 'right'), dict(left='/a', right='/a'), ids)
        self.assertEqual(groups, {'/a': ['left', 'right']})
        clash = dict(left=DEFAULT_IDS['left'], right=DEFAULT_IDS['left'])
        with self.assertRaisesRegex(ValueError, 'share servo IDs'):
            reader_groups(('left', 'right'), dict(left='/a', right='/a'), clash)
        self.assertEqual(len(reader_groups(('left', 'right'), dict(left='/a', right='/b'), clash)), 2)


class RightMappingTests(unittest.TestCase):
    def test_right_example_is_the_left_reference_mirrored(self):
        left, _ = load_mapping(EXAMPLES/'left_mapping_draft.json', 'left')
        right, baseline = load_mapping(EXAMPLES/'right_mapping_draft.json', 'right')
        self.assertEqual(right['ids'], list(range(11, 18)))
        self.assertEqual(right['reference_joint_deg'],
                         [s*q for s, q in zip(RIGHT_MIRROR_SIGNS, left['reference_joint_deg'])])
        self.assertEqual(right['signs'], [-s*l for s, l in zip(RIGHT_MIRROR_SIGNS, left['signs'])])
        self.assertEqual(len(baseline), 7)
        with self.assertRaisesRegex(ValueError, 'Expected a left'):
            load_mapping(EXAMPLES/'right_mapping_draft.json', 'left')

    def test_mirror_signs_reproduce_the_reflected_arm_in_the_urdf(self):
        from hexfellow_deploy.robot.kinematics import Kinematics
        from hexfellow_deploy.robot.assembly import load_assembly
        kin = Kinematics(DEPLOY/'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf',
                         load_assembly(DEPLOY/'configs/robot/maver_gp80.yaml'))
        rng = np.random.default_rng(3)
        for _ in range(5):
            q = rng.uniform(-.7, .7, 7)
            joints = dict.fromkeys(JOINTS, 0.)
            joints[LIFT] = .3
            joints.update(zip(LEFT, q))
            joints.update(zip(RIGHT, np.array(RIGHT_MIRROR_SIGNS)*q))
            kin.update(joints)
            tcp = kin.packet()['tcp_poses']
            np.testing.assert_allclose(np.array(tcp['left']['position_m'])*[1, -1, 1],
                                       tcp['right']['position_m'], atol=1e-9)

    def test_positions_selects_one_arm_from_a_shared_bus_sample(self):
        row = both_arm_sample()
        self.assertEqual(positions(row, DEFAULT_IDS['right']), [1000+i for i in range(11, 18)])
        self.assertEqual(positions(row), [2048]*7)
        row['motors'].append(dict(id=12, position=0))
        with self.assertRaises(ValueError):
            positions(row, DEFAULT_IDS['right'])
        with self.assertRaises(ValueError):
            positions(dict(motors=row['motors'][:7]), DEFAULT_IDS['right'])

    def test_right_capture_uses_right_ids_even_on_a_shared_bus(self):
        window = [both_arm_sample(i/10) for i in range(10)]
        data = reference(window, [], 'right', DEFAULT_IDS['right'])
        self.assertEqual(data['side'], 'right')
        self.assertEqual(data['ids'], list(range(11, 18)))
        self.assertEqual(data['reference_counts'], [1000+i for i in range(11, 18)])
        window[-1]['motors'][9]['position'] += 13
        with self.assertRaisesRegex(RuntimeError, 'ID 13'):
            reference(window, [], 'right', DEFAULT_IDS['right'])

    def test_reader_reads_any_id_set(self):
        with patch('dynamixel_sdk.PortHandler'), patch('dynamixel_sdk.GroupSyncRead'):
            reader = Reader('/unused', 1000000, positions_only=True, ids=[*range(1, 8), *range(11, 18)])
        reader.group.txRxPacket.return_value = 0
        reader.group.getData.return_value = 5
        self.assertEqual([r['id'] for r in reader.sample()['motors']], [*range(1, 8), *range(11, 18)])
        for invalid in ([], [1, 1], [300]):
            with self.subTest(ids=invalid), self.assertRaises(ValueError):
                Reader('/unused', 1000000, ids=invalid)

    def test_install_reference_names_file_by_side_and_checks_ids(self):
        from reset_leader_reference import install_reference
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ('right_mapping_draft.json', 'right_reference_example.json'):
                (folder/name).write_text((EXAMPLES/name).read_text())
            captured = reference([both_arm_sample(i/10) for i in range(10)], [], 'right', DEFAULT_IDS['right'])
            ref_path, _ = install_reference(folder/'right_mapping_draft.json', captured, 'stamp')
            self.assertEqual(ref_path.name, 'right_reference_stamp.json')
            config, baseline = load_mapping(folder/'right_mapping_draft.json', 'right')
            self.assertEqual(config['reference_status'], 'captured')
            self.assertEqual(baseline, [1000+i for i in range(11, 18)])
            wrong = dict(captured, ids=list(DEFAULT_IDS['left']))
            with self.assertRaisesRegex(ValueError, 'servo IDs'):
                install_reference(folder/'right_mapping_draft.json', wrong, 'stamp2')


class TwoArmTargetTests(unittest.TestCase):
    def setUp(self):
        self.metadata = dict(robot=dict(urdf=str(DEPLOY/'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf'),
                                       assembly=str(DEPLOY/'configs/robot/maver_gp80.yaml')))
        self.measured = dict(joint_positions=dict.fromkeys(JOINTS, 0.), gripper_state=dict(left='open', right='open'))
        self.measured['joint_positions'][LIFT] = .3
        self.measured['joint_positions'].update(zip(LEFT, np.deg2rad([90, 90, 90, 0, 0, 0, 0])))
        self.measured['joint_positions'].update(zip(RIGHT, np.deg2rad([-90, 90, -90, 0, 0, 0, 0])))

    def test_both_markers_follow_their_leaders_and_mirror_each_other(self):
        mapper = TargetMapper(self.metadata, self.measured, ('left', 'right'))
        bent = dict(left=[90, 90, 90, 30, 0, 0, 0], right=[-90, 90, -90, 30, 0, 0, 0])
        action = mapper.action(bent, self.measured)
        start = mapper.action(dict(left=[90, 90, 90, 0, 0, 0, 0], right=[-90, 90, -90, 0, 0, 0, 0]), self.measured)
        for side in ('left', 'right'):
            self.assertGreater(np.linalg.norm(np.subtract(action[side]['position_m'], start[side]['position_m'])), .05)
        np.testing.assert_allclose(np.array(action['left']['position_m'])*[1, -1, 1],
                                   action['right']['position_m'], atol=1e-9)

    def test_right_only_keeps_left_marker_fixed(self):
        mapper = TargetMapper(self.metadata, self.measured, ('right',))
        first = mapper.action(dict(right=[-90, 90, -90, 0, 0, 0, 0]), self.measured)
        moved = mapper.action(dict(right=[-90, 90, -90, 30, 0, 0, 0]), self.measured)
        self.assertEqual(first['left'], moved['left'])
        self.assertNotEqual(first['right'], moved['right'])


class TwoArmControlTests(unittest.TestCase):
    def make_adapter(self):
        from hexfellow_deploy.control.umi_ik import UMIPinkIK
        adapter = UMIPinkIK.__new__(UMIPinkIK)
        adapter.indices = {n: i for i, n in enumerate(JOINTS)}
        adapter.control_clock = lambda: 10.
        adapter.core = SimpleNamespace(model=SimpleNamespace(
            nv=15, lowerPositionLimit=np.full(15, -10.), upperPositionLimit=np.full(15, 10.)),
            request_stop=Mock())
        adapter.initialized = True
        adapter.joint_hold_reference = dict.fromkeys(JOINTS, .2)
        return adapter

    def test_qp_gain_scales_both_leader_arms_but_not_the_lift(self):
        adapter = self.make_adapter()
        adapter.configure_leader_gain(4., ('left', 'right'))
        for name, index in adapter.indices.items():
            self.assertEqual(adapter.leader_posture_gains[index], 1. if name == LIFT else 4.)

    def test_two_arm_target_requires_both_arms_and_anchors_the_lift(self):
        from hexfellow_deploy.control.executor import PoseExecutor
        import hexfellow_deploy.control.executor as module
        executor = PoseExecutor.__new__(PoseExecutor)
        executor.ik = self.make_adapter()
        executor.startup = executor.manual_base_command = None
        values = {n: .01*i for i, n in enumerate(LEFT+RIGHT)}
        with patch.object(module, 'validate_sensor_packet'):
            executor.submit_leader_joints(values, {}, expires_s=10.2, arms=('left', 'right'))
            self.assertEqual({n: executor.ik.joint_targets[n] for n in LEFT+RIGHT}, values)
            self.assertEqual(executor.ik.joint_targets[LIFT], .2)
            with self.assertRaisesRegex(ValueError, 'left, right'):
                executor.submit_leader_joints({n: 0. for n in LEFT}, {}, expires_s=10.2, arms=('left', 'right'))

    def test_absolute_mode_holds_and_unloads_every_leader_arm(self):
        from hexfellow_deploy.control.leader_position import SimLeaderPosition
        adapter = self.make_adapter()
        adapter.core.gravity_model = Mock()
        adapter.core.gravity_model.evaluate.return_value = np.arange(15)*.01+.1
        kp, kd = np.full(14, 2.), np.ones(14)
        both = SimLeaderPosition(adapter, kp=kp, kd=kd, left_gravity_compensation=False, leader_arms=('left', 'right'))
        target = dict(adapter.joint_hold_reference)
        target.update(dict.fromkeys(LEFT+RIGHT, .3))
        adapter.track_joints(target, expires_s=10.2)
        measured = dict(joint_positions=dict.fromkeys(JOINTS, .21), joint_velocities=dict.fromkeys(JOINTS, 0.))
        np.testing.assert_array_equal(both.tick(measured)[2].torque_ff, np.zeros(14))
        right_only = SimLeaderPosition(adapter, kp=kp, kd=kd, left_gravity_compensation=False, leader_arms=('right',))
        ff = right_only.tick(measured)[2].torque_ff
        self.assertTrue(np.all(ff[:7] > 0) and np.all(ff[7:] == 0))
        adapter.control_clock = lambda: 10.21  # lease expired -> latch measured pose on both arms
        command = both.tick(measured)[0]
        self.assertTrue(all(command['joint_positions'][n] == .21 for n in LEFT+RIGHT))

    def test_gain_table_applies_to_the_same_joint_of_each_leader_arm(self):
        from hexfellow_deploy.control.leader_position import leader_position_servo, left_position_servo
        servo = SimpleNamespace(kp=[200.]*14, kd=[3.]*14)
        with patch('hexfellow_deploy.control.leader_position.replace', lambda s, **kw: SimpleNamespace(**kw)):
            both = leader_position_servo(servo, dict(J4=dict(kp=120)), ('left', 'right'))
            left = left_position_servo(servo, dict(J4=dict(kp=120)))
        self.assertEqual((both.kp[3], both.kp[10]), (120, 120))
        self.assertEqual((left.kp[3], left.kp[10]), (120, 200.))

    def test_absolute_mode_relaxes_continuity_only_on_leader_arms(self):
        from hexfellow_deploy.actuation import StreamContract
        self.assertEqual(StreamContract(.1, .1, sim_leader_position=True).checked_arm_joints.tolist(),
                         list(range(7, 14)))
        self.assertEqual(StreamContract(.1, .1, sim_leader_position=True,
                                        leader_arms=('left', 'right')).checked_arm_joints.tolist(), [])
        self.assertEqual(StreamContract(.1, .1, sim_leader_position=True,
                                        leader_arms=('right',)).checked_arm_joints.tolist(), list(range(7)))


if __name__ == '__main__':
    unittest.main()
