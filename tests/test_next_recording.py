"""NEXT free-motion recording: backend sample log, torque sources and H5 export."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hexfellow_deploy.workspace import activate

WORKSPACE = activate(Path(__file__).resolve().parents[1])
from hexfellow_deploy.next_log import ARM_DOF, ARM_JOINTS, NextSampleLog, active_command, load_samples
from hexfellow_deploy.robot.joints import JOINTS, LIFT


def measured(t, q, qd):
    return dict(timestamp_s=t,
                joint_positions={LIFT: .1, **dict(zip(ARM_JOINTS, q))},
                joint_velocities={LIFT: 0., **dict(zip(ARM_JOINTS, qd))},
                gripper_state=dict(left='open', right='open'))


def command(position, kp=100.):
    mit = SimpleNamespace(joint_names=ARM_JOINTS, position=np.asarray(position, float),
                          velocity=np.zeros(ARM_DOF), torque_ff=np.full(ARM_DOF, .5),
                          kp=np.full(ARM_DOF, kp), kd=np.full(ARM_DOF, 2.))
    return active_command(mit)


def test_log_skips_repeats_and_samples_before_the_first_command(tmp_path):
    log = NextSampleLog(tmp_path, backend='simulation')
    q, qd, tau = np.linspace(-1, 1, ARM_DOF), np.linspace(.1, .2, ARM_DOF), np.arange(ARM_DOF)*.1
    assert not log.record(measured(1., q, qd), tau, None, -1)
    assert log.record(measured(1.004, q, qd), tau, command(q+.01), 7)
    assert not log.record(measured(1.004, q, qd), tau, command(q+.01), 7)
    assert log.record(measured(1.008, q+.002, qd), None, command(q+.02), 8)
    summary = log.close()
    assert summary == dict(path=str(tmp_path/'next_samples.f64'), rows=2, dropped_rows=0,
                           missing_torque_rows=1, error=None)
    samples, header = load_samples(tmp_path)
    assert header['backend'] == 'simulation' and header['rows'] == 2 and header['closed']
    np.testing.assert_array_equal(samples['t'], [1.004, 1.008])
    np.testing.assert_array_equal(samples['cmd_sequence'], [7, 8])
    np.testing.assert_allclose(samples['q'][0], q)
    np.testing.assert_allclose(samples['qd'][1], qd)
    np.testing.assert_allclose(samples['tau'][0], tau)
    assert np.isnan(samples['tau'][1]).all()
    np.testing.assert_allclose(samples['q_cmd'][1], q+.02)
    np.testing.assert_allclose(samples['kp'][0], 100.)


def test_log_ignores_a_truncated_final_row(tmp_path):
    log = NextSampleLog(tmp_path, backend='hardware')
    q = np.zeros(ARM_DOF)
    for i in range(3):
        log.record(measured(i*.004, q+i, q), q, command(q), i)
    log.close()
    with (tmp_path/'next_samples.f64').open('ab') as stream:
        stream.write(b'\0'*20)
    samples, _ = load_samples(tmp_path)
    np.testing.assert_allclose(samples['q'][:, 0], [0, 1, 2])


def test_active_command_requires_both_arms_in_schema_order():
    mit = SimpleNamespace(joint_names=ARM_JOINTS[::-1], position=np.zeros(ARM_DOF), velocity=np.zeros(ARM_DOF),
                          torque_ff=np.zeros(ARM_DOF), kp=np.zeros(ARM_DOF), kd=np.zeros(ARM_DOF))
    with pytest.raises(ValueError, match='LEFT\\+RIGHT'):
        active_command(mit)


def test_export_holds_latest_sample_splits_gaps_and_matches_factr2_next_contract(tmp_path):
    h5py = pytest.importorskip('h5py')
    from hexfellow_deploy.next_export import export
    run = tmp_path/'run'
    log = NextSampleLog(run, backend='simulation')
    times = np.r_[np.arange(0, 2, .004), np.arange(2.3, 4, .004)]  # 0.3 s feedback gap
    for i, t in enumerate(times):
        q = np.sin(t+np.arange(ARM_DOF))
        tau = np.full(ARM_DOF, np.nan) if 3. <= t < 3.2 else np.cos(t)*np.ones(ARM_DOF)
        log.record(measured(float(t), q, np.cos(t+np.arange(ARM_DOF))), tau, command(q+.05), i+1)
    log.close()
    report = export([run], tmp_path/'free.h5', hz=100., arms=('left', 'right'), min_seconds=.5)
    # 0-2.02 s (ticks may hold the last sample for up to max_gap), 2.3-3.0 s, 3.2-4.0 s.
    assert [r['rows'] for r in report] == [pytest.approx(n, abs=1) for n in (203, 70, 80)]
    samples, _ = load_samples(run)
    with h5py.File(tmp_path/'free.h5') as h5:
        assert sorted(h5) == ['ep_0000', 'ep_0001', 'ep_0002']
        episode = h5['ep_0000']
        assert episode.attrs['backend'] == 'simulation'
        stamps = episode['left_joint_pos/timestamps'][()]
        ticks = stamps[0]+np.arange(len(stamps))*.01
        assert np.all((ticks-stamps >= -1e-9) & (ticks-stamps <= .025+1e-9))
        rows = np.searchsorted(samples['t'], stamps)
        np.testing.assert_array_equal(samples['t'][rows], stamps)
        np.testing.assert_allclose(episode['left_joint_pos/data'][()], samples['q'][rows][:, :7])
        np.testing.assert_allclose(episode['right_measured_joint_torque/data'][()], samples['tau'][rows][:, 7:])
        # factr2_next NextTorqueDataset._episode_arrays: x = [q, qd, q_cmd - q], y = tau.
        pos, vel, cmd, torque = (np.asarray(episode[f'left_{k}']['data'], np.float32) for k in
                                 ('joint_pos', 'joint_vel', 'joint_cmd', 'measured_joint_torque'))
        x = np.concatenate([pos, vel, cmd-pos], axis=1)
        assert x.shape == (len(stamps), 21) and torque.shape == (len(stamps), 7)
        np.testing.assert_allclose(cmd-pos, .05, atol=1e-6)
        assert all(np.isfinite(h5[name]['left_measured_joint_torque/data'][()]).all() for name in h5)


def test_export_refuses_to_overwrite(tmp_path):
    pytest.importorskip('h5py')
    from hexfellow_deploy.next_export import export
    (tmp_path/'free.h5').write_bytes(b'')
    with pytest.raises(FileExistsError):
        export([tmp_path], tmp_path/'free.h5')


def test_simulation_snapshot_reports_measured_arm_actuator_force(tmp_path):
    from hexfellow_deploy.simulation import SimulationPlant
    from hexfellow_deploy.control.umi_ik import load_umi
    load_umi()
    from hexfellow_deploy.robotics.control.mit_command import MitCommand
    bounds = np.array([52., 52., 28., 28., 6.8, 6.8, 6.8]*2)
    kp, kd = np.array([250., 250., 200., 200., 150., 150., 150.]*2), np.ones(14)*3.
    plant = SimulationPlant(WORKSPACE/'configs/scenes/apple_on_table.yaml', tmp_path, effort_limits=bounds,
                            profile=SimpleNamespace(mit_servo=SimpleNamespace(kp=kp, kd=kd)), realtime=False)
    try:
        start = plant.read()
        q = np.array([start['joint_positions'][n] for n in plant.arm_names])
        plant.acquire()
        target = q+np.r_[0., 0., 0., .2, 0., 0., 0., np.zeros(7)]
        reference = dict(joint_positions={**start['joint_positions'], **dict(zip(plant.arm_names, target))},
                         base_velocity_body=[0., 0., 0.], gripper_open=dict(left=None, right=None))
        plant.submit(1, reference, MitCommand(plant.arm_names, target, np.zeros(14), np.zeros(14), kp, kd, 0.))
        plant.advance(plant.model.opt.timestep*20)
        effort = np.asarray(plant.snapshot['effort_nm'])
        assert effort.shape == (14,)
        np.testing.assert_array_equal(effort, plant.data.actuator_force[plant.arm_ids])
        assert abs(effort[3]) > 1.  # the commanded elbow step produces real motor torque
    finally:
        plant.close()


def test_native_effort_uses_model_order_for_both_arms_or_reports_missing():
    from hexfellow_deploy.native import arm_effort_nm
    state = SimpleNamespace(health=dict(left=dict(effort_model_nm=list(range(7))),
                                        right=dict(effort_model_nm=list(range(10, 17)))))
    assert arm_effort_nm(state) == [float(x) for x in [*range(7), *range(10, 17)]]
    state.health['right']['effort_model_nm'] = None
    assert arm_effort_nm(state) is None
