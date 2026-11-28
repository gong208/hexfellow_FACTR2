"""One-to-one leader joint input for the deployment's joint objective / MIT pipeline.

Robot-only FK is used solely for display diagnostics. Commands contain joint angles.
No motor writes, physical robot backend, or simulator state writes occur here.
"""
import copy
import json
import math
from pathlib import Path
import queue
import time

import numpy as np
from scipy.spatial.transform import Rotation
from hexfellow_deploy.runtime.components.interface.base_interface import DABaseInterface
from hexfellow_deploy.robot.kinematics import Kinematics
from hexfellow_deploy.robot.assembly import load_assembly
from hexfellow_deploy.interfaces.contract import Action
from preview_leader import load_mapping, ContinuousEncoderMapping, positions
from read_leader import Reader, JOINTS


class TargetMapper:
    def __init__(self, metadata, measured):
        robot = metadata['robot']
        self.kin = Kinematics(Path(robot['urdf']), load_assembly(robot['assembly']))
        self.kin.update(measured['joint_positions'])
        self.right = copy.deepcopy(self.kin.packet()['tcp_poses']['right'])
        self.grippers = {s: int(measured['gripper_state'][s] != 'closed') for s in ('left', 'right')}

    def action(self, degrees, measured):
        joints = dict(measured['joint_positions'])
        joints.update(zip(JOINTS, np.deg2rad(degrees)))
        self.kin.update(joints)
        left = self.kin.packet()['tcp_poses']['left']
        return Action.from_dict(dict(
            left=dict(left, gripper_open=self.grippers['left']),
            right=dict(self.right, gripper_open=self.grippers['right']),
            navigation=None)).to_dict()

    def errors(self, action, measured):
        self.kin.update(measured['joint_positions'])
        actual = self.kin.packet()['tcp_poses']
        return {s: dict(position_mm=1000*float(np.linalg.norm(
            np.array(action[s]['position_m'])-actual[s]['position_m'])),
            rotation_deg=float(np.degrees((Rotation.from_quat(action[s]['quaternion_xyzw']).inv()*
                Rotation.from_quat(actual[s]['quaternion_xyzw'])).magnitude())))
            for s in ('left', 'right')}


class LeaderSimInput(DABaseInterface):
    def __init__(self, name, plant_state, feedback, request, status, backend_status,
                 viewer_status, output, mapping, mode, replay=None, port='/dev/cu.usbserial-FTAAMPJG',
                 headless=False, seconds=None, backend='simulation'):
        if backend != 'simulation':
            raise ValueError('Leader input is simulation-only')
        super().__init__(name, [plant_state, feedback, request, status, backend_status, viewer_status], .05)
        self.source, self.feedback, self.request = plant_state, feedback, request
        self.control, self.backend_status, self.viewer_status = status, backend_status, viewer_status
        self.output, self.mapping = Path(output), Path(mapping)
        self.mode, self.replay, self.port = mode, replay, port
        self.headless, self.seconds = headless, seconds

    def initialize(self):
        self._initialized.value = True
        return True

    def clean_up(self):
        self._cleaned_up.value = True
        return True

    def run(self):
        config, baseline = load_mapping(self.mapping)
        encoder_mapping = ContinuousEncoderMapping(config, baseline)
        samples = None
        if self.mode == 'replay':
            samples = [r for line in Path(self.replay).read_text().splitlines()
                       if (r := json.loads(line)).get('kind') == 'sample']
            if not samples:
                raise ValueError('No replay samples')
            for row in samples:
                positions(row)
            if any(b['monotonic_s'] < a['monotonic_s'] for a, b in zip(samples, samples[1:])):
                raise ValueError('Unordered replay timestamps')
        deadline = time.monotonic()+45
        while not self.stopping:
            state = self.control.get() or {}
            feed = self.feedback.get()
            backend = self.backend_status.get() or {}
            if state.get('fault') or backend.get('fault'):
                raise RuntimeError(state.get('fault') or backend.get('fault'))
            if feed and (self.output/'backend_metadata.json').exists() and state.get('phase') == 'running':
                break
            if time.monotonic() > deadline:
                raise RuntimeError('Simulator startup timed out')
            time.sleep(.02)
        if self.stopping:
            return
        mapper = TargetMapper(json.loads((self.output/'backend_metadata.json').read_text()), feed['measured'])
        reader = viewer = None
        events = queue.SimpleQueue()
        sequence = 0
        paused = False
        failure = None
        def send(operation, joint_positions=None):
            nonlocal sequence
            sequence += 1
            row = dict(id=sequence, operation=operation)
            if joint_positions is not None:
                row.update(joint_positions=joint_positions, expires_s=time.monotonic()+.25)
            return self.request.put(row, timeout=.01)
        try:
            if not self.headless:
                import mujoco
                import mujoco.viewer
                from hexfellow_deploy.interactive import make_display_model, apply_snapshot, ROOT_BODY
                model, data = make_display_model(self.output/'plant.xml')
                viewer = mujoco.viewer.launch_passive(model, data, key_callback=events.put,
                    show_left_ui=False, show_right_ui=False)
                with viewer.lock():
                    viewer.cam.lookat[:] = [.05, .1, 1.0]
                    viewer.cam.distance = 2.4
                    viewer.cam.azimuth = 235
                    viewer.cam.elevation = -10
            if self.mode == 'live':
                reader = Reader(self.port, 1_000_000)
            self._ready.value = True
            self.viewer_status.put(dict(phase='running'))
            print('LEADER J1..J7 -> LEFT JOINT TARGETS -> constrained joint reference / MIT -> simulation', flush=True)
            print('Space: HOLD | Enter: resume | Q: quit. Leader is read-only.', flush=True)
            start = time.monotonic()
            index = 0
            next_print = 0
            with (self.output/'leader_input.jsonl').open('x') as log:
                while not self.stopping and (viewer is None or viewer.is_running()):
                    tick = time.monotonic()
                    elapsed = tick-start
                    if self.seconds is not None and elapsed >= self.seconds:
                        break
                    while not events.empty():
                        key = events.get()
                        if key in (ord('Q'), 256):
                            return
                        if key == 32:
                            send('hold')
                            paused = True
                        elif key in (257, 13):
                            paused = False
                    counts = None
                    if reader:
                        counts = positions(reader.sample())
                        degrees = encoder_mapping.update(counts)
                    elif samples:
                        while index+1 < len(samples) and samples[index+1]['monotonic_s']-samples[0]['monotonic_s'] <= elapsed:
                            index += 1
                        counts = positions(samples[index])
                        degrees = encoder_mapping.update(counts)
                        if elapsed > samples[-1]['monotonic_s']-samples[0]['monotonic_s']+2:
                            break
                    else:
                        # Offline test: slow 15-degree J4 bend and return, then settle.
                        degrees = list(config['reference_joint_deg'])
                        phase = min(1., max(0., (elapsed-2)/12))
                        degrees[3] += 15*math.sin(math.pi*phase)**2
                    feed = self.feedback.get(timeout=.005)
                    state = self.control.get() or {}
                    if state.get('fault') or state.get('final_hold'):
                        raise RuntimeError(state.get('fault') or 'Controller entered final HOLD')
                    if feed is None or time.monotonic()-feed['measured']['timestamp_s'] > .1:
                        send('hold')
                        raise RuntimeError('Simulation feedback expired; stopped leader input')
                    measured = feed['measured']
                    action = mapper.action(degrees, measured)  # Display marker only; never submitted.
                    joint_targets = dict(zip(JOINTS, [math.radians(q) for q in degrees]))
                    if state.get('request_error'):
                        send('hold')
                        raise RuntimeError('Target rejected: '+state['request_error'])
                    sent = False
                    if not paused:
                        sent = send('joint_target', joint_targets)
                    errors = mapper.errors(action, measured)
                    joint_errors = [q-math.degrees(measured['joint_positions'][n]) for n,q in zip(JOINTS,degrees)]
                    log.write(json.dumps(dict(elapsed_s=elapsed, counts=counts, leader_deg=degrees,
                        unwrapped_counts=encoder_mapping.unwrapped,
                        joint_targets_rad=joint_targets, joint_error_deg=joint_errors,
                        measured_left_deg=[math.degrees(measured['joint_positions'][n]) for n in JOINTS],
                        errors=errors, paused=paused, sent=sent, request_id=sequence,
                        controller_request_id=state.get('request_id'), request_error=state.get('request_error')))+'\n')
                    log.flush()
                    if tick >= next_print:
                        print(f"{'HOLD' if paused else 'JOINT FOLLOW'} error_deg J1..J7: "
                              f"{[round(v,2) for v in joint_errors]}", flush=True)
                        next_print = tick+1
                    if viewer:
                        snapshot = self.source.get()
                        if snapshot:
                            with viewer.lock():
                                apply_snapshot(model, data, snapshot)
                                # Base/world conversion below is rendering only.
                                base = data.body(ROOT_BODY)
                                for side in ('left', 'right'):
                                    mid = model.body(side+'_drag_target').mocapid[0]
                                    data.mocap_pos[mid] = base.xpos+base.xmat.reshape(3,3)@action[side]['position_m']
                                    rot = base.xmat.reshape(3,3)@Rotation.from_quat(action[side]['quaternion_xyzw']).as_matrix()
                                    data.mocap_quat[mid] = Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
                                viewer.perturb.active = 0
                            viewer.sync(state_only=True)
                        viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_100,
                            mujoco.mjtGridPos.mjGRID_TOPLEFT, 'LEFT LEADER | SIMULATION | '+('HOLD' if paused else 'FOLLOW'),
                            f"Joint error deg: {[round(v,1) for v in joint_errors]}\n"
                            'Space: HOLD | Enter: resume | Q: quit\nJ1..J7 angle targets; robot: measured dynamics')])
                    time.sleep(max(0, tick+.05-time.monotonic()))
        except Exception as exc:
            failure = str(exc)
            print('Leader input stopped: '+failure, flush=True)
            raise
        finally:
            send('hold')
            if reader:
                reader.close()
            if viewer:
                viewer.close()
            self.viewer_status.put(dict(phase='closed', error=failure), timeout=.05)
            self.signal_stop()
