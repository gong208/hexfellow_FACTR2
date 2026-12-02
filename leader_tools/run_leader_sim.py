#!/usr/bin/env python3
"""Launch simulation and shared deployment controller with a leader input plugin."""
import argparse
from datetime import datetime
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time
import uuid

from arms import ROBOT_JOINTS, parse_arms
from paths import HERE, ROOT as DEPLOY, DEFAULT_MAPPING, DEFAULT_MAPPINGS, RUNS, require_captured_reference


def supervise(topics, finished, parent, output):
    from hexfellow_deploy.experiment import FinalHold
    started = time.monotonic()
    closing = None
    hold = FinalHold(.3)
    while not finished.wait(.05):
        view = topics['viewer_status'].get(timeout=.001) or {}
        health = topics['health'].get(timeout=.001) or {}
        state = topics['status'].get(timeout=.001) or {}
        if closing is None:
            if health.get('fault') or state.get('fault'):
                closing = dict(reason='fault', error=health.get('fault') or state.get('fault'))
            elif view.get('phase') == 'closed':
                closing = dict(reason='input_closed', error=view.get('error'))
            elif time.monotonic()-started > 60 and not view:
                closing = dict(reason='startup_timeout', error='Input never became ready')
        if closing:
            result = hold.update(time.monotonic(), state)
            if result == 'request':
                topics['request'].put(dict(id=-1, operation='final_hold'), timeout=.01)
            if result in ('completed_budget', 'final_hold_failed'):
                (output/'termination.json').write_text(json.dumps(dict(closing, final_hold=result), indent=2))
                os.kill(parent, signal.SIGINT)
                return


def main():
    from hexfellow_deploy.components import DEFAULT_LEADER_JOINT_GAIN_S_INV

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--live', action='store_true')
    group.add_argument('--demo', action='store_true', help='Synthetic slow J4 bend; no serial port')
    group.add_argument('--replay', type=Path)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--leader-mode', choices=('qp', 'position'), default='qp',
                        help='Constrained QP or absolute MIT position targets (default: %(default)s)')
    parser.add_argument('--arms', choices=('left', 'right', 'both'), default='left',
                        help='Leader arm(s) to follow (default: %(default)s)')
    parser.add_argument('--no-gravity-compensation', action='store_true',
                        help='Use zero MIT feedforward on the simulated leader arm(s) in position mode')
    parser.add_argument('--position-gains', type=Path,
                        help='J1..J7 MIT gains YAML applied to each leader arm '
                             '(position mode default: leader_tools/position_gains.yaml)')
    parser.add_argument('--leader-hz', type=int, choices=(20, 100),
                        help='Leader target rate (default: position 100 Hz, qp 20 Hz)')
    parser.add_argument('--leader-joint-gain', type=float, default=DEFAULT_LEADER_JOINT_GAIN_S_INV,
                        help='QP leader-arm tracking gain in 1/s (default: %(default)s)')
    parser.add_argument('--record-next', action='store_true',
                        help='Record NEXT free-motion samples (q, qd, torque, active command) in the run output')
    parser.add_argument('--port', default='/dev/cu.usbserial-FTAAMPJG',
                        help='Serial port of the left leader, and of both when they share one bus')
    parser.add_argument('--right-port', help='Right leader serial port if it has its own U2D2 (default: --port)')
    parser.add_argument('--mapping', type=Path, default=DEFAULT_MAPPING, help='Left arm mapping')
    parser.add_argument('--right-mapping', type=Path, default=DEFAULT_MAPPINGS['right'], help='Right arm mapping')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    arms = parse_arms(args.arms)
    if args.no_gravity_compensation and args.leader_mode != 'position':
        parser.error('--no-gravity-compensation requires --leader-mode position')
    if args.position_gains and args.leader_mode != 'position':
        parser.error('--position-gains requires --leader-mode position')
    leader_hz = args.leader_hz or (100 if args.leader_mode == 'position' else 20)
    if not math.isfinite(args.leader_joint_gain) or args.leader_joint_gain <= 0:
        parser.error('--leader-joint-gain must be finite and positive')
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive')
    if args.live and args.headless:
        parser.error('Live following requires the viewer')
    if args.demo and args.seconds is None:
        args.seconds = 20
    mappings = {'left': args.mapping.resolve(), 'right': args.right_mapping.resolve()}
    if args.replay:
        args.replay = args.replay.resolve()
    from preview_leader import load_mapping
    configs = {side: load_mapping(mappings[side], side)[0] for side in arms}
    if args.live:
        for config in configs.values():
            require_captured_reference(config)
    label = 'both' if len(arms) == 2 else arms[0]
    output = (args.output or RUNS/(f'sim_{label}_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for side in arms:
        prefix = '' if side == 'left' else 'right_'
        (output/f'{prefix}leader_mapping.json').write_text(mappings[side].read_text())
        (output/f'{prefix}leader_reference.json').write_text(
            (mappings[side].parent/configs[side]['reference_file']).read_text())
    from omegaconf import OmegaConf
    import yaml
    from hexfellow_deploy.workspace import activate
    from hexfellow_deploy.cli import build, run_with_main_thread_component
    mp.set_start_method('fork', force=True)
    activate(DEPLOY)
    os.environ.update(HEXFELLOW_WORKSPACE=str(DEPLOY), HEXFELLOW_OUTPUT=str(output),
                      HEXFELLOW_TOPIC_PREFIX='leader_'+uuid.uuid4().hex+'_')
    # Startup geometry only. Runtime actuator state remains exclusively backend-owned.
    source_scene = DEPLOY/'configs/scenes/apple_on_table.yaml'
    scene = yaml.safe_load(source_scene.read_text())
    for key in ('assembly', 'source_checkout'):
        scene['robot'][key] = str((source_scene.parent/scene['robot'][key]).resolve())
    scene['camera']['calibration'] = str((source_scene.parent/scene['camera']['calibration']).resolve())
    for entity in scene['entities']:
        if 'mesh_asset' in entity:
            entity['mesh_asset']['mjcf'] = str((source_scene.parent/entity['mesh_asset']['mjcf']).resolve())
    for side in arms:
        scene['robot']['initial_joints'].update(
            zip(ROBOT_JOINTS[side], [math.radians(q) for q in configs[side]['reference_joint_deg']]))
    scene_path = output/'leader_scene.yaml'
    scene_path.write_text(yaml.safe_dump(scene))
    cfg = OmegaConf.load(DEPLOY/'configs/simulation.yaml')
    cfg.interface.backend.backend = 'simulation'
    cfg.interface.backend.execute = False
    cfg.interface.backend.sim_leader_position = args.leader_mode == 'position'
    if args.leader_mode == 'position':
        cfg.interface.backend.sim_leader_arms = list(arms)
        cfg.interface.backend.left_gravity_compensation = not args.no_gravity_compensation
        gain_file = args.position_gains or HERE/'position_gains.yaml'
        cfg.interface.backend.sim_position_gains = yaml.safe_load(gain_file.read_text())
    cfg.interface.backend.scene = str(scene_path)
    cfg.interface.backend.record_next = args.record_next
    cfg.interface.backend.startup_lift_m = None
    cfg.interface.control.startup_carry = False
    cfg.interface.control.leader_joint_control = True
    cfg.interface.control.leader_joint_gain_s_inv = args.leader_joint_gain
    cfg.interface.control.leader_arms = list(arms)
    del cfg.interface.dashboard
    cfg.topics.viewer_status = dict(_target_='hexfellow_deploy.topics.JsonTopic', prefix='${topic_prefix}')
    mode = 'live' if args.live else 'replay' if args.replay else 'demo'
    cfg.interface.viewer = dict(_target_='leader_sim_input.LeaderSimInput', name='leader_sim_input',
        plant_state='${topic:plant_state}', feedback='${topic:feedback}', request='${topic:request}',
        status='${topic:status}', backend_status='${topic:backend_status}', viewer_status='${topic:viewer_status}',
        output='${output}', mapping=str(mappings['left']), mode=mode, replay=str(args.replay) if args.replay else None,
        port=args.port, leader_hz=leader_hz, headless=args.headless, seconds=args.seconds, backend='simulation',
        arms=list(arms), right_mapping=str(mappings['right']) if 'right' in arms else None,
        right_port=args.right_port)
    config_path = output/'launch_config.yaml'
    OmegaConf.save(cfg, config_path)
    _, topics, manager = build(config_path, camera=False)
    (output/'invocation.json').write_text(json.dumps(dict(mode=mode, serial_opened=bool(args.live),
        backend='simulation', hardware_execution=False, leader_mode=args.leader_mode, leader_hz=leader_hz,
        arms=list(arms),
        output=str(output), seconds=args.seconds, record_next=args.record_next), indent=2))
    print(f"Leader arms: {', '.join(arms)} | Leader mode: {args.leader_mode} | "
          f'Leader targets: {leader_hz} Hz | Run output: {output}', flush=True)
    finished = mp.Event()
    watcher = mp.Process(target=supervise, args=(topics, finished, os.getpid(), output), daemon=True)
    watcher.start()
    try:
        if sys.platform == 'darwin' and not args.headless:
            run_with_main_thread_component(manager, manager._interface['viewer'])
        else:
            manager.run_all()
    finally:
        finished.set()
        watcher.join(2)
        if watcher.is_alive():
            watcher.terminate()
            watcher.join(2)
    def report(name):
        path = output/name
        return json.loads(path.read_text()) if path.exists() else {}
    control = report('control_final.json')
    health = report('component_health.json')
    backend = report('backend_final.json')
    termination = report('termination.json')
    if not termination:
        # The inline macOS viewer can finish before the supervisor observes its close.
        termination = dict(reason='viewer_or_operator_closed', final_hold='backend_shutdown')
        (output/'termination.json').write_text(json.dumps(termination, indent=2))
    errors = [r.get('fault') for r in (control, health, backend) if r.get('fault')]
    if not control or not backend:
        errors.append('Missing shutdown report')
    summary = dict(status='error' if errors else 'closed', faults=errors,
        generated=control.get('generated'), accepted=control.get('accepted'), backend='simulation',
        hardware_execution=False, termination=termination)
    if args.record_next:
        summary['next_samples'] = backend.get('next_samples') or backend.get('next_samples_error')
    (output/'run.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())
