#!/usr/bin/env python3
"""Single-arm (left or right) preview with raw reading and software reference capture.

Serial access is read-only with --live, --reset or --read.

Independent MuJoCo model: mj_forward only, no dynamics or robot controller.
Hardware health checks belong to DYNAMIXEL Wizard.
"""
import argparse
from collections import deque
from datetime import datetime
from threading import Event
import json
import math
from pathlib import Path
import sys
import tempfile
import time

from arms import DEFAULT_IDS, ROBOT_JOINTS, SIDES, WRIST_LINKS
from read_leader import Reader, JOINTS, reference

from paths import HERE, ROOT, RUNS, DEFAULT_MAPPING, DEFAULT_MAPPINGS, ensure_local_mapping, require_captured_reference


def load_mapping(path, side=None):
    """Load one arm's mapping and reference. ``config['ids']`` holds its J1..J7 servo IDs."""
    for default_side, default_path in DEFAULT_MAPPINGS.items():
        if path.resolve() == default_path and not path.exists():
            ensure_local_mapping(default_side)
    config = json.loads(path.read_text())
    reference = json.loads((path.parent / config['reference_file']).read_text())
    baseline = reference['reference_counts']
    angles, signs = config['reference_joint_deg'], config['signs']
    if config.get('side') not in SIDES or reference.get('side') != config['side']:
        raise ValueError('Mapping and reference must name the same arm: left or right')
    if side is not None and config['side'] != side:
        raise ValueError(f"Expected a {side} arm mapping, got {config['side']}: {path}")
    ids = config.setdefault('ids', list(DEFAULT_IDS[config['side']]))
    if (len(ids) != 7 or len(set(ids)) != 7
            or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i <= 252 for i in ids)):
        raise ValueError('Mapping ids must be seven unique servo IDs for J1..J7')
    if reference.get('ids', ids) != ids:
        raise ValueError('Reference was captured with different servo IDs than the mapping')
    if any(len(v) != 7 for v in (baseline, angles, signs)):
        raise ValueError('Mapping must contain seven values per field')
    if any(s not in (-1, 1) for s in signs):
        raise ValueError('Each direction sign must be +1 or -1')
    if not all(math.isfinite(v) for v in baseline + angles):
        raise ValueError('Mapping contains nonfinite values')
    if config['counts_per_turn'] != 4096:
        raise ValueError('Expected 4096 counts per turn')
    return config, baseline


def mapped_degrees(counts, config, baseline):
    return [q + s * (c - r) * 360 / config['counts_per_turn']
            for q, s, c, r in zip(config['reference_joint_deg'], config['signs'], counts, baseline)]


class ContinuousEncoderMapping:
    """Choose the reference-nearest turn at startup, then unwrap incremental motion.

    Start within half a turn of the saved reference; consecutive samples must
    differ by less than half a turn physically. Neither operation resets zero.
    Raw logs and motor registers are untouched.
    """
    def __init__(self, config, baseline):
        self.config, self.baseline = config, list(baseline)
        self.previous = None
        self.unwrapped = None

    def update(self, counts):
        if len(counts) != 7 or not all(math.isfinite(v) for v in counts):
            raise ValueError('Expected seven finite encoder readings')
        turn = self.config['counts_per_turn']
        shortest = lambda delta: (delta + turn/2) % turn - turn/2
        if self.previous is None:
            self.unwrapped = [r + shortest(c-r) for c,r in zip(counts,self.baseline)]
        else:
            self.unwrapped = [u + shortest(c-p) for u,c,p in zip(self.unwrapped,counts,self.previous)]
        self.previous = list(counts)
        return mapped_degrees(self.unwrapped, self.config, self.baseline)


def positions(sample, ids=tuple(range(1, 8))):
    """J1..J7 counts for one arm; the sample may also hold the other arm's IDs."""
    rows = sample['motors']
    found = [r['id'] for r in rows]
    if len(found) != len(set(found)) or not set(ids) <= set(found):
        raise ValueError(f'Sample needs exactly one reading for each ID {list(ids)}')
    by_id = {r['id']: r['position'] for r in rows}
    counts = [by_id[i] for i in ids]
    if not all(math.isfinite(v) for v in counts):
        raise ValueError('Sample contains nonfinite positions')
    return counts


def make_model(scene, config):
    import mujoco
    if scene is None:
        from hexfellow_deploy.sim.scene import build_scene
        from hexfellow_deploy.sim.scene_config import load_scene
        with tempfile.TemporaryDirectory(prefix='leader-preview-') as temporary:
            built = build_scene(load_scene(ROOT/'configs/scenes/apple_on_table.yaml'), Path(temporary)/'plant.xml')
            model = built.model
    else:
        model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    side = config.get('side', 'left')
    addresses = [model.joint(name).qposadr[0] for name in ROBOT_JOINTS[side]]
    data.qpos[addresses] = [math.radians(q) for q in config['reference_joint_deg']]
    mujoco.mj_forward(model, data)
    root = model.body('maver_x4_asm_7_urdf_SLDASM_base_link').id
    visible = {root}
    for i in range(root + 1, model.nbody):
        if model.body_parentid[i] in visible:
            visible.add(i)
    for i in range(model.ngeom):
        model.geom_group[i] = 0 if model.geom_bodyid[i] in visible else 5
        if model.geom_bodyid[i] in visible:
            model.geom_matid[i] = -1
            model.geom_rgba[i] = [.72, .79, .86, 1]
    model.vis.headlight.ambient[:] = [.6, .6, .6]
    wrist = model.body(WRIST_LINKS[side]).id
    center = (data.xpos[root] + data.xpos[wrist]) / 2
    return model, data, addresses, center.copy()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--read' in argv:
        # Keep acquisition available before calibration and without GUI dependencies.
        from read_leader import main as read_main
        argv.remove('--read')
        if any(flag in argv for flag in ('--live', '--reset', '--replay')):
            raise SystemExit('--read cannot be combined with --live, --reset or --replay')
        return read_main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--live', action='store_true', help='Read serial port; otherwise show reference only')
    source.add_argument('--replay', type=Path, help='Replay captured JSONL without opening serial')
    parser.add_argument('--read', action='store_true', help='Terminal-only reader; use --read --help for capture/log options')
    parser.add_argument('--reset', action='store_true', help='Capture a new software reference, then continue live preview')
    parser.add_argument('--log', type=Path, help='New live JSONL log; default is a timestamped runs file')
    parser.add_argument('--side', choices=SIDES, default='left', help='Arm to preview (default: %(default)s)')
    parser.add_argument('--mapping', type=Path, help='Arm mapping (default: local <side>_mapping_draft.json)')
    parser.add_argument('--scene', type=Path, help='Optional existing MJCF; default builds repository assets')
    parser.add_argument('--port', default='/dev/cu.usbserial-FTAAMPJG')
    parser.add_argument('--baud', type=int, default=1_000_000)
    parser.add_argument('--seconds', type=float, help='Close automatically after this duration')
    parser.add_argument('--view', choices=['side', 'front'], default='side')
    parser.add_argument('--headless', action='store_true', help='Offline reference/replay check without GUI')
    args = parser.parse_args(argv)
    args.mapping = args.mapping or DEFAULT_MAPPINGS[args.side]
    if args.reset:
        if args.replay or args.headless:
            parser.error('--reset requires a live GUI preview')
        args.live = True
    if args.log and not args.live:
        parser.error('--log requires --live')
    if args.reset and args.seconds is not None and args.seconds < 9:
        parser.error('--reset needs at least 9 seconds, or omit --seconds')
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive')
    if args.headless and args.live:
        parser.error('--headless is for offline checks only')
    reader = viewer = log = None
    reset_requested = Event()
    if args.reset:
        reset_requested.set()
    try:
        import mujoco
        config, baseline = load_mapping(args.mapping, args.side)
        ids = tuple(config['ids'])
        if args.live and not args.reset:
            require_captured_reference(config)
        encoder_mapping = ContinuousEncoderMapping(config, baseline)
        replay = None
        if args.replay:
            with args.replay.open() as source_file:
                replay = [row for line in source_file if (row := json.loads(line)).get('kind') == 'sample']
            if not replay:
                raise ValueError('Replay contains no samples')
            for row in replay:
                positions(row, ids)
            if any(b['monotonic_s'] < a['monotonic_s'] for a, b in zip(replay, replay[1:])):
                raise ValueError('Replay timestamps are not ordered')
        model, data, addresses, center = make_model(args.scene, config)
        if not args.headless:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(
                model, data, show_left_ui=False, show_right_ui=False,
                key_callback=lambda key: reset_requested.set() if args.live and key in (82, 114) else None)
            with viewer.lock():
                viewer.opt.geomgroup[5] = 0
                viewer.cam.lookat[:] = center
                viewer.cam.distance = 1.25
                viewer.cam.elevation = 0
                viewer.cam.azimuth = 270 if args.view == 'side' else 180
            viewer.sync()
        if args.live:
            reader = Reader(args.port, args.baud, ids=ids)
            inventory = reader.inventory()
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            log_path = args.log or RUNS / f'preview_{args.side}_{stamp}.jsonl'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = log_path.open('x')
            log.write(json.dumps(dict(kind='inventory', port=args.port, baud=args.baud,
                                     side=args.side, motors=inventory,
                                     hardware_checks='DYNAMIXEL Wizard')) + '\n')
            print(f'Log: {log_path}', flush=True)
            print('Press R in the viewer to reset the software reference: 3 seconds to prepare, '
                  'then 5 seconds to capture. Hold the hanging pose steady.', flush=True)
        window = deque()
        first = None
        reset_deadline = None
        print('DRAFT KINEMATIC PREVIEW | hardware checks: DYNAMIXEL Wizard | no motor writes', flush=True)
        print('q_deg = proposed model angles, NOT verified calibration. Side view: screen left = forward.', flush=True)
        start = time.monotonic()
        frames = 0
        next_print = 0
        while viewer is None or viewer.is_running():
            tick = time.monotonic()
            if args.seconds is not None and tick - start >= args.seconds:
                break
            if replay is not None:
                if frames >= len(replay):
                    break
                sample = replay[frames]
                if not args.headless:
                    due = start + sample['monotonic_s'] - replay[0]['monotonic_s']
                    if tick < due:
                        time.sleep(min(due - tick, .02))
                        continue
                counts = positions(sample, ids)
            else:
                if reader:
                    sample = reader.sample()
                    counts = positions(sample, ids)
                    log.write(json.dumps(dict(kind='sample', **sample)) + '\n')
                    log.flush()
                    window.append(sample)
                    while window[0]['monotonic_s'] < sample['monotonic_s'] - 1:
                        window.popleft()
                    if first is None:
                        first = counts.copy()
                    if reset_requested.is_set():
                        reset_requested.clear()
                        if reset_deadline is None:
                            reset_deadline = sample['monotonic_s'] + 8
                            print('Reference reset started: hold the intended hanging pose still for 8 seconds.', flush=True)
                    if reset_deadline is not None and sample['monotonic_s'] >= reset_deadline:
                        reset_deadline = None
                        try:
                            captured = reference(list(window), inventory, args.side, ids)
                        except RuntimeError as exc:
                            print(f'Reference unchanged: {exc}. Press R to retry.', flush=True)
                        else:
                            from reset_leader_reference import install_reference
                            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                            ref_path, backup = install_reference(args.mapping, captured, stamp)
                            config, baseline = load_mapping(args.mapping, args.side)
                            encoder_mapping = ContinuousEncoderMapping(config, baseline)
                            log.write(json.dumps(dict(kind='reference_reset', reference_file=str(ref_path),
                                                     reference_counts=baseline,
                                                     reference_joint_deg=config['reference_joint_deg'])) + '\n')
                            log.flush()
                            print(f'Reference saved: {ref_path}\nPrevious mapping backed up: {backup}', flush=True)
                            print('Preview updated. Restart simulation to load this reference.', flush=True)
                else:
                    counts = baseline
            angles = encoder_mapping.update(counts)
            data.qpos[addresses] = [math.radians(q) for q in angles]
            mujoco.mj_forward(model, data)
            if viewer:
                viewer.sync()
            frames += 1
            if tick >= next_print:
                if reader:
                    delta = [round((p-p0)*360/4096, 2) for p, p0 in zip(counts, first)]
                    print(f'counts={counts}  delta_deg={delta}  '
                          f'q_deg={[round(q, 2) for q in angles]}', flush=True)
                else:
                    print('q_deg=' + str([round(q, 2) for q in angles]), flush=True)
                next_print = tick + .5
            if args.headless and replay is None:
                break
            if not args.headless and replay is None:
                time.sleep(max(0, .05 - (time.monotonic() - tick)))
        print(f'Preview finished: {frames} frames. No motor settings were changed.', flush=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    finally:
        if log is not None:
            log.close()
        if reader is not None:
            reader.close()
        if viewer is not None:
            viewer.close()


if __name__ == '__main__':
    sys.exit(main())
