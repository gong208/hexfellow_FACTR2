#!/usr/bin/env python3
"""Assign the stationary leader pose to the existing software reference angles.

Only PING/READ/SYNC_READ. Never moves motors or changes Homing Offset.
Close the viewer and disconnect Wizard before running. Restart the viewer after.
"""
import argparse
from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from arms import SIDES
from preview_leader import load_mapping
from paths import DEFAULT_MAPPINGS, RUNS
from read_leader import Reader, reference


def install_reference(mapping_path, captured, stamp):
    """Install a new software reference only after successful stationary capture."""
    mapping_path = mapping_path.resolve()
    original = mapping_path.read_bytes()
    config, _ = load_mapping(mapping_path)
    values = captured['reference_counts']
    if captured['side'] != config['side'] or len(values) != 7 or not all(math.isfinite(v) for v in values):
        raise ValueError('Reference must contain seven finite positions for this arm')
    if captured.get('ids', config['ids']) != config['ids']:
        raise ValueError('Captured servo IDs differ from the mapping ids')
    ref_path = mapping_path.parent/f"{config['side']}_reference_{stamp}.json"
    backup = mapping_path.with_name(f'{mapping_path.stem}.backup_{stamp}{mapping_path.suffix}')
    captured = dict(captured, hardware_checks='DYNAMIXEL Wizard',
        note='Stationary leader pose assigned to the existing software reference angles. '
             'No motor settings changed; visual pose alignment awaits confirmation.')
    config['reference_file'] = ref_path.name
    config['reference_status'] = 'captured'
    config['calibrated'] = False
    config['visual_mapping_validation'] = dict(status='pending_after_reference_reset',
        captured_utc=captured['captured_utc'], scope='Direction signs retained; new pose alignment awaits visual confirmation.')
    config['purpose'] = 'Software reference reset; preserve existing model reference angles and direction signs'
    config.pop('reference_photo', None)
    config['reference_reset'] = dict(previous_reference_file=json.loads(original)['reference_file'],
        mapping_backup=backup.name, method='stationary_encoder_capture',
        motors_written=False, model_reference_angles_changed=False)
    config['note'] = ('Current captured pose maps to the existing reference_joint_deg. '
        'Nearest-reference turn selection and continuous unwrapping are unchanged. No motor writes.')
    # Unique files preserve all prior evidence; replacing only the small mapping is atomic.
    with ref_path.open('x') as stream:
        json.dump(captured, stream, indent=2)
        stream.write('\n')
    with backup.open('xb') as stream:
        stream.write(original)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=mapping_path.parent,
                                         prefix='.reference_reset_', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(config, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if mapping_path.read_bytes() != original:
            raise RuntimeError('Mapping changed during capture; refusing to overwrite concurrent changes')
        os.replace(temporary, mapping_path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return ref_path, backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', choices=SIDES, default='left')
    parser.add_argument('--mapping', type=Path, help='Default: local <side>_mapping_draft.json')
    parser.add_argument('--port', default='/dev/cu.usbserial-FTAAMPJG')
    parser.add_argument('--baud', type=int, default=1_000_000)
    parser.add_argument('--seconds', type=float, default=5)
    args = parser.parse_args()
    args.mapping = args.mapping or DEFAULT_MAPPINGS[args.side]
    if not math.isfinite(args.seconds) or args.seconds < 2:
        parser.error('--seconds must be finite and at least 2')
    reader = None
    try:
        config, _ = load_mapping(args.mapping, args.side)
        print('SOFTWARE REFERENCE RESET | READ ONLY | hardware checks: DYNAMIXEL Wizard', flush=True)
        print(f"Current physical pose will map to {config['reference_joint_deg']} degrees.", flush=True)
        print('Hold the intended hanging pose still. No motor movement or settings writes.', flush=True)
        for remaining in range(3, 0, -1):
            print(f'Capture starts in {remaining}...', flush=True)
            time.sleep(1)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        log_path = RUNS/f'reference_reset_{args.side}_{stamp}.jsonl'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        reader = Reader(args.port, args.baud, ids=config['ids'])
        inventory = reader.inventory()
        window = deque()
        start = time.monotonic()
        with log_path.open('x') as log:
            log.write(json.dumps(dict(kind='inventory', motors=inventory,
                                     hardware_checks='DYNAMIXEL Wizard'))+'\n')
            while time.monotonic()-start < args.seconds:
                tick = time.monotonic()
                sample = reader.sample()
                log.write(json.dumps(dict(kind='sample', **sample))+'\n')
                log.flush()
                window.append(sample)
                while window[0]['monotonic_s'] < sample['monotonic_s']-1:
                    window.popleft()
                time.sleep(max(0., .05-(time.monotonic()-tick)))
        captured = reference(list(window), inventory, args.side, config['ids'])
        reader.close()
        reader = None
        ref_path, backup = install_reference(args.mapping, captured, stamp)
        print(f"New reference counts: {captured['reference_counts']}")
        print(f'Reference saved: {ref_path}\nPrevious mapping backed up: {backup}')
        print(f'Restart preview from repository root: bash scripts/leader.sh preview --side {args.side} --live')
        print('Preview and simulation both use this reference. Signs and reference angles are unchanged.')
        return 0
    except KeyboardInterrupt:
        print('\nCapture interrupted. No motor settings were changed.', file=sys.stderr)
        return 130
    except Exception as error:
        print(f'ERROR: {error}\nNo motor settings were changed.', file=sys.stderr)
        return 1
    finally:
        if reader is not None:
            reader.close()


if __name__ == '__main__':
    sys.exit(main())
