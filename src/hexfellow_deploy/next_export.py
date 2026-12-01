"""Convert recorded NEXT samples into factr2_next H5 training files.

    .venv/bin/python -m hexfellow_deploy.next_export RUN_DIR [RUN_DIR ...] -o data/free_motion.h5

Each run directory must contain ``next_samples.f64``/``.json``; record them with
``bash scripts/leader.sh simulate ... --record-next`` or, for any deployment
run, ``--set interface.backend.record_next=true``.

The backend logs every feedback sample (about 250 Hz). Export resamples to a
fixed rate, 100 Hz by default as in FACTR 2, by holding the latest sample at or
before each tick, so every exported row is one real, internally consistent
sample. Gaps longer than ``--max-gap-s`` and samples without torque split a run
into separate episodes.

Output layout follows factr2_next (``ep_0000/<key>/data`` and ``timestamps``)
with one key prefix per arm. Train with ``arm_mode: both`` and the key
templates printed at the end of an export.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

from .next_log import ARM_DOF, load_samples

ARM_COLUMNS = {'left': slice(0, ARM_DOF//2), 'right': slice(ARM_DOF//2, ARM_DOF)}
# H5 key suffix -> recorded field. The first four are the factr2_next contract.
KEYS = {'joint_pos': 'q', 'joint_vel': 'qd', 'joint_cmd': 'q_cmd', 'measured_joint_torque': 'tau',
        'joint_vel_cmd': 'qd_cmd', 'joint_torque_ff': 'tau_ff', 'kp': 'kp', 'kd': 'kd'}
TRAIN_KEYS = ('joint_pos', 'joint_vel', 'joint_cmd', 'measured_joint_torque')


def resample(samples, hz, max_gap_s):
    """Return contiguous segments as arrays of source-row indices at ``hz``."""
    t = samples['t']
    if len(t) == 0:
        return []
    if np.any(np.diff(t) <= 0):
        raise ValueError('NEXT sample timestamps must increase strictly')
    grid = np.arange(t[0], t[-1]+.5/hz, 1./hz)
    index = np.searchsorted(t, grid, side='right')-1
    valid = (grid-t[index] <= max_gap_s) & np.isfinite(samples['tau'][index]).all(axis=1)
    segments, start = [], None
    for i, ok in enumerate(np.append(valid, False)):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            segments.append(index[start:i])
            start = None
    return segments


def coverage(samples, rows, arm):
    columns = ARM_COLUMNS[arm]
    q, qd = samples['q'][rows][:, columns], samples['qd'][rows][:, columns]
    return dict(range_deg=np.degrees(q.max(axis=0)-q.min(axis=0)), max_speed_deg_s=np.degrees(np.abs(qd).max(axis=0)))


def export(runs, output, *, hz=100., arms=('left', 'right'), max_gap_s=.025, min_seconds=1.,
           trim_start_s=0., trim_end_s=0., overwrite=False):
    import h5py
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f'{output} exists; pass --overwrite to replace it')
    if not hz > 0 or not max_gap_s > 0 or min_seconds < 0 or trim_start_s < 0 or trim_end_s < 0:
        raise ValueError('Rates, gaps and trims must be positive')
    if not arms or any(arm not in ARM_COLUMNS for arm in arms):
        raise ValueError('Arms must be chosen from left and right')
    output.parent.mkdir(parents=True, exist_ok=True)
    report = []
    with h5py.File(output, 'w') as h5:
        h5.attrs.update(format='factr2_next', rate_hz=hz, arms=list(arms),
                        exporter='hexfellow_deploy.next_export', schema_version=1)
        for run in map(Path, runs):
            samples, header = load_samples(run)
            for segment in resample(samples, hz, max_gap_s):
                first, last = int(round(trim_start_s*hz)), len(segment)-int(round(trim_end_s*hz))
                rows = segment[first:last]
                if len(rows) < max(2, min_seconds*hz):
                    continue
                name = f'ep_{len(report):04d}'
                episode = h5.create_group(name)
                episode.attrs.update(source_run=str(run.resolve()), backend=header['backend'],
                                     torque_source=header['torque_source'], rate_hz=hz,
                                     command_convention=header['command_convention'],
                                     source_first_row=int(rows[0]), source_last_row=int(rows[-1]))
                stamps = samples['t'][rows]
                for arm in arms:
                    columns = ARM_COLUMNS[arm]
                    for key, field in KEYS.items():
                        group = episode.create_group(f'{arm}_{key}')
                        group.create_dataset('data', data=samples[field][rows][:, columns])
                        group.create_dataset('timestamps', data=stamps)
                report.append(dict(episode=name, run=str(run), backend=header['backend'], rows=len(rows),
                                   seconds=len(rows)/hz, coverage={arm: coverage(samples, rows, arm) for arm in arms}))
    return report


def train_yaml(arms):
    keys = '\n'.join(f'    {key}: "{{arm}}_{key}"' for key in TRAIN_KEYS)
    return f'  arm_mode: both\n  arms: [{", ".join(arms)}]\n  keys:\n{keys}\n  history: 50'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path, help='Run directories containing next_samples.*')
    parser.add_argument('-o', '--output', type=Path, required=True, help='Output .h5 file')
    parser.add_argument('--hz', type=float, default=100., help='Export rate (default: %(default)s, as in FACTR 2)')
    parser.add_argument('--arms', nargs='+', choices=tuple(ARM_COLUMNS), default=['left', 'right'])
    parser.add_argument('--max-gap-s', type=float, default=.025,
                        help='Split episodes where no fresh sample exists for this long (default: %(default)s)')
    parser.add_argument('--min-seconds', type=float, default=1., help='Drop shorter episodes (default: %(default)s)')
    parser.add_argument('--trim-start-s', type=float, default=0., help='Drop the start of each episode')
    parser.add_argument('--trim-end-s', type=float, default=0., help='Drop the end of each episode')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    report = export(args.runs, args.output, hz=args.hz, arms=tuple(args.arms), max_gap_s=args.max_gap_s,
                    min_seconds=args.min_seconds, trim_start_s=args.trim_start_s,
                    trim_end_s=args.trim_end_s, overwrite=args.overwrite)
    if not report:
        print('No episodes exported: check that the runs recorded NEXT samples with torque.', file=sys.stderr)
        return 1
    total = sum(r['seconds'] for r in report)
    print(f'Wrote {len(report)} episode(s), {total:.1f} s at {args.hz:g} Hz -> {args.output}')
    for r in report:
        print(f"{r['episode']}: {r['seconds']:.1f} s from {r['run']} ({r['backend']})")
        for arm, cover in r['coverage'].items():
            ranges = ' '.join(f'{x:5.0f}' for x in cover['range_deg'])
            speeds = ' '.join(f'{x:5.0f}' for x in cover['max_speed_deg_s'])
            print(f'  {arm:5s} J1-J7 range deg  {ranges}\n        J1-J7 max deg/s {speeds}')
    print('\nfactr2_next train.yaml (data section):\n' + train_yaml(args.arms))
    return 0


if __name__ == '__main__':
    sys.exit(main())
