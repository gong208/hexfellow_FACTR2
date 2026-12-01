"""Synchronized free-motion samples for NEXT (FACTR 2) torque-model training.

The backend owns the plant, so it is the one process that sees, for each new
feedback sample, the measured arm state, the measured joint torque and the MIT
command that was active when that sample was taken. Recording is opt-in and
write-only: nothing here feeds back into control.

Each row holds one feedback sample, both arms in ``LEFT + RIGHT`` order:

    t              measured sample timestamp (monotonic s, same clock as control.jsonl)
    cmd_sequence   reference sequence of the MIT command active at ``t``
    q, qd          measured joint position (rad) and velocity (rad/s)
    tau            measured joint torque (Nm), see TORQUE_SOURCES
    q_cmd, qd_cmd  active MIT position / velocity targets
    tau_ff, kp, kd active MIT feedforward torque and gains

"Active" means the latest command the backend handed to the driver before the
sample was read (the same convention as factr2_next's recorder, which pairs each
observation with the latest published command). The simulator applies it on its
next physics step; hardware applies it after the SDK send.

Rows are raw little-endian float64 in ``next_samples.f64`` with a JSON header in
``next_samples.json``. A crash can at most truncate the final row.
"""
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from hexfellow_deploy.robot.joints import LEFT, RIGHT

ARM_JOINTS = LEFT + RIGHT
ARM_DOF = len(ARM_JOINTS)
SCALARS = ('t', 'cmd_sequence')
VECTORS = ('q', 'qd', 'tau', 'q_cmd', 'qd_cmd', 'tau_ff', 'kp', 'kd')
WIDTH = len(SCALARS) + ARM_DOF*len(VECTORS)
DATA_NAME, HEADER_NAME = 'next_samples.f64', 'next_samples.json'
MIT_FIELDS = {'q_cmd': 'position', 'qd_cmd': 'velocity', 'tau_ff': 'torque_ff', 'kp': 'kp', 'kd': 'kd'}
TORQUE_SOURCES = {
    'simulation': 'MuJoCo actuator_force: kp*(q_cmd-q)+kd*(qd_cmd-qd)+tau_ff after effort saturation',
    'hardware': 'Hexfellow SDK motor status "eff", mapped to model joint order and sign (effort_model_nm)',
}


def column_slices():
    """Column ranges of each named field inside a row."""
    result = {name: slice(i, i+1) for i, name in enumerate(SCALARS)}
    start = len(SCALARS)
    for name in VECTORS:
        result[name] = slice(start, start+ARM_DOF)
        start += ARM_DOF
    return result


def active_command(mit):
    """Freeze the fields of an accepted MitCommand that NEXT recording needs."""
    if tuple(mit.joint_names) != ARM_JOINTS:
        raise ValueError('NEXT recording requires MIT commands for both arms in LEFT+RIGHT order')
    return {name: np.array(getattr(mit, field), dtype=np.float64) for name, field in MIT_FIELDS.items()}


class NextSampleLog:
    """Bounded, non-blocking writer used inside the backend control loop."""

    def __init__(self, directory, *, backend, capacity=16384):
        if backend not in TORQUE_SOURCES:
            raise ValueError(f'Unknown NEXT torque source for backend {backend!r}')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.data_path, self.header_path = self.directory/DATA_NAME, self.directory/HEADER_NAME
        self.header = dict(schema_version=1, dtype='<f8', width=WIDTH, scalars=list(SCALARS),
                           vectors=list(VECTORS), joints=list(ARM_JOINTS), backend=backend,
                           torque_source=TORQUE_SOURCES[backend], command_convention=(
                               'latest MIT command handed to the driver before the sample was read'),
                           started_monotonic_s=time.monotonic(), rows=None, dropped_rows=None,
                           missing_torque_rows=None, closed=False)
        self._write_header()
        self._stream = self.data_path.open('wb')
        self._queue = queue.Queue(maxsize=capacity)
        self._last_t = None
        self.rows = self.dropped = self.missing_torque = 0
        self.error = None
        self._writer = threading.Thread(target=self._write, name='next-sample-recording', daemon=True)
        self._writer.start()

    def record(self, measured, effort_nm, command, sequence):
        """Queue one row per new feedback sample; never blocks the control loop.

        Returns True when a row was queued. Samples before the first accepted
        command, and repeats of the previous sample, are skipped.
        """
        if self.error:
            raise RuntimeError(f'NEXT sample recording failed: {self.error}')
        t = float(measured['timestamp_s'])
        if command is None or t == self._last_t:
            return False
        if effort_nm is None:
            tau = np.full(ARM_DOF, np.nan)
            self.missing_torque += 1
        else:
            tau = np.asarray(effort_nm, dtype=np.float64)
            if tau.shape != (ARM_DOF,):
                raise ValueError(f'NEXT torque sample must have {ARM_DOF} arm joints')
        row = np.concatenate((
            (t, float(sequence)),
            [measured['joint_positions'][n] for n in ARM_JOINTS],
            [measured['joint_velocities'][n] for n in ARM_JOINTS],
            tau, *(command[name] for name in MIT_FIELDS)))
        self._last_t = t
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1
            return False
        self.rows += 1
        return True

    def _write(self):
        try:
            last_flush = time.monotonic()
            while True:
                row = self._queue.get()
                if row is None:
                    break
                self._stream.write(row.astype('<f8').tobytes())
                if time.monotonic()-last_flush > .5:
                    self._stream.flush()
                    last_flush = time.monotonic()
        except Exception as error:
            self.error = f'{type(error).__name__}: {error}'
        finally:
            self._stream.flush()

    def close(self, timeout_s=5.):
        self._queue.put(None)
        self._writer.join(timeout_s)
        alive = self._writer.is_alive()
        if not alive:
            self._stream.close()
        self.header.update(rows=self.rows, dropped_rows=self.dropped, missing_torque_rows=self.missing_torque,
                           closed=not alive, error=self.error)
        self._write_header()
        return self.summary()

    def summary(self):
        return dict(path=str(self.data_path), rows=self.rows, dropped_rows=self.dropped,
                    missing_torque_rows=self.missing_torque, error=self.error)

    def _write_header(self):
        self.header_path.write_text(json.dumps(self.header, indent=2, allow_nan=False)+'\n')


def load_samples(directory):
    """Read a run's NEXT samples into ``{field: array}`` plus the header.

    Scalars are 1-D arrays; vector fields are ``(rows, 14)`` in ``LEFT + RIGHT``
    order. A trailing partial row (interrupted writer) is ignored.
    """
    directory = Path(directory)
    header = json.loads((directory/HEADER_NAME).read_text())
    if header.get('schema_version') != 1 or header.get('width') != WIDTH:
        raise ValueError(f'Unsupported NEXT sample header in {directory}')
    if header.get('joints') != list(ARM_JOINTS):
        raise ValueError('NEXT sample joint order differs from this checkout')
    raw = np.fromfile(directory/DATA_NAME, dtype='<f8')
    rows = raw[:len(raw)//WIDTH*WIDTH].reshape(-1, WIDTH)
    samples = {}
    for name, columns in column_slices().items():
        values = rows[:, columns]
        samples[name] = values[:, 0] if name in SCALARS else values
    return samples, header
