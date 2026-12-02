#!/usr/bin/env python3
"""Read-only commissioning for the XM430/XC330 leader arms (left or right).

Only PING, READ and SYNC_READ instructions are sent. No torque/goal/config writes.
This tool does not command Hexfellow or turn encoder counts into calibrated angles.
"""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time

from arms import DEFAULT_IDS, ROBOT_JOINTS, SIDES, joint_by_id
from paths import RUNS

# Left-arm defaults kept for existing callers; other sides pass ids explicitly.
IDS = DEFAULT_IDS['left']
JOINTS = list(ROBOT_JOINTS['left'])
JOINT_BY_ID = joint_by_id(DEFAULT_IDS)


def signed(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


class Reader:
    def __init__(self, device, baud, *, positions_only=False, ids=IDS):
        ids = tuple(ids)
        if not ids or len(set(ids)) != len(ids) or not all(isinstance(i, int) and 0 <= i <= 252 for i in ids):
            raise ValueError('Servo IDs must be unique integers 0..252')
        self.ids = ids
        from dynamixel_sdk import PortHandler, PacketHandler, GroupSyncRead
        self.port = PortHandler(device)
        self.packet = PacketHandler(2.0)
        self.positions_only = positions_only
        self.low_latency = False
        try:
            if not self.port.openPort() or not self.port.setBaudRate(baud):
                raise RuntimeError(f"Cannot open {device} at {baud}; disconnect Wizard first.")
            # pyserial POSIX advisory exclusive lock; other software must cooperate.
            self.port.ser.exclusive = True
            # This Mac FTDI adapter buffers short replies for 16 ms by default.
            if positions_only and sys.platform == 'darwin' and Path(device).name == 'cu.usbserial-FTAAMPJG':
                self._set_receive_latency(1)
                self.low_latency = True
            self.start, self.length = (132, 4) if positions_only else (64, 83)
            self.group = GroupSyncRead(self.port, self.packet, self.start, self.length)
            for motor in self.ids:
                if not self.group.addParam(motor):
                    raise RuntimeError(f"Cannot add ID {motor}")
            if self.low_latency:
                # The first reads after opening can time out. Establish a fresh
                # sample before handing control to the live simulation loop.
                deadline = time.monotonic() + 1.
                while self.group.txRxPacket() != 0:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"No encoder response during startup on {device}")
        except BaseException:
            if self.port.ser is not None:
                self.close()
            raise

    def check(self, result, error, motor):
        if result != 0:
            raise RuntimeError(f"ID {motor}: {self.packet.getTxRxResult(result)}")
        # Bit 7 is a hardware alert; Wizard owns hardware health checks.
        # Lower bits indicate a failed instruction, so its data cannot be used.
        if error & 0x7f:
            raise RuntimeError(f"ID {motor}: {self.packet.getRxPacketError(error)}")

    def inventory(self):
        rows = []
        for motor in self.ids:
            model, result, error = self.packet.ping(self.port, motor)
            self.check(result, error, motor)
            row = dict(id=motor, model_number=model, joint=JOINT_BY_ID.get(motor))
            for name, addr, size in [("firmware", 6, 1), ("drive_mode", 10, 1),
                                     ("operating_mode", 11, 1), ("homing_offset", 20, 4)]:
                read = getattr(self.packet, f"read{size}ByteTxRx")
                value, result, error = read(self.port, motor, addr)
                self.check(result, error, motor)
                row[name] = signed(value, 32) if size == 4 else value
            rows.append(row)
        return rows

    def sample(self):
        start = time.monotonic()
        result = self.group.txRxPacket()
        if result != 0:
            raise RuntimeError(self.packet.getTxRxResult(result))
        rows = []
        for motor in self.ids:
            if not self.group.isAvailable(motor, self.start, self.length):
                raise RuntimeError(f"Missing fresh data for ID {motor}")
            get = lambda addr, size: self.group.getData(motor, addr, size)
            if self.positions_only:
                rows.append(dict(id=motor, position=signed(get(132, 4), 32)))
                continue
            rows.append(dict(id=motor, torque=get(64, 1), error=get(70, 1),
                position=signed(get(132, 4), 32), voltage_v=get(144, 2)/10,
                temperature_c=get(146, 1)))
        return dict(monotonic_s=time.monotonic(), read_duration_s=time.monotonic()-start,
                    motors=rows)

    def _set_receive_latency(self, value):
        import fcntl
        import struct
        # macOS IOSSDATALAT = _IOW('T', 0, unsigned long).
        fcntl.ioctl(self.port.ser.fileno(), 0x80085400, struct.pack('@L', value))

    def close(self):
        try:
            if self.low_latency:
                self._set_receive_latency(16)
                self.low_latency = False
        finally:
            self.port.closePort()


def reference(samples, inventory, side='left', ids=None):
    if side not in SIDES:
        raise ValueError(f'Unknown arm side: {side}')
    if len(samples) < 5 or samples[-1]['monotonic_s']-samples[0]['monotonic_s'] < .8:
        raise RuntimeError("Not enough recent samples to capture a reference")
    ids = tuple(ids or DEFAULT_IDS[side])
    positions = []
    for motor in ids:
        values = [row['position'] for s in samples for row in s['motors'] if row['id'] == motor]
        if len(values) != len(samples):
            raise RuntimeError(f"ID {motor}: missing from capture samples")
        if max(values)-min(values) > 12:
            raise RuntimeError(f"ID {motor}: arm moved during capture; hold still and retry")
        positions.append(statistics.median(values))
    return dict(schema_version=1, side=side, calibrated=False, ids=list(ids),
        captured_utc=datetime.now(timezone.utc).isoformat(), motor_inventory=inventory,
        reference_counts=positions, reference_joint_rad=None, signs=None,
        note='Raw stationary pose only. Identify physical pose and signs before mapping. '
             'Recheck reference after power cycling. Not a hardware deployment calibration.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', choices=SIDES, default='left',
                        help='Arm to read (default: %(default)s; left IDs 1..7, right IDs 11..17)')
    parser.add_argument('--ids', type=int, nargs=7, help='Override the seven J1..J7 servo IDs')
    parser.add_argument('--port', default='/dev/cu.usbserial-FTAAMPJG')
    parser.add_argument('--baud', type=int, default=1_000_000)
    parser.add_argument('--hz', type=float, default=20)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--capture', type=Path, help='Save stationary raw pose at end; not calibrated')
    parser.add_argument('--log', type=Path, help='New JSONL file (default: timestamped runs file)')
    args = parser.parse_args(argv)
    if not math.isfinite(args.hz) or not 1 <= args.hz <= 100:
        parser.error('--hz must be 1..100')
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be positive')
    if args.capture and (args.seconds < 2 or args.hz < 5):
        parser.error('capture needs at least 2 seconds and 5 Hz')
    if args.capture and args.capture.exists():
        parser.error('capture file already exists; use a new name')
    if args.log is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        args.log = RUNS/f'{args.side}_{stamp}.jsonl'
    args.log.parent.mkdir(parents=True, exist_ok=True)
    reader = None
    count = 0
    try:
        with args.log.open('x') as log:
            ids = tuple(args.ids or DEFAULT_IDS[args.side])
            reader = Reader(args.port, args.baud, ids=ids)
            inventory = reader.inventory()
            log.write(json.dumps(dict(kind='inventory', port=args.port, baud=args.baud,
                                      side=args.side, motors=inventory,
                                      hardware_checks='DYNAMIXEL Wizard'))+'\n')
            print(f'READ ONLY | hardware checks: DYNAMIXEL Wizard | IDs {list(ids)} -> {args.side} J1..J7', flush=True)
            print('Position = raw encoder counts; delta_deg = change since first sample, NOT robot angles.')
            print(f'Log: {args.log}', flush=True)
            start = time.monotonic()
            first = None
            window = deque()
            next_print = 0
            while time.monotonic()-start < args.seconds:
                tick = time.monotonic()
                sample = reader.sample()
                if first is None:
                    first = [r['position'] for r in sample['motors']]
                    for row in sample['motors']:
                        print(f"ID {row['id']}: {row['voltage_v']:.1f} V, "
                              f"{row['temperature_c']} C, torque={row['torque']}, error={row['error']}")
                log.write(json.dumps(dict(kind='sample', **sample))+'\n')
                log.flush()
                count += 1
                window.append(sample)
                while window[0]['monotonic_s'] < sample['monotonic_s']-1:
                    window.popleft()
                if tick >= next_print:
                    pos = [r['position'] for r in sample['motors']]
                    delta = [round((p-p0)*360/4096, 2) for p, p0 in zip(pos, first)]
                    print(f'counts={pos}  delta_deg={delta}', flush=True)
                    next_print = tick+.2
                time.sleep(max(0, 1/args.hz-(time.monotonic()-tick)))
            if args.capture:
                data = reference(list(window), inventory, args.side, ids)
                data['hardware_checks'] = 'DYNAMIXEL Wizard'
                with args.capture.open('x') as output:
                    json.dump(data, output, indent=2)
                print(f'Uncalibrated raw reference saved: {args.capture}')
            print(f'{count} fresh samples, {count/(time.monotonic()-start):.1f} Hz achieved')
        return 0
    except KeyboardInterrupt:
        print('\nStopped reading. No motor settings were changed.')
        return 130
    except Exception as exc:
        print(f'ERROR: {exc}\nStopped reading; no motor settings were changed.', file=sys.stderr)
        return 1
    finally:
        if reader is not None:
            reader.close()


if __name__ == '__main__':
    sys.exit(main())
