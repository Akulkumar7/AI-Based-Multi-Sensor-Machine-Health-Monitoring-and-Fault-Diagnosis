"""Validated, bounded receiver for the ESP32 CSV telemetry stream."""
from collections import deque
import csv
from datetime import datetime, timezone
import io
import math
import threading
import time
import uuid

CSV_HEADER = ('timestamp_ms', 'motor_state', 'mpu_ok', 'ina_ok', 'ax_g', 'ay_g',
              'az_g', 'voltage_v', 'current_ma', 'power_mw', 'rpm')
MAX_LINE_BYTES = 512
MAX_SAMPLES = 300
MAX_RECORDING_ROWS = 50000
LIMITS = {
    'ax_g': (-32, 32), 'ay_g': (-32, 32), 'az_g': (-32, 32),
    'voltage_v': (0, 100), 'current_ma': (-100000, 100000),
    'power_mw': (-10000000, 10000000), 'rpm': (0, 1000000),
}


def parse_row(line):
    """Return a normalized row or raise ValueError for malformed telemetry."""
    if not isinstance(line, str) or len(line.encode('utf-8')) > MAX_LINE_BYTES:
        raise ValueError('CSV row is too long')
    try:
        cells = next(csv.reader(io.StringIO(line), strict=True))
    except (csv.Error, StopIteration):
        raise ValueError('Malformed CSV row') from None
    if len(cells) != len(CSV_HEADER):
        raise ValueError('Unexpected CSV column count')
    row = dict(zip(CSV_HEADER, (cell.strip() for cell in cells)))
    if row['motor_state'] not in {'OFF', 'ON', 'DONE'}:
        raise ValueError('Unknown motor state')
    try:
        row['timestamp_ms'] = int(row['timestamp_ms'])
        if row['timestamp_ms'] < 0:
            raise ValueError
        for name in ('mpu_ok', 'ina_ok'):
            row[name] = int(row[name])
            if row[name] not in (0, 1):
                raise ValueError
        for name in LIMITS:
            row[name] = float(row[name])
            low, high = LIMITS[name]
            if not math.isfinite(row[name]) or not low <= row[name] <= high:
                raise ValueError
    except (ValueError, OverflowError):
        raise ValueError('Invalid or out-of-range telemetry value') from None
    row['received_at'] = time.time()
    row['vibration_g'] = math.sqrt(row['ax_g'] ** 2 + row['ay_g'] ** 2 + row['az_g'] ** 2)
    return row


class TelemetryBuffer:
    def __init__(self, capacity=MAX_SAMPLES):
        self._samples = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._header_seen = False
        self._recording_active = False
        self._recording_rows = []
        self._recording_started_at = None
        self._recording_capped = False
        self._recording_label = None
        self._recording_session_id = None
        self._status = {'connected': False, 'state': 'disabled', 'message': 'Serial input is not configured.',
                        'invalid_rows': 0}

    def set_status(self, connected, state, message):
        with self._lock:
            self._status.update(connected=connected, state=state, message=message)

    def add_line(self, line):
        if line.strip() == ','.join(CSV_HEADER):
            with self._lock:
                self._header_seen = True
                self._status.update(state='streaming', message='CSV header received; waiting for sensor data.')
            return False
        with self._lock:
            if not self._header_seen:
                self._status['invalid_rows'] += 1
                return False
        try:
            row = parse_row(line)
        except ValueError:
            with self._lock:
                self._status['invalid_rows'] += 1
            return False
        with self._lock:
            self._samples.append(row)
            if self._recording_active:
                self._recording_rows.append(row)
                if len(self._recording_rows) >= MAX_RECORDING_ROWS:
                    self._recording_active = False
                    self._recording_capped = True
            self._status.update(connected=True, state='streaming', message='Receiving validated sensor data.')
        return True

    def start_recording(self, run_label):
        with self._lock:
            if self._recording_active or self._recording_rows:
                return False
            self._recording_rows = []
            self._recording_started_at = datetime.now(timezone.utc).isoformat()
            self._recording_label = run_label
            self._recording_session_id = uuid.uuid4().hex
            self._recording_capped = False
            self._recording_active = True
            return True

    def stop_recording(self):
        with self._lock:
            was_active = self._recording_active
            self._recording_active = False
            return was_active

    def clear_recording(self):
        with self._lock:
            if self._recording_active:
                return False
            self._recording_rows = []
            self._recording_started_at = None
            self._recording_capped = False
            self._recording_label = None
            self._recording_session_id = None
            return True

    def recording_snapshot(self):
        with self._lock:
            return {'active': self._recording_active, 'row_count': len(self._recording_rows),
                    'max_rows': MAX_RECORDING_ROWS, 'started_at': self._recording_started_at,
                    'capped': self._recording_capped, 'run_label': self._recording_label,
                    'session_id': self._recording_session_id}

    def completed_recording_rows(self):
        with self._lock:
            if self._recording_active:
                raise RuntimeError('Stop the recording before downloading it.')
            return (list(self._recording_rows), self._recording_started_at,
                    self._recording_label, self._recording_session_id)

    def snapshot(self):
        with self._lock:
            samples = list(self._samples)
            status = dict(self._status)
        status['sample_count'] = len(samples)
        status['latest_age_s'] = (max(0, time.time() - samples[-1]['received_at']) if samples else None)
        return {'status': status, 'latest': samples[-1] if samples else None, 'samples': samples,
                'recording': self.recording_snapshot()}


def start_serial_receiver(buffer, port, baud=115200):
    """Start a daemon reconnect loop; pyserial is imported only when enabled."""
    def run():
        import serial
        while True:
            try:
                buffer.set_status(False, 'connecting', f'Opening {port} at {baud} baud…')
                with serial.Serial(port, baudrate=baud, timeout=1) as device:
                    buffer.set_status(True, 'awaiting_header', 'Port open; waiting for the ESP32 CSV header.')
                    while True:
                        raw = device.readline(MAX_LINE_BYTES + 1)
                        if not raw:
                            continue
                        if len(raw) > MAX_LINE_BYTES or not raw.endswith(b'\n'):
                            buffer.add_line('x' * (MAX_LINE_BYTES + 1))
                            continue
                        try:
                            line = raw.decode('ascii').strip()
                        except UnicodeDecodeError:
                            buffer.add_line('x' * (MAX_LINE_BYTES + 1))
                            continue
                        buffer.add_line(line)
            except Exception as exc:
                buffer.set_status(False, 'disconnected', f'Serial unavailable: {exc}. Check the port and cable.')
                time.sleep(2)

    thread = threading.Thread(target=run, name='esp32-serial-receiver', daemon=True)
    thread.start()
    return thread
