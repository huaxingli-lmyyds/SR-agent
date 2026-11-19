"""Opt-in idle VRAM reservation for a serial, single-GPU experiment.

This is cooperative protection, not device exclusivity. Only the controller
owns the reservation; spawned training/evaluation workers never inherit it.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

_active = None


class IdleGpuReservation:
    def __init__(self, gpu_uuid, log_path, *, reserve_mib=20480,
                 max_wall_seconds=432000, poll_seconds=30, torch_module=None):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != gpu_uuid or not gpu_uuid.startswith('GPU-'):
            raise ValueError('Reservation requires one explicitly selected GPU UUID')
        if reserve_mib <= 0 or max_wall_seconds <= 0 or poll_seconds <= 0:
            raise ValueError('Reservation limits must be positive')
        self.uuid = gpu_uuid
        self.log_path = Path(log_path)
        self.reserve_mib = reserve_mib
        self.deadline = time.monotonic() + max_wall_seconds
        self.poll_seconds = poll_seconds
        self.torch = torch_module
        self.tensor = None
        self.held_since = None
        self.reserved_seconds = 0.0
        self.owner_pid = os.getpid()

    def event(self, state, **extra):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('a') as stream:
            stream.write(json.dumps({'timestamp': datetime.now(timezone.utc).isoformat(),
                'state': state, 'gpu_uuid': self.uuid, 'pid': self.owner_pid,
                'reserve_mib': self.reserve_mib, **extra}) + '\n')

    def free_mib(self):
        result = subprocess.run(['nvidia-smi', '-i', self.uuid,
            '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True, timeout=15)
        return int(result.stdout.strip())

    def wait_free(self, deadline=None):
        limit = min(self.deadline, deadline) if deadline is not None else self.deadline
        while True:
            if time.monotonic() >= limit:
                raise TimeoutError('GPU reservation reached campaign wall-time limit')
            free = self.free_mib()
            if free >= self.reserve_mib + 256:
                return
            self.event('waiting_for_memory', free_mib=free)
            time.sleep(min(self.poll_seconds, max(0, limit - time.monotonic())))

    def hold(self):
        if self.tensor is not None:
            return
        if self.torch is None:
            import torch
            self.torch = torch
        while self.tensor is None:
            self.wait_free()
            try:
                self.tensor = self.torch.empty(self.reserve_mib * 1024 * 1024,
                    dtype=self.torch.uint8, device='cuda:0')
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                self.event('reservation_race_wait')
                time.sleep(self.poll_seconds)
        self.held_since = time.monotonic()
        self.event('reserved')

    def release(self):
        if self.tensor is not None:
            self.tensor = None
            self.torch.cuda.empty_cache()
            self.reserved_seconds += time.monotonic() - self.held_since
            self.held_since = None
            self.event('released', cumulative_reserved_seconds=self.reserved_seconds)

    @contextmanager
    def activate(self):
        global _active
        if _active is not None:
            raise RuntimeError('A GPU reservation is already active')
        self.hold()
        _active = self
        try:
            yield self
        finally:
            _active = None
            self.release()
            self.event('closed', cumulative_reserved_seconds=self.reserved_seconds)

    def run_stage(self, call, *, timeout, stage, defer_release=False):
        if timeout is not None and (isinstance(timeout, bool) or
                not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError('Stage timeout must be a finite positive number')
        started = time.monotonic()
        if not defer_release:
            self.release()
            self.wait_free()
        remaining = None if timeout is None else timeout - (time.monotonic() - started)
        if remaining is not None and remaining <= 0:
            self.hold()
            raise TimeoutError('GPU wait consumed the stage time budget')
        self.event('stage_started', stage=stage)
        # On an interruption, let the owner unwind instead of waiting to reserve.
        try:
            result = call(remaining)
        except Exception:
            self.event('stage_raised', stage=stage)
            self.hold()
            raise
        self.event('stage_finished', stage=stage)
        self.hold()
        return result


def run_with_reservation(call, *, timeout, stage, defer_release=False):
    if _active is None or _active.owner_pid != os.getpid():
        return call(timeout)
    if not defer_release:
        return _active.run_stage(call, timeout=timeout, stage=stage)
    with tempfile.TemporaryDirectory(prefix='sr-gpu-handoff-') as folder:
        previous = os.environ.get('SR_AGENT_GPU_HANDOFF')
        os.environ['SR_AGENT_GPU_HANDOFF'] = folder
        Path(folder, 'owner').write_text(str(os.getpid()))
        try:
            return _active.run_stage(call, timeout=timeout, stage=stage, defer_release=True)
        finally:
            if previous is None:
                os.environ.pop('SR_AGENT_GPU_HANDOFF', None)
            else:
                os.environ['SR_AGENT_GPU_HANDOFF'] = previous


def service_worker_handoff(deadline=None):
    folder = os.environ.get('SR_AGENT_GPU_HANDOFF')
    if _active is None or _active.owner_pid != os.getpid() or not folder:
        return False
    path = Path(folder)
    if (path/'request').exists() and not (path/'ready').exists():
        _active.release()
        _active.wait_free(deadline=deadline)
        (path/'ready').write_text('ready')
        _active.event('worker_ready_handoff')
    return True


def request_worker_gpu():
    """Called immediately before model tensors move onto the device."""
    folder = os.environ.get('SR_AGENT_GPU_HANDOFF')
    if not folder:
        return
    path = Path(folder)
    owner = int((path/'owner').read_text())
    if owner == os.getpid():
        return
    (path/'request').touch()
    while not (path/'ready').exists():
        os.kill(owner, 0)  # Fail rather than hang if the controller disappeared.
        time.sleep(0.1)
