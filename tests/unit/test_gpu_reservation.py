import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.runners import gpu_reservation as module


@pytest.fixture
def reservation(monkeypatch, tmp_path):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-test')
    calls = []
    fake = SimpleNamespace(uint8='uint8', empty=lambda *a, **kw: calls.append('allocate') or object(),
        cuda=SimpleNamespace(empty_cache=lambda: calls.append('free'), OutOfMemoryError=MemoryError))
    guard = module.IdleGpuReservation('GPU-test', tmp_path/'events.jsonl', torch_module=fake)
    monkeypatch.setattr(guard, 'free_mib', lambda: 24000)
    return guard, calls


def test_release_before_worker_and_reserve_afterwards(reservation):
    guard, calls = reservation
    with guard.activate():
        def worker(timeout):
            assert guard.tensor is None
            assert calls == ['allocate', 'free']
            assert 0 < timeout <= 60
            return {'status': 'success'}
        assert module.run_with_reservation(worker, timeout=60, stage='training')['status'] == 'success'
        assert guard.tensor is not None
    assert module._active is None and guard.tensor is None
    assert calls == ['allocate', 'free', 'allocate', 'free']


def test_busy_gpu_waits_then_reserves_without_switching(reservation, monkeypatch):
    guard, calls = reservation
    samples = iter([4000, 24000])
    waits = []
    monkeypatch.setattr(guard, 'free_mib', lambda: next(samples))
    monkeypatch.setattr(module.time, 'sleep', waits.append)
    with guard.activate():
        assert guard.uuid == 'GPU-test' and guard.tensor is not None
    assert len(waits) == 1
    events = [json.loads(line)['state'] for line in guard.log_path.read_text().splitlines()]
    assert events[0] == 'waiting_for_memory'


def test_interrupt_does_not_reacquire_and_block_shutdown(reservation):
    guard, calls = reservation
    with pytest.raises(KeyboardInterrupt), guard.activate():
        def interrupted(timeout):
            raise KeyboardInterrupt
        module.run_with_reservation(interrupted, timeout=60, stage='evaluation')
    assert calls == ['allocate', 'free']
    assert module._active is None


def test_unenabled_is_noop():
    assert module.run_with_reservation(lambda timeout: timeout, timeout=12, stage='training') == 12


def test_preprocessing_keeps_reservation_until_worker_requests_gpu(reservation):
    guard, calls = reservation
    with guard.activate():
        def worker(timeout):
            assert guard.tensor is not None
            folder = Path(os.environ['SR_AGENT_GPU_HANDOFF'])
            assert module.service_worker_handoff() is True
            assert guard.tensor is not None
            (folder/'request').touch()
            assert module.service_worker_handoff() is True
            assert guard.tensor is None and (folder/'ready').exists()
            return {'status':'success'}
        module.run_with_reservation(worker, timeout=60, stage='training', defer_release=True)
        assert guard.tensor is not None
        assert 'SR_AGENT_GPU_HANDOFF' not in os.environ


def test_ordinary_worker_error_restores_idle_protection(reservation):
    guard, calls = reservation
    with guard.activate():
        def failed(timeout):
            raise RuntimeError('worker failed to start')
        with pytest.raises(RuntimeError, match='worker failed'):
            module.run_with_reservation(failed, timeout=60, stage='training')
        assert guard.tensor is not None
        assert calls == ['allocate', 'free', 'allocate']


def test_expired_reservation_is_bounded(reservation):
    guard, calls = reservation
    guard.deadline = 0
    with pytest.raises(TimeoutError):
        guard.hold()
    assert not calls


def test_invalid_timeout_does_not_release_reservation(reservation):
    guard, calls = reservation
    with guard.activate(), pytest.raises(ValueError):
        module.run_with_reservation(lambda _: None, timeout=float('nan'), stage='training')
        

def test_spawned_process_does_not_use_controller_reservation(reservation, monkeypatch):
    guard, calls = reservation
    with guard.activate():
        monkeypatch.setattr(module.os, 'getpid', lambda: guard.owner_pid + 1)
        assert module.run_with_reservation(lambda t: 'unreserved', timeout=10, stage='training') == 'unreserved'
        assert calls == ['allocate']
