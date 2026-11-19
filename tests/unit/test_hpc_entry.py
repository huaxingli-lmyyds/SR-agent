import pytest

from scripts.hpc.run_system import allocated_gpu


def test_uses_allocated_physical_gpu_even_with_cuda_ordinal_remapping():
    rows = [{'index':5,'uuid':'GPU-five','free_mib':23000,'utilization':0},
            {'index':0,'uuid':'GPU-zero','free_mib':23000,'utilization':0}]
    env = {'SLURM_JOB_ID':'123','SLURM_JOB_GPUS':'5','CUDA_VISIBLE_DEVICES':'0'}
    assert allocated_gpu(env,rows)['uuid'] == 'GPU-five'


@pytest.mark.parametrize('changes', [
    {'SLURM_JOB_ID':''}, {'SLURM_JOB_GPUS':'0,1'},
    {'SLURM_JOB_GPUS':'9'}, {'CUDA_VISIBLE_DEVICES':'3'},
    {'CUDA_VISIBLE_DEVICES':''},
])
def test_rejects_missing_or_conflicting_allocation(changes):
    env = {'SLURM_JOB_ID':'123','SLURM_JOB_GPUS':'0','CUDA_VISIBLE_DEVICES':'0',**changes}
    with pytest.raises(ValueError):
        allocated_gpu(env,[{'index':0,'uuid':'GPU-zero','free_mib':23000,'utilization':0}])


def test_busy_allocation_does_not_switch_to_an_unallocated_idle_gpu():
    env = {'SLURM_JOB_ID':'123','SLURM_JOB_GPUS':'0','CUDA_VISIBLE_DEVICES':'0'}
    with pytest.raises(RuntimeError, match='busy'):
        allocated_gpu(env,[{'index':0,'uuid':'GPU-zero','free_mib':4000,'utilization':60},
            {'index':5,'uuid':'GPU-five','free_mib':23000,'utilization':0}])
