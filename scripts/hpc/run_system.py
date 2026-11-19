"""Run current project code within one Slurm GPU allocation and Apptainer.

Submit from the shared project directory. SR_AGENT_CHECK_ONLY=1 validates the
runtime without starting HPO. Each allocation writes to its own results folder.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]


def allocated_gpu(env, rows):
    assigned = env.get('SLURM_JOB_GPUS', '').strip()
    visible = env.get('CUDA_VISIBLE_DEVICES', '').strip()
    if not env.get('SLURM_JOB_ID') or not assigned or ',' in assigned:
        raise ValueError('Exactly one Slurm GPU allocation is required')
    matches = [r for r in rows if assigned in {str(r['index']), r['uuid']}]
    if len(matches) != 1:
        raise ValueError('Cannot map allocated GPU to a unique UUID')
    row = matches[0]
    if visible not in {assigned, '0', row['uuid']}:
        raise ValueError('CUDA visibility does not match the single allocation')
    if row['free_mib'] < 20000 or row['utilization'] > 10:
        raise RuntimeError('Allocated GPU is busy; inspect Slurm resource accounting before training')
    return row


def main():
    if not os.environ.get('APPTAINER_CONTAINER'):
        raise RuntimeError('This entry point requires Apptainer')
    if os.environ.get('CONDA_DEFAULT_ENV') != 'agent':
        raise RuntimeError('Activate conda agent first')
    query = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=20)
    rows = []
    for line in query.stdout.splitlines():
        index, uuid, free, util = (v.strip() for v in line.split(','))
        rows.append({'index':int(index), 'uuid':uuid, 'free_mib':int(free), 'utilization':int(util)})
    gpu = allocated_gpu(os.environ, rows)
    original_visible = os.environ['CUDA_VISIBLE_DEVICES']
    # Same allocated device, expressed as the UUID required by benchmark locks.
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    sys.path.insert(0, str(PROJECT))
    os.chdir(PROJECT)
    from dotenv import load_dotenv
    load_dotenv(PROJECT/'.env')
    config = Path(os.environ.get('SR_AGENT_CONFIG', str(PROJECT/'configs/experiments/system_ecapa_vox1_seed11_full.json')))
    protocol = Path(os.environ.get('SR_AGENT_PROTOCOL_DIR', str(PROJECT/'results/system_seed11_direct_protected_v2_20261116/inputs')))
    data = PROJECT/'datasets/voxceleb1'
    for path in [config, data, protocol/'validation_pairs.txt', protocol/'test_pairs.txt']:
        if not path.exists():
            raise FileNotFoundError(f'Required input does not exist: {path}')
    import torch
    assert torch.cuda.device_count() == 1, 'Expected one visible GPU'
    x = torch.randn(128, 128, device='cuda', dtype=torch.bfloat16)
    assert bool(torch.isfinite(x @ x).all()), 'BF16 CUDA check failed'
    del x
    torch.cuda.empty_cache()
    from scripts.experiments import run_hpo_benchmark as benchmark
    output = PROJECT/'results'/f"slurm_system_seed11_{os.environ['SLURM_JOB_ID']}"
    output.mkdir(parents=True, exist_ok=False)
    metadata = {'job_id':os.environ['SLURM_JOB_ID'], 'node':socket.gethostname(),
        'gpu':gpu, 'original_cuda_visible_devices':original_visible,
        'container':os.environ['APPTAINER_CONTAINER'], 'python':sys.executable,
        'conda_env':os.environ['CONDA_DEFAULT_ENV'], 'data_folder':str(data),
        'bf16_check':True, 'check_only':os.environ.get('SR_AGENT_CHECK_ONLY') == '1'}
    benchmark.write_json(output/'allocation.json', metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    if metadata['check_only']:
        print('Runtime checks passed; no training or LLM requests were started.', flush=True)
        return 0
    code = benchmark.main(['--config',str(config),'--output-dir',str(output),
        '--data-folder',str(data),'--validation-pairs',str(protocol/'validation_pairs.txt'),
        '--test-pairs',str(protocol/'test_pairs.txt'),'--only','system','--seeds','11'])
    if code:
        return code
    return benchmark.main(['--output-dir',str(output),'--evaluate-test'])


if __name__ == '__main__':
    raise SystemExit(main())
