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


def allocated_gpus(env, rows, expected_count):
    assigned = env.get('SLURM_JOB_GPUS', '').strip().split(',')
    if not env.get('SLURM_JOB_ID') or len(assigned) != expected_count:
        raise ValueError('Slurm GPU allocation does not match the training configuration')
    allocated = []
    for token in assigned:
        matches = [r for r in rows if token in {str(r['index']), r['uuid']}]
        if len(matches) != 1 or matches[0] in allocated:
            raise ValueError('Cannot map allocated GPU to a unique UUID')
        allocated.append(matches[0])
    visible = env.get('CUDA_VISIBLE_DEVICES', '').strip().split(',')
    if visible not in (assigned, [str(i) for i in range(expected_count)],
                       [r['uuid'] for r in allocated]):
        raise ValueError('CUDA visibility does not match the Slurm allocation')
    for row in allocated:
        if row['free_mib'] < 20000 or row['utilization'] > 10:
            raise RuntimeError(f"Allocated GPU {row['index']} is busy; inspect Slurm resource accounting before training")
    return allocated


def allocated_gpu(env, rows):
    return allocated_gpus(env, rows, 1)[0]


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
    config = Path(os.environ.get('SR_AGENT_CONFIG', str(PROJECT/'configs/experiments/system_ecapa_vox1_seed11_full.json')))
    cfg = json.loads(config.read_text())
    devices = cfg.get('ddp_devices') or [0]
    if not isinstance(devices, list) or devices != list(range(len(devices))):
        raise ValueError('Slurm entry requires contiguous local DDP ranks starting at zero')
    gpus = allocated_gpus(os.environ, rows, len(devices))
    original_visible = os.environ['CUDA_VISIBLE_DEVICES']
    # Same allocated device, expressed as the UUID required by benchmark locks.
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(gpu['uuid'] for gpu in gpus)
    sys.path.insert(0, str(PROJECT))
    os.chdir(PROJECT)
    variant = os.environ.get('SR_AGENT_VARIANT', 'system')
    if variant not in {'system', 'rule', 'tpe_successive_halving'}:
        raise ValueError(f'Unsupported Slurm comparison group: {variant}')
    if variant == 'system':
        from dotenv import load_dotenv
        load_dotenv(os.environ.get('SR_AGENT_ENV_FILE', PROJECT/'.env'))
    protocol = Path(os.environ.get('SR_AGENT_PROTOCOL_DIR', str(PROJECT/'results/system_seed11_direct_protected_v2_20261116/inputs')))
    data = Path(os.environ.get('SR_AGENT_DATA', PROJECT/'datasets/voxceleb1'))
    for path in [config, data, protocol/'validation_pairs.txt', protocol/'test_pairs.txt']:
        if not path.exists():
            raise FileNotFoundError(f'Required input does not exist: {path}')
    import torch
    if torch.cuda.device_count() != len(devices):
        raise RuntimeError('Visible CUDA devices differ from allocation')
    for device in devices:
        x = torch.randn(128, 128, device=f'cuda:{device}', dtype=torch.bfloat16)
        if not bool(torch.isfinite(x @ x).all()):
            raise RuntimeError(f'BF16 CUDA check failed on local device {device}')
        del x
    torch.cuda.empty_cache()
    from scripts.experiments import run_hpo_benchmark as benchmark
    output = Path(os.environ.get('SR_AGENT_OUTPUT_DIR',
        PROJECT/'results'/f"slurm_{variant}_seed11_{os.environ['SLURM_JOB_ID']}"))
    output.mkdir(parents=True, exist_ok=True)
    metadata = {'job_id':os.environ['SLURM_JOB_ID'], 'node':socket.gethostname(),
        'gpus':gpus, **({'gpu':gpus[0]} if len(gpus) == 1 else {}),
        'original_cuda_visible_devices':original_visible,
        'container':os.environ['APPTAINER_CONTAINER'], 'python':sys.executable,
        'conda_env':os.environ['CONDA_DEFAULT_ENV'], 'data_folder':str(data),
        'variant': variant, 'gpu_name': torch.cuda.get_device_name(),
        'bf16_check':True, 'check_only':os.environ.get('SR_AGENT_CHECK_ONLY') == '1'}
    benchmark.write_json(output/f"allocation-{os.environ['SLURM_JOB_ID']}.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    if metadata['check_only']:
        print('Runtime checks passed; no training or LLM requests were started.', flush=True)
        return 0
    if (output/'benchmark_plan.json').exists():
        code = benchmark.main(['--resume','--output-dir',str(output)])
    else:
        code = benchmark.main(['--config',str(config),'--output-dir',str(output),
        '--data-folder',str(data),'--validation-pairs',str(protocol/'validation_pairs.txt'),
        '--test-pairs',str(protocol/'test_pairs.txt'),'--only',variant,'--seeds','11'])
    if code:
        return code
    return benchmark.main(['--output-dir',str(output),'--evaluate-test'])


if __name__ == '__main__':
    raise SystemExit(main())
