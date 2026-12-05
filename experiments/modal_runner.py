"""Platform adapter around the unchanged Colab training and evaluation runner."""
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .experiment_plan import (
    LLAMA_MODEL, PAPER_PROTOCOL, SIZES, TASK_GROUPS, collect, completed, plan, sources, write_json,
)

RUNNER = Path(__file__).resolve().parents[1]


def runtime_env(cfg):
    train = cfg['training']
    if not os.environ.get('WANDB_API_KEY', '').strip():
        raise ValueError('Modal Secret must contain WANDB_API_KEY')
    env = dict(os.environ, WANDB_ENTITY=train['wandb_entity'],
               WANDB_PROJECT=train['wandb_project'], WANDB_MODE='online',
               WANDB_BASE_URL='https://api.wandb.ai', WANDB_LOG_MODEL='false',
               PYTHONPATH=f'/opt/polar:{RUNNER}', TOKENIZERS_PARALLELISM='false')
    for key in ('WANDB_RUN_ID', 'WANDB_RESUME', 'WANDB_DISABLED', 'WANDB_IDENTITY_TOKEN_FILE'):
        env.pop(key, None)
    if cfg['runtime'].get('cuda_expandable_segments', False):
        env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    return env


def verify_wandb(cfg):
    import wandb
    env = runtime_env(cfg)
    api = wandb.Api(api_key=env['WANDB_API_KEY'], overrides={'base_url': env['WANDB_BASE_URL']})
    viewer = api.viewer
    expected = cfg['runtime']['expected_wandb_username']
    if viewer.username != expected:
        raise ValueError(f'Modal W&B key authenticates {viewer.username!r}; expected {expected!r}')
    entity = cfg['training']['wandb_entity']
    if entity not in {viewer.username, viewer.entity, *viewer.teams}:
        raise ValueError(f'W&B workspace {entity!r} is unavailable to {expected!r}')
    return {'username': viewer.username, 'entity': entity,
            'project': cfg['training']['wandb_project']}


def prepare(cfg, root):
    import torch
    from huggingface_hub import snapshot_download
    from .train_eval import PAPER_TASKS, benchmark_task, load_tokenizer, prepare_data, training_split
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    entrypoint = RUNNER / 'modal_app.py'
    identity = {'experiment': cfg, 'source_sha256': sources(RUNNER),
                'entrypoint_sha256': hashlib.sha256(entrypoint.read_bytes()).hexdigest()}
    lock = root / 'experiment_lock.json'
    if lock.is_file() and json.loads(lock.read_text()) != identity:
        raise ValueError('Experiment configuration or source changed; use a new experiment name')
    if str(torch.__version__) != cfg['training']['torch_build']:
        raise ValueError('PyTorch build differs from the inherited Colab environment')
    account = verify_wandb(cfg)
    manifests = {}
    train = cfg['training']
    task_configs = {row['task']: row['config'] for row in plan(cfg)}
    for task, resolved in task_configs.items():
        benchmark = benchmark_task(resolved, task)
        selected, ids = training_split(benchmark, resolved)
        if len(selected) != SIZES[task]['train']:
            raise ValueError('Full training split was not selected')
        if task in PAPER_TASKS:
            tokenizer = load_tokenizer(resolved, training=True)
            sample = prepare_data(benchmark, tokenizer, resolved, selected.select(range(8)))
            if any(not item['labels'] for item in sample):
                raise ValueError(f'{task}: blank training labels')
        manifests[task] = ids
    if train['model_id'] == LLAMA_MODEL:
        path = Path(snapshot_download(train['model_id'], revision=train['model_revision'],
            allow_patterns=['config.json', 'generation_config.json', 'model*.safetensors*',
                            'tokenizer*', 'special_tokens_map.json']))
        index = json.loads((path / 'model.safetensors.index.json').read_text(encoding='utf-8'))
        missing = sorted(name for name in set(index['weight_map'].values()) if not (path / name).is_file())
        if missing:
            raise FileNotFoundError(f'Missing Llama 2 checkpoint shards: {missing}')
        load_tokenizer(train, training=train.get('protocol') == PAPER_PROTOCOL)
    else:
        snapshot_download(train['model_id'], revision=train['model_revision'])
    write_json(lock, identity)
    write_json(root / 'preflight.json', {'wandb': account, 'splits': {
        task: {split: len(ids) for split, ids in values.items()}
        for task, values in manifests.items()}})
    for task, ids in manifests.items():
        write_json(root / 'split_ids' / f'{task}.json', ids)
    snapshot = root / 'source'
    snapshot.mkdir(exist_ok=True)
    for name in sources(RUNNER):
        dest = snapshot / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RUNNER / name, dest)
    shutil.copy2(entrypoint, snapshot / entrypoint.name)
    return {'wandb': account, 'runs': len(plan(cfg)), 'root': str(root)}


def execute(row, cfg, root, commit):
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError('Exactly one GPU is required')
    name = torch.cuda.get_device_name(0)
    if cfg['runtime']['gpu'].startswith('H100') and 'H100' not in name:
        raise ValueError('A fixed H100 was requested for comparable training times')
    if str(torch.__version__) != cfg['training']['torch_build']:
        raise ValueError('Unexpected PyTorch build')
    verify_wandb(cfg)
    root = Path(root)
    condition = f'r{row["rank"]}-s{row["seed"]}'
    if 'spectral_lambdas' in cfg or 'spectral_conditions' in cfg:
        condition += f'-lam{row["config"]["spectral_lambda"]}'
    if 'spectral_target' in row['config']:
        condition += f'-penalty-{row["config"]["spectral_target"]}'
    config_path = root / 'resolved' / row['task'] / f'{condition}.json'
    write_json(config_path, row['config'])
    key = f'{row["task"]}-{row["method"]}-{condition}'
    hardware = {'gpu_requested': cfg['runtime']['gpu'], 'gpu_actual': name,
                'gpu_bytes': torch.cuda.get_device_properties(0).total_memory,
                'python': platform.python_version(), 'torch': str(torch.__version__),
                'modal_task_id': os.environ.get('MODAL_TASK_ID')}
    write_json(root / 'executions' / f'{key}.json', {'plan': row, 'hardware': hardware})
    env = runtime_env(cfg)
    command = [sys.executable, '-m', 'experiments.train_eval', '--config', str(config_path),
               '--output', str(root), '--task', row['task'], '--method', row['method']]
    for phase, args in [('train-validation', command), ('test', [*command, '--test'])]:
        write_json(root / 'executions' / f'{key}-{phase}.json', {'argv': args, 'status': 'running'})
        commit()
        try:
            subprocess.run(args, env=env, cwd=RUNNER, check=True)
        except subprocess.CalledProcessError as exc:
            write_json(root / 'executions' / f'{key}-{phase}.json',
                       {'argv': args, 'status': 'failed', 'returncode': exc.returncode})
            commit()
            raise
        write_json(root / 'executions' / f'{key}-{phase}.json', {'argv': args, 'status': 'complete'})
        commit()
    folder = completed(root, row)
    if folder is None:
        raise RuntimeError('Run returned without complete validation/test and W&B synchronization')
    return {'run': folder.name, 'hardware': hardware}





def report(root):
    rows = collect(root)
    write_json(Path(root) / 'comparison.json', rows)
    if rows:
        with (Path(root) / 'comparison.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows
