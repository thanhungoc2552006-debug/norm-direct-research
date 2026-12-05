"""Run the Colab Qwen ARC protocol on Modal, one training/evaluation run at a time."""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
from experiments.experiment_plan import PAPER_PROTOCOL, completed, load, plan, write_json

COMMIT = '7c9eeabe54cf94e2051632829019c86c4198b3df'
paper_image = os.environ.get('ARC_MODAL_PROTOCOL') == PAPER_PROTOCOL
SECRET_NAME = os.environ.get('ARC_MODAL_SECRET', 'norm-direct-credentials')
RESULTS_NAME = os.environ.get('ARC_RESULTS_VOLUME', 'norm-direct-results')
CACHE_NAME = os.environ.get('ARC_CACHE_VOLUME', 'norm-direct-hf-cache')
image = (modal.Image.debian_slim(python_version='3.10' if paper_image else '3.13')
    .apt_install('git', 'libgomp1')
    .run_commands(
        'git init /opt/polar',
        f'git -C /opt/polar fetch --depth=1 https://github.com/kcc-lion/polar.git {COMMIT}',
        'git -C /opt/polar checkout --detach FETCH_HEAD'))
if paper_image:
    image = (image.run_commands('cd /opt/polar && python -m pip install -r requirements.txt')
             .apt_install('build-essential'))
else:
    image = image.run_commands(
        'python -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128',
        'python -m pip install transformers==4.50.3 accelerate==1.6.0 datasets==3.5.0 '
        'huggingface-hub==0.30.1 numpy==2.2.4 evaluate==0.4.3 wandb==0.22.3 '
        '-e /opt/polar/peft -e /opt/polar/lm-evaluation-harness')
image = (image.run_commands('python -m pip check')
    .env({'PYTHONPATH': '/opt/polar:/opt/adapter_research', 'HF_HOME': '/hf_cache',
          'TOKENIZERS_PARALLELISM': 'false', 'WANDB_LOG_MODEL': 'false',
          'ARC_MODAL_PROTOCOL': PAPER_PROTOCOL if paper_image else '',
          'ARC_MODAL_SECRET': SECRET_NAME,
          'ARC_RESULTS_VOLUME': RESULTS_NAME, 'ARC_CACHE_VOLUME': CACHE_NAME,
          'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg'})
    .add_local_dir(HERE / 'norm_direct', '/opt/adapter_research/norm_direct', copy=True,
                   ignore=['**/__pycache__/**', '**/*.pyc'])
    .add_local_dir(HERE / 'experiments', '/opt/adapter_research/experiments', copy=True,
                   ignore=['**/__pycache__/**', '**/*.pyc'])
    .add_local_dir(HERE / 'checks', '/opt/adapter_research/checks', copy=True,
                   ignore=['**/__pycache__/**', '**/*.pyc'])
    .add_local_file(HERE / 'modal_app.py', '/opt/adapter_research/modal_app.py', copy=True))

app = modal.App('norm-direct-research')
results = modal.Volume.from_name(RESULTS_NAME, create_if_missing=True)
cache = modal.Volume.from_name(CACHE_NAME, create_if_missing=True)
credentials = modal.Secret.from_name(SECRET_NAME)
mounts = {'/results': results, '/hf_cache': cache}


@app.function(image=image, cpu=4, memory=16384, timeout=10800,
              volumes=mounts, secrets=[credentials], max_containers=1, scaledown_window=2)
def preflight(cfg):
    from experiments.modal_runner import prepare
    results.reload(); cache.reload()
    try:
        return prepare(cfg, Path('/results') / cfg['experiment'])
    finally:
        results.commit(); cache.commit()


@app.function(image=image, cpu=4, memory=8192, timeout=1200, max_containers=1,
              scaledown_window=2)
def checks():
    import subprocess
    import sys
    subprocess.run([sys.executable, '-m', 'checks.check_protocol'], cwd='/opt/adapter_research', check=True)
    subprocess.run([sys.executable, '-m', 'checks.check_normalized_lora'], cwd='/opt/adapter_research', check=True)
    return 'CPU numerical and protocol checks passed; no GPU allocated'


@app.function(image=image, gpu='H100!', cpu=8, memory=65536, timeout=82800,
              volumes=mounts, secrets=[credentials], max_containers=1,
              scaledown_window=2, retries=0)
def train_one(row, cfg):
    from experiments.modal_runner import execute
    results.reload(); cache.reload()
    try:
        return execute(row, cfg, Path('/results') / cfg['experiment'], results.commit)
    finally:
        results.commit(); cache.commit()


def wait_for_previous(root, previous):
    path = root.parent / previous['experiment'] / 'execution_state.json'
    while True:
        results.reload()
        state = json.loads(path.read_text(encoding='utf-8'))
        if state['experiment'] != previous['experiment']:
            raise ValueError(f'Unexpected experiment identity in {path}')
        if state['status'] == 'complete':
            if len(state['finished']) + len(state['skipped']) != previous['runs']:
                raise RuntimeError(f'Unexpected completed run count in {path}')
            return
        if state['status'] not in ('running', 'waiting'):
            raise RuntimeError(f'Previous experiment {previous["experiment"]} is {state["status"]}: '
                               f'{state.get("error", "")}')
        time.sleep(45)


@app.function(image=image, cpu=1, memory=2048, timeout=86400, volumes={'/results': results},
              max_containers=1, scaledown_window=2, retries=0)
def run_experiment(cfg):
    from experiments.modal_runner import report
    root = Path('/results') / cfg['experiment']
    results.reload()
    state_path = root / 'execution_state.json'
    state = {'experiment': cfg['experiment'], 'status': 'running', 'finished': [], 'skipped': []}
    previous = cfg.get('run_after')
    if previous:
        state.update(status='waiting', run_after=previous)
    write_json(state_path, state)
    results.commit()
    try:
        if previous:
            wait_for_previous(root, previous)
            state['status'] = 'running'
            write_json(state_path, state)
            results.commit()
        for row in plan(cfg):
            results.reload()
            previous = completed(root, row)
            if previous is not None:
                state['skipped'].append(previous.name)
            else:
                state['current'] = {key: row[key] for key in ('task', 'method', 'rank', 'seed')}
                if row['method'] == 'norm_direct':
                    state['current']['spectral_lambda'] = row['config']['spectral_lambda']
                    if 'spectral_target' in row['config']:
                        state['current']['spectral_target'] = row['config']['spectral_target']
                write_json(state_path, state)
                results.commit()
                receipt = train_one.with_options(gpu=cfg['runtime']['gpu'],
                    timeout=cfg['runtime']['timeout_seconds']).remote(row, cfg)
                state['finished'].append(receipt)
            results.reload()
            report(root)
            write_json(state_path, state)
            results.commit()
        state['status'] = 'complete'
        state.pop('current', None)
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        results.reload()
        write_json(state_path, state)
        results.commit()
    return state


@app.function(image=image, cpu=1, memory=2048, timeout=120, volumes={'/results': results},
              scaledown_window=2)
def status(cfg):
    from experiments.modal_runner import collect
    results.reload()
    root = Path('/results') / cfg['experiment']
    state = root / 'execution_state.json'
    return {'state': json.loads(state.read_text()) if state.is_file() else None,
            'results': collect(root), 'expected_runs': len(plan(cfg))}


@app.local_entrypoint()
def main(stage: str = 'plan', config: str = 'configs/arc_qwen_r8.json'):
    path = Path(config)
    cfg = load(path if path.is_absolute() else HERE / path)
    if stage != 'plan' and paper_image != (cfg['training'].get('protocol') == PAPER_PROTOCOL):
        raise ValueError('Run through launch.py to select the image for this protocol')
    runtime = cfg['runtime']
    if (runtime['secret_name'], runtime['results_volume'], runtime['cache_volume']) != (
            SECRET_NAME, RESULTS_NAME, CACHE_NAME):
        raise ValueError('Configured Modal storage/Secret differs from this entrypoint')
    if stage == 'plan':
        print('Experiment:', cfg['experiment'], '| GPU:', runtime['gpu'], '| sequential runs:', len(plan(cfg)))
        for row in plan(cfg):
            weight = f'lambda={row["config"]["spectral_lambda"]}' if row['method'] == 'norm_direct' else ''
            target = row['config'].get('spectral_target', '')
            print(row['task'], row['method'], f'r{row["rank"]}', f'seed{row["seed"]}',
                  f'{row["optimizer_steps"]} updates', 'alpha='+str(row['config']['alpha']), weight, target)
        return
    if stage == 'checks':
        print(checks.remote())
    elif stage == 'setup':
        print(json.dumps(preflight.remote(cfg), indent=2))
    elif stage == 'status':
        print(json.dumps(status.remote(cfg), indent=2))
    elif stage == 'train':
        print(json.dumps(preflight.remote(cfg), indent=2))
        call = run_experiment.spawn(cfg)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        receipt = HERE / 'run_receipts' / cfg['experiment'] / f'{stamp}.json'
        write_json(receipt, {'call_id': call.object_id, 'experiment': cfg['experiment'],
                             'resolved_specification': cfg})
        print('Submitted sequential experiment; call:', call.object_id, '| receipt:', receipt, flush=True)
        print(json.dumps(call.get(), indent=2))
    else:
        raise ValueError('Unknown experiment stage: ' + stage)
