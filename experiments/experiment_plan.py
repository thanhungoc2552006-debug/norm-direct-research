"""Explicit experiment planning; safe to use locally without ML dependencies."""
import hashlib
import itertools
import json
import math
import re
from copy import deepcopy
from pathlib import Path

SIZES = {'arc_challenge': {'train': 1119, 'validation': 299, 'test': 1172},
         'arc_easy': {'train': 2251, 'validation': 570, 'test': 2376},
         'social_iqa': {'train': 33410, 'validation': 1954},
         'openbookqa': {'train': 4957, 'validation': 500, 'test': 500},
         'boolq': {'train': 9427, 'validation': 3270}}
TASK_GROUPS = {'arc_challenge': 'ARC', 'arc_easy': 'ARC', 'social_iqa': 'SIQA',
               'openbookqa': 'OBQA', 'boolq': 'BoolQ'}
METHODS = {'lora', 'dora', 'polar', 'norm_direct'}
LLAMA_MODEL = 'meta-llama/Llama-2-7b-hf'
PAPER_PROTOCOL = 'polar-table2'
MODEL_IDS = {'Qwen/Qwen2.5-1.5B', LLAMA_MODEL}
SPECTRAL_TARGETS = {'delta-w1', 'a-raw', 'b-raw', 'a-normalized', 'b-normalized'}
EXPERIMENT_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
SOURCE_NAMES = (
    'experiments/train_eval.py',
    'experiments/adapter_norms.py',
    'experiments/projection.py',
    'experiments/probes.py',
    'experiments/experiment_plan.py',
    'experiments/modal_runner.py',
    'norm_direct/layer.py',
    'norm_direct/activation.py',
    'norm_direct/frobenius.py',
    'norm_direct/spectral.py',
    'norm_direct/controller.py',
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def valid_spectral_lambda(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def load(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    if not EXPERIMENT_NAME.fullmatch(cfg['experiment']):
        raise ValueError('Invalid experiment directory name')
    if 'run_after' in cfg:
        previous = cfg['run_after']
        if (not isinstance(previous, dict)
                or not isinstance(previous.get('experiment'), str)
                or not EXPERIMENT_NAME.fullmatch(previous['experiment'])
                or previous['experiment'] == cfg['experiment']
                or type(previous.get('runs')) is not int or previous['runs'] < 1):
            raise ValueError('run_after requires another experiment and its positive run count')
    for key, allowed in [('tasks', set(SIZES)), ('methods', METHODS), ('ranks', {8, 32})]:
        items = cfg[key]
        if not items or len(items) != len(set(items)) or not set(items) <= allowed:
            raise ValueError('Invalid unique ' + key)
    revisions = cfg.get('dataset_revisions')
    if revisions is not None and (
            not isinstance(revisions, dict) or revisions.keys() != set(cfg['tasks'])
            or any(not isinstance(rev, str) or not re.fullmatch(r'[a-f0-9]{40}', rev)
                   for rev in revisions.values())):
        raise ValueError('dataset_revisions must pin a commit for each selected task')
    if any(TASK_GROUPS[task] != 'ARC' for task in cfg['tasks']) and (
            revisions is None or cfg['training'].get('protocol') != PAPER_PROTOCOL):
        raise ValueError('Non-ARC tasks require pinned dataset revisions and the Table 2 protocol')
    if not cfg['seeds'] or len(set(cfg['seeds'])) != len(cfg['seeds']) or any(
            type(seed) is not int or seed < 0 for seed in cfg['seeds']):
        raise ValueError('Invalid seeds')
    for rank in cfg['ranks']:
        alpha = cfg['alpha_by_rank'][str(rank)]
        if type(alpha) is not int or alpha <= 0:
            raise ValueError('Each rank needs an explicit positive alpha')
    if 'spectral_lambdas' in cfg:
        values = cfg['spectral_lambdas']
        if cfg['methods'] != ['norm_direct']:
            raise ValueError('A spectral_lambda sweep requires Norm Direct only')
        if (not isinstance(values, list) or not values
                or not all(map(valid_spectral_lambda, values))
                or len(set(values)) != len(values)):
            raise ValueError('spectral_lambdas must be unique, finite positive numbers')
    if 'spectral_targets' in cfg:
        targets = cfg['spectral_targets']
        if cfg['methods'] != ['norm_direct']:
            raise ValueError('A spectral target sweep requires Norm Direct only')
        if (not isinstance(targets, list) or not targets
                or any(not isinstance(target, str) or target not in SPECTRAL_TARGETS for target in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError('spectral_targets must be unique factor targets')
    if 'spectral_conditions' in cfg:
        conditions = cfg['spectral_conditions']
        if cfg['methods'] != ['norm_direct'] or {'spectral_lambdas', 'spectral_targets'} & cfg.keys():
            raise ValueError('Explicit spectral conditions require Norm Direct without a Cartesian sweep')
        if (not isinstance(conditions, list) or not conditions
                or any(not isinstance(condition, dict) or condition.keys() != {'target', 'lambda'}
                       or not isinstance(condition['target'], str) or condition['target'] not in SPECTRAL_TARGETS
                       or not valid_spectral_lambda(condition['lambda']) for condition in conditions)
                or len({(item['target'], item['lambda']) for item in conditions}) != len(conditions)):
            raise ValueError('spectral_conditions must be unique spectral target/lambda pairs')
    runtime, train = cfg['runtime'], cfg['training']
    if type(runtime.get('cuda_expandable_segments', False)) is not bool:
        raise ValueError('cuda_expandable_segments must be a boolean')
    if runtime['max_parallel'] != 1:
        raise ValueError('This entrypoint executes one GPU run at a time')
    if not runtime['gpu'] or not runtime['secret_name']:
        raise ValueError('GPU and Modal Secret must be explicit')
    if not 0 < runtime['timeout_seconds'] <= 86400:
        raise ValueError('Invalid GPU timeout')
    if train['model_id'] not in MODEL_IDS or train.get('train_fraction', 1.) != 1.:
        raise ValueError('This experiment uses Qwen2.5-1.5B or Llama 2-7B and full benchmark train splits')
    if train.get('protocol') is not None and (
            train['protocol'] != PAPER_PROTOCOL or train['model_id'] != LLAMA_MODEL):
        raise ValueError('The PoLAR Table 2 protocol requires Llama 2-7B')
    for key in ('epochs', 'microbatch', 'gradient_accumulation', 'norm_every'):
        if type(train[key]) is not int or train[key] < 1:
            raise ValueError('Invalid training field: ' + key)
    if not train['wandb_entity'] or not train['wandb_project']:
        raise ValueError('An explicit W&B workspace and project are required')
    return cfg


def optimizer_steps(cfg, train_examples):
    microbatches = math.ceil(train_examples / cfg['microbatch'])
    accumulation = cfg['gradient_accumulation']
    if cfg.get('protocol') == PAPER_PROTOCOL:
        # Trainer 4.50.3 uses floor division when max_steps is left unset.
        return max(1, microbatches // accumulation) * cfg['epochs']
    return math.ceil(train_examples / (cfg['microbatch'] * accumulation)) * cfg['epochs']


def plan(cfg):
    rows = []
    if 'spectral_conditions' in cfg:
        conditions = [(item['target'], item['lambda']) for item in cfg['spectral_conditions']]
    else:
        conditions = itertools.product(cfg.get('spectral_targets', [None]),
                                      cfg.get('spectral_lambdas', [None]))
    for task, rank, seed, method, (target, weight) in itertools.product(
            cfg['tasks'], cfg['ranks'], cfg['seeds'], cfg['methods'], conditions):
        train = deepcopy(cfg['training'])
        train.update(rank=rank, seed=seed, alpha=cfg['alpha_by_rank'][str(rank)])
        if 'dataset_revisions' in cfg:
            train['dataset_revision'] = cfg['dataset_revisions'][task]
        if weight is not None:
            train['spectral_lambda'] = weight
        if target is not None:
            train['spectral_target'] = target
        steps = optimizer_steps(train, SIZES[task]['train'])
        rows.append({'task': task, 'rank': rank, 'seed': seed, 'method': method,
                     'optimizer_steps': steps, 'split_sizes': SIZES[task], 'config': train})
    return rows


def sources(directory):
    return {name: hashlib.sha256((Path(directory) / name).read_bytes()).hexdigest()
            for name in SOURCE_NAMES}


def completed(root, row):
    root = Path(root)
    for path in sorted(root.glob('full-*/run_config.json')):
        identity = json.loads(path.read_text(encoding='utf-8'))
        if (identity.get('config') == row['config'] and identity.get('task') == row['task']
                and identity.get('method') == row['method']
                and (path.parent / 'summary.json').is_file()
                and (path.parent / 'test/summary.json').is_file()
                and (path.parent / 'test/wandb_synced.json').is_file()):
            return path.parent
    return None


def collect(root):
    rows = []
    for path in sorted(Path(root).glob('full-*/summary.json')):
        folder = path.parent
        identity = json.loads((folder / 'run_config.json').read_text(encoding='utf-8'))
        cfg = identity['config']
        valid = json.loads(path.read_text(encoding='utf-8'))
        test_path = folder / 'test/summary.json'
        test = json.loads(test_path.read_text(encoding='utf-8')) if test_path.is_file() else {}
        rows.append({'task': identity['task'], 'method': identity['method'],
                     'rank': cfg['rank'], 'seed': cfg['seed'], 'model_id': cfg.get('model_id'),
                     'spectral_target': cfg.get('spectral_target', 'delta-w1')
                         if identity['method'] == 'norm_direct' else None,
                     'spectral_lambda': cfg.get('spectral_lambda') if identity['method'] == 'norm_direct' else None,
                     'run': folder.name,
                     'validation_acc': test.get('validation/acc', valid.get('validation/acc')),
                     'validation_acc_norm': valid.get('validation/acc_norm'),
                     'test_acc': test.get('test/acc'),
                     'test_acc_norm': test.get('test/acc_norm'),
                     'train_seconds': valid.get('runtime/train_seconds'),
                     'wandb_url': json.loads((folder / 'wandb.json').read_text())['url']})
    return rows
