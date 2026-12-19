"""Train and evaluate matched adapter experiments."""

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from fractions import Fraction
from functools import partial
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from peft.tuners.polar.layer import PoLARLinear
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)

from norm_direct.controller import NormalizedController
from norm_direct.frobenius import factor_norms
from norm_direct.layer import NORMALIZED_METHODS, install_forward
from norm_direct.spectral import SpectralPenalty

from .experiment_plan import sources
from .projection import capture_targets, module_key, project_to_targets
from .probes import batch_fingerprint, optimizer_probe


LEARNED_NORM = 'learned_norm_ab'


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows, append=False):
    if not rows:
        return
    header = not append or not path.exists()
    with path.open('a' if append else 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if header:
            writer.writeheader()
        writer.writerows(rows)


def attach_adapter(model, method, cfg):
    adapter = LoraConfig(r=cfg['rank'], lora_alpha=cfg['alpha'],
                         lora_dropout=cfg['dropout'], target_modules=cfg['targets'],
                         bias='none', task_type='CAUSAL_LM', init_lora_weights=True,
                         use_dora=method == 'dora',
                         adapter_name='lora' if method in ('fixed_f', LEARNED_NORM, *NORMALIZED_METHODS) else method,
                         parameterize_S='identity')
    if method == 'polar':
        adapter._register_custom_module({torch.nn.Linear: partial(
            PoLARLinear, parameterization_lora_S='identity')})
    model = get_peft_model(model, adapter, autocast_adapter_dtype=True)
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.dtype != torch.float32:
            parameter.data = parameter.data.float()
    return model


class AdapterFactors:
    def __init__(self, name, module):
        self.name = name
        adapter, = module.active_adapters
        self.A, self.B = module.lora_A[adapter].weight, module.lora_B[adapter].weight
        self.S = module.lora_S[adapter].weight if hasattr(module, 'lora_S') else None
        self.gamma = float(module.scaling[adapter])
        self.base = module.get_base_layer().weight


def select_factors(model, targets):
    factors = [AdapterFactors(name, module) for name, module in model.named_modules()
               if name.rsplit('.', 1)[-1] in targets and hasattr(module, 'lora_A')]
    counts = {target: sum(f.name.endswith('.' + target) for f in factors) for target in targets}
    if any(count != model.config.num_hidden_layers for count in counts.values()):
        raise ValueError(f'Unexpected adapter module coverage: {counts}')
    return factors


def landing_callback(strength):
    from callbacks.landing_callback import LandingProjectionCallback

    class FactorizedLanding(LandingProjectionCallback):
        # Associative form of the paper implementation's skew-gradient term.
        # The inherited callback still applies this only to LoRA A and B.
        def core_landing(self, param, grad):
            gram = param.T @ param
            distance = gram - torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
            return grad @ gram - param @ (grad.T @ param) + self.lambda_regul * (param @ distance)

    return FactorizedLanding(lambda_regul=strength, gradient_type='landing')


class FixedFrobenius(SpectralPenalty):
    def __init__(self, factors, cfg):
        super().__init__(factors, cfg)
        self.activation_updates = cfg['task_only_updates']

    @property
    def active(self):
        return self.successful >= self.activation_updates

    def after_step(self, skipped):
        if skipped:
            return {}
        self.successful += 1
        if self.successful < self.activation_updates:
            return {}
        return project_to_targets(self.factors, {f.name: 1.0 for f in self.factors},
                                  self.cfg['min_frobenius'], self.cfg['projection_tolerance'])


def target_capture_updates(cfg, total_steps):
    fraction = Fraction(str(cfg['target_capture_fraction']))
    steps = math.ceil(fraction * total_steps)
    if not 0 < fraction < 1 or not 0 < steps < total_steps:
        raise ValueError('Capture must leave at least one later optimizer step for projection')
    return steps


class LearnedFrobenius(FixedFrobenius):
    def __init__(self, factors, cfg, capture_updates):
        super().__init__(factors, cfg)
        self.activation_updates = capture_updates
        self.targets = {}
        self.projected_updates = 0

    def after_step(self, skipped):
        if skipped:
            return {}
        self.successful += 1
        if self.successful < self.activation_updates:
            return {}
        if self.successful == self.activation_updates:
            self.targets = capture_targets(self.factors, self.cfg['min_frobenius'])
            return {'projection/captured_targets': len(self.targets)}
        metrics = project_to_targets(self.factors, self.targets, self.cfg['min_frobenius'],
                                     self.cfg['projection_tolerance'], split_scale=True)
        self.projected_updates += 1
        return metrics

    def state_dict(self):
        return {**super().state_dict(), 'targets': self.targets,
                'capture_updates': self.activation_updates, 'projected_updates': self.projected_updates}


class NormalizedFrobenius(NormalizedController):
    """Track experiment-only probe state for the normalized controller."""

    def __init__(self, model, factors, cfg, method):
        super().__init__(model, factors, cfg, method)
        self.batch_digest = hashlib.sha256()
        self.probe_done = False

    def state_dict(self):
        return {**super().state_dict(), 'probe_done': self.probe_done}


class PilotTrainer(Trainer):
    def __init__(self, *args, controller, identity, **kwargs):
        super().__init__(*args, **kwargs)
        self.controller = controller
        self.identity = identity
        self.aux = {}
        self.activation = getattr(controller, 'activation', None)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        if self.activation is not None:
            # 4.50.3 computes the remainder from examples, not microbatches.
            # Let StopIteration delimit the actual last group (43 OBQA rows).
            num_batches = self.args.gradient_accumulation_steps
        batches, items = super().get_batch_samples(epoch_iterator, num_batches, device)
        if self.activation is not None:
            self.sentences = sum(len(b['attention_mask']) for b in batches)
            self.step_task = 0.
            self.step_activation = 0.
        return batches, items

    def _activation_step(self, model, inputs, num_items_in_batch):
        model.train()
        if hasattr(self.optimizer, 'train'):
            self.optimizer.train()
        inputs = self._prepare_inputs(inputs)
        self.activation.begin(inputs['attention_mask'], self.controller.active)
        with self.compute_loss_context_manager():
            task = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        # Preserve Trainer's task reduction, including its token-based denominator.
        if not self.model_accepts_loss_kwargs and self.compute_loss_func is None:
            task = task / self.args.gradient_accumulation_steps
        self.step_task = self.step_task + task.detach()
        term = self.activation.end()
        combined = task
        if term is not None:
            weighted = term * (len(inputs['attention_mask']) / self.sentences)
            self.step_activation = self.step_activation + weighted.detach()
            combined = task + self.controller.cfg['activation_lambda'] * weighted
        self.accelerator.backward(combined * self.accelerator.gradient_accumulation_steps)
        return task.detach()

    def training_step(self, model, inputs, num_items_in_batch=None):
        controller = self.controller
        if isinstance(controller, NormalizedFrobenius) and controller.active and not controller.probe_done:
            batch_fingerprint(inputs, controller.batch_digest)
        if self.activation is None:
            task_loss = super().training_step(model, inputs, num_items_in_batch)
        else:
            task_loss = self._activation_step(model, inputs, num_items_in_batch)
        if self.controller and self.accelerator.sync_gradients:
            loss = self.controller.penalty(self.state.global_step + 1, self.state.max_steps)
            self.aux = {'train/spectral_loss': 0.0, 'train/lambda': 0.0}
            if loss is not None:
                coefficient = self.controller.cfg['spectral_lambda']
                self.accelerator.backward(coefficient * loss * self.accelerator.gradient_accumulation_steps)
                self.aux = {'train/spectral_loss': loss.detach().item(), 'train/lambda': coefficient}
            if self.activation is not None:
                self.activation_stats = self.activation.finish_step(self.sentences)
                weight = self.controller.cfg['activation_lambda'] if self.controller.active else 0.
                self.aux.update({
                    'train/task_loss': float(self.step_task),
                    'train/effective_sentences': self.sentences,
                    'train/activation_loss': float(self.step_activation),
                    'train/activation_lambda': weight,
                    'train/activation_penalty': weight * float(self.step_activation),
                    'train/spectral_penalty': self.aux['train/lambda'] * self.aux['train/spectral_loss'],
                })
                for key, values in self.activation_stats.items():
                    valid = values[~values.isnan()]
                    if valid.numel():
                        self.aux['activation/' + key] = valid.mean().item()
        return task_loss

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        if self.controller and self.args.should_save:
            folder = Path(self._get_output_dir(trial)) / f'checkpoint-{self.state.global_step}'
            temporary = folder / 'fixed_f_state.tmp'
            torch.save({'identity': self.identity, 'state': self.controller.state_dict()}, temporary)
            temporary.replace(folder / 'fixed_f_state.pt')


class RunMetrics(TrainerCallback):
    def __init__(self, folder, factors, cfg, run):
        self.folder, self.factors, self.cfg, self.run = folder, factors, cfg, run
        self.trainer = None
        self.projection = {}
        self.base_norms = {}
        self.norm_rows = []

    @torch.no_grad()
    def snapshot(self, step):
        rows = []
        targets = getattr(self.trainer.controller, 'targets', {})
        for factor in self.factors:
            key = module_key(factor.name)
            layer, _, target = key.partition('.')
            if key not in self.base_norms:
                self.base_norms[key] = torch.linalg.vector_norm(factor.base.detach().float()).item()
            values = factor_norms(factor.A, factor.B, factor.S, factor.gamma)
            if self.trainer.activation is not None:
                values['normalized_spectral'] = (values['spectral'] / values['frobenius']
                                                 if values['frobenius'] else None)
            rows.append({'optimizer_step': step, 'module': key, 'layer': int(layer.removeprefix('layer')),
                         'target': target.rsplit('.', 1)[-1], **values,
                         'relative_frobenius': values['frobenius'] / self.base_norms[key],
                         'frobenius_pre_rescale': self.projection.get(f'projection/{key}/frobenius_pre'),
                         'frobenius_post_rescale': self.projection.get(f'projection/{key}/frobenius_post')})
            if isinstance(self.trainer.controller, LearnedFrobenius):
                rows[-1]['target_frobenius'] = targets.get(factor.name)
        write_csv(self.folder / 'adapter_norms.csv', rows, append=True)
        self.norm_rows.extend(rows)
        metrics = {}
        if rows:
            for field in ('frobenius', 'relative_frobenius', 'spectral', 'stable_rank', 'normalized_spectral',
                          'frobenius_pre_rescale', 'frobenius_post_rescale'):
                values = [row[field] for row in rows if row.get(field) is not None]
                if values:
                    for tag, q in [('p10', .1), ('median', .5), ('p90', .9)]:
                        metrics[f'norms/{field}/{tag}'] = float(np.quantile(values, q))
        return metrics

    def norm_panels(self, wandb):
        if not self.norm_rows:
            return {}
        columns = list(self.norm_rows[0])
        panels = {'norm_audit/per_module': wandb.Table(
            columns=columns, data=[[row[key] for key in columns] for row in self.norm_rows])}
        grouped = defaultdict(list)
        for row in self.norm_rows:
            grouped[row['layer'], row['optimizer_step']].append(row)
        layers = sorted({layer for layer, _ in grouped})
        steps = sorted({step for _, step in grouped})
        for field, title in [('frobenius', 'Frobenius norm'), ('spectral', 'Spectral norm')]:
            means = [[float(np.mean([row[field] for row in grouped[layer, step]]))
                      for step in steps] for layer in layers]
            panels[f'norm_audit/{field}_by_layer'] = wandb.plot.line_series(
                xs=steps, ys=means, keys=[f'Layer {layer:02d}' for layer in layers],
                title=f'{title} by layer (mean across target modules)',
                xname='Optimizer step', split_table=True)
        return panels

    def on_train_begin(self, args, state, control, **kwargs):
        if self.factors:
            self.run.log({'optimizer_step': 0, **self.snapshot(0)})

    def on_optimizer_step(self, args, state, control, **kwargs):
        controller = self.trainer.controller
        if controller:
            self.projection = controller.after_step(self.trainer.accelerator.optimizer_step_was_skipped)
            if 'projection/captured_targets' in self.projection:
                write_json(self.folder / 'frobenius_targets.json', {
                    'optimizer_step': state.global_step + 1,
                    'successful_updates': controller.successful,
                    'targets': controller.targets,
                })

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or 'loss' not in logs:
            return
        step = state.global_step
        metrics = {'optimizer_step': step, 'train/task_loss': float(logs['loss']),
                   'train/total_loss': float(logs['loss']),
                   'train/lr': float(logs['learning_rate']), **self.trainer.aux}
        controller = self.trainer.controller
        if controller:
            metrics['train/total_loss'] = metrics['train/task_loss'] + metrics['train/lambda'] * metrics['train/spectral_loss']
            if self.trainer.activation is not None:
                metrics['train/total_loss'] += metrics['train/activation_penalty']
                metrics['train/optimizer_skipped'] = self.trainer.accelerator.optimizer_step_was_skipped
                if step % self.cfg['norm_every'] == 0 or step == state.max_steps:
                    metrics.update(activation_audit(self.folder / 'activation_audit.csv', step,
                                                   self.factors, self.trainer.activation_stats, append=True))
            metrics['train/successful_updates'] = self.trainer.controller.successful
            if 'projection/target_relative_error_max' in self.projection:
                metrics['norms/max_projection_error'] = self.projection['projection/target_relative_error_max']
        first_projection = (controller and self.projection
                            and controller.successful == controller.activation_updates)
        first_projection = first_projection or (self.projection and
            getattr(controller, 'projected_updates', 0) == 1)
        if 'projection/captured_targets' in self.projection:
            metrics['norms/targets_captured'] = self.projection['projection/captured_targets']
        if self.factors and (first_projection or step == self.cfg['task_only_updates'] or step == state.max_steps
                             or step % self.cfg['norm_every'] == 0):
            metrics.update(self.snapshot(step))
        if controller and controller.last_audit:
            audits = [{'optimizer_step': step, 'module': module_key(name), 'pi_sigma': approx,
                       'exact_sigma': exact, 'relative_error': abs(approx / exact - 1.)}
                      for name, (approx, exact) in controller.last_audit.items()]
            write_csv(self.folder / 'pi_audit.csv', audits, append=True)
            metrics['pi/relative_error_max'] = max(row['relative_error'] for row in audits)
            metrics['pi/relative_error_median'] = float(np.median([row['relative_error'] for row in audits]))
            controller.last_audit.clear()
        write_csv(self.folder / 'train_metrics.csv', [{
            'optimizer_step': step, 'task_loss': metrics['train/task_loss'],
            'learning_rate': metrics['train/lr'], 'spectral_loss': metrics.get('train/spectral_loss'),
            'spectral_lambda': metrics.get('train/lambda'), 'total_loss': metrics.get('train/total_loss'),
            'optimizer_skipped': self.trainer.accelerator.optimizer_step_was_skipped,
            **{k.split('/')[1]: v for k, v in self.trainer.aux.items()
               if k.startswith(('train/activation_', 'train/spectral_penalty', 'train/effective_sentences'))},
        }], append=True)
        self.run.log(metrics)


class NormalizationProbe(TrainerCallback):
    def __init__(self, trainer, folder, common, run):
        self.trainer, self.folder, self.common, self.run = trainer, folder, common, run
        self.ready = False

    def on_step_end(self, args, state, control, **kwargs):
        controller = self.trainer.controller
        if self.ready or not controller.active:
            return
        optimizer = self.trainer.optimizer
        scaler = self.trainer.accelerator.scaler
        params = dict(self.trainer.model.named_parameters())
        trainable = {name: p for name, p in params.items() if p.requires_grad}
        step = state.global_step, controller.successful
        path = self.common / 'warmup.pt'
        if path.is_file():
            shared = torch.load(path, map_location='cpu', weights_only=True)
            if shared['step'] != step or trainable.keys() != shared['weights'].keys():
                raise RuntimeError('Shared warmup checkpoint is incompatible with this run')
            with torch.no_grad():
                for name, p in trainable.items():
                    p.copy_(shared['weights'][name])
            optimizer.load_state_dict(shared['optimizer'])
            self.trainer.lr_scheduler.load_state_dict(shared['scheduler'])
            if scaler is not None:
                scaler.load_state_dict(shared['scaler'])
            random.setstate(shared['python_rng'])
            np_state = shared['numpy_rng']
            np.random.set_state((np_state[0], np.array(np_state[1], dtype=np.uint32), *np_state[2:]))
            torch.set_rng_state(shared['torch_rng'])
            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all(shared['cuda_rng'])
        else:
            self.common.mkdir(parents=True, exist_ok=True)
            np_state = np.random.get_state()
            shared = {
                'step': step, 'weights': {name: p.detach().cpu() for name, p in trainable.items()},
                'optimizer': optimizer.state_dict(), 'scheduler': self.trainer.lr_scheduler.state_dict(),
                'scaler': scaler.state_dict() if scaler is not None else None,
                'python_rng': random.getstate(), 'numpy_rng': (np_state[0], np_state[1].tolist(), *np_state[2:]),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }
            temporary = path.with_suffix('.tmp')
            torch.save(shared, temporary)
            temporary.replace(path)
        self.ready = True

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        controller = self.trainer.controller
        if not self.ready or controller.probe_done:
            return
        digest = controller.batch_digest.hexdigest()
        path = self.common / 'probe_batch.json'
        batch = {'optimizer_step': state.global_step + 1, 'sha256': digest}
        if path.is_file() and read_json(path) != batch:
            raise RuntimeError('The two variants reached the probe with different batches')

        started = time.perf_counter()
        wrapped = self.trainer.optimizer
        rows = optimizer_probe(getattr(wrapped, 'optimizer', wrapped), controller.factors,
                               controller.cfg['probe_learning_rates'])
        if rows is None:
            raise FloatingPointError('The first normalized batch did not produce finite unscaled gradients')
        write_json(path, batch)
        write_json(self.folder / 'lr_probe_batch.json', batch)
        write_csv(self.folder / 'lr_probe.csv', rows)
        if controller.cfg.get('source_platform') == 'kaggle-offline':
            self.run.log({'optimizer_step': batch['optimizer_step'],
                          'lr_probe/seconds': time.perf_counter() - started})
            controller.probe_done = True
            return
        import wandb
        rates = controller.cfg['probe_learning_rates']
        medians = [float(np.median([row['delta_norm'] for row in rows if row['learning_rate'] == lr]))
                   for lr in rates]
        table = wandb.Table(columns=['learning_rate', 'median_delta_norm'],
                            data=[list(row) for row in zip(rates, medians)])
        self.run.log({'optimizer_step': batch['optimizer_step'],
                      'lr_probe/median_delta_norm': wandb.plot.line(
                          table, 'learning_rate', 'median_delta_norm', title='One AdamW update'),
                      'lr_probe/seconds': time.perf_counter() - started})
        controller.probe_done = True


def activation_audit(path, step, factors, stats, append=False):
    rows = [{'optimizer_step': step, 'module': module_key(f.name)} for f in factors]
    metrics = {}
    for name in ('input_norm', 'raw_output_norm', 'normalized_output_norm', 'directional_gain'):
        values = stats[name].tolist() if name in stats else [None] * len(rows)
        valid = []
        for row, value in zip(rows, values):
            row[name] = None if value is None or math.isnan(value) else value
            if row[name] is not None:
                valid.append(value)
        if valid:
            for tag, q in [('p10', .1), ('median', .5), ('p90', .9)]:
                metrics[f'activation/{name}/{tag}'] = float(np.quantile(valid, q))
    write_csv(path, rows, append=append)
    return metrics


ARC_SPLITS = {
    'arc_easy': ('ARC-Easy', {'train': 2251, 'validation': 570, 'test': 2376}),
    'arc_challenge': ('ARC-Challenge', {'train': 1119, 'validation': 299, 'test': 1172}),
}


def arc_task(cfg, subset, split='validation'):
    from lm_eval.api.task import ConfigurableTask
    dataset_name, _ = ARC_SPLITS[subset]
    return ConfigurableTask(config={
        'task': subset, 'dataset_path': 'allenai/ai2_arc', 'dataset_name': dataset_name,
        'dataset_kwargs': {'revision': cfg['dataset_revision']}, 'output_type': 'multiple_choice',
        'training_split': 'train', 'validation_split': 'validation', 'test_split': split,
        'doc_to_text': 'Question: {{question}}\nAnswer:',
        'doc_to_target': '{{choices.label.index(answerKey)}}', 'doc_to_choice': '{{choices.text}}',
        'target_delimiter': ' ', 'num_fewshot': 0,
        'metric_list': [{'metric': metric, 'aggregation': 'mean', 'higher_is_better': True}
                        for metric in ('acc', 'acc_norm')], 'metadata': {'version': 1.0}})


PAPER_TASKS = {
    'social_iqa': ('siqa/siqa.yaml', 'allenai/social_i_qa'),
    'openbookqa': ('openbookqa/openbookqa.yaml', 'allenai/openbookqa'),
    'boolq': ('super_glue/boolq/default.yaml', 'aps/super_glue'),
}


def task_sizes(subset):
    if subset in ARC_SPLITS:
        return ARC_SPLITS[subset][1]
    from .experiment_plan import SIZES
    return SIZES[subset]


def benchmark_task(cfg, subset, split='validation'):
    if subset in ARC_SPLITS:
        return arc_task(cfg, subset, split)

    import yaml
    from lm_eval import tasks
    from lm_eval.api.task import ConfigurableTask

    template, dataset = PAPER_TASKS[subset]
    path = Path(tasks.__file__).parent / template
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    config.update(dataset_path=dataset, dataset_kwargs={'revision': cfg['dataset_revision']}, num_fewshot=0)
    if 'test' in task_sizes(subset):
        config['test_split'] = split
    task = ConfigurableTask(config=config)
    for part in task_sizes(subset):
        documents = task.dataset[part]
        if 'id' not in documents.column_names:
            # Namespaced row IDs identify examples in pinned datasets without an id column.
            ids = [f'{subset}/{part}/{index}' for index in range(len(documents))]
            task.dataset[part] = documents.add_column('id', ids)
    return task


def split_ids(task):
    subset = task.config.task
    sizes = task_sizes(subset)
    ids = {split: list(task.dataset[split]['id']) for split in sizes}
    for split, expected in sizes.items():
        if len(ids[split]) != expected or len(set(ids[split])) != expected:
            raise ValueError(f'{subset}/{split}: expected {expected} unique question IDs')
    if len(set().union(*ids.values())) != sum(sizes.values()):
        raise ValueError(f'{subset}: train, validation and test IDs overlap')
    return ids


def training_count(cfg, available):
    fraction = cfg.get('train_fraction', 1.0)
    if not 0 < fraction <= 1:
        raise ValueError('train_fraction must be greater than 0 and at most 1')
    count = math.floor(available * fraction)
    if not count:
        raise ValueError('train_fraction selected no training examples')
    return count


def training_split(task, cfg):
    ids = split_ids(task)
    train = task.training_docs()
    count = training_count(cfg, len(train))
    if cfg.get('protocol') == 'polar-table2':
        # The author's Dataset.shuffle() starts from the NumPy state seeded by set_seed.
        selected = train.shuffle(seed=cfg['seed'])
    else:
        indices = np.random.default_rng(cfg['subset_seed']).permutation(len(train))[:count].tolist()
        selected = train.select(indices)
    ids['train'] = list(selected['id'])
    return selected, ids


def load_tokenizer(cfg, *, training=False):
    options = {'use_fast': False} if training and cfg.get('protocol') == 'polar-table2' else {}
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_id'], revision=cfg['model_revision'],
                                               trust_remote_code=False, **options)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def prepare_data(task, tokenizer, cfg, selected):
    def tokenize(doc):
        choice = task.doc_to_choice(doc)[task.doc_to_target(doc)]
        result = tokenizer(task.doc_to_text(doc) + task.config.target_delimiter + choice,
                           truncation=True, max_length=cfg['max_length'], padding=False)
        if len(result['input_ids']) < cfg['max_length'] and result['input_ids'][-1] != tokenizer.eos_token_id:
            result['input_ids'].append(tokenizer.eos_token_id)
            result['attention_mask'].append(1)
        result['labels'] = result['input_ids'].copy()
        return result

    return selected.map(tokenize, remove_columns=selected.column_names)


def evaluate(model, tokenizer, task, cfg, folder, expected_ids, split):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = 'left'
    wrapper = HFLM(pretrained=model, tokenizer=tokenizer, backend='causal', batch_size=cfg['eval_batch'])
    result = simple_evaluate(model=wrapper, tasks=[task], task_manager=TaskManager(include_defaults=False),
                             batch_size=cfg['eval_batch'],
                             num_fewshot=0,
                             log_samples=True, bootstrap_iters=0, random_seed=cfg['seed'],
                             numpy_random_seed=cfg['seed'], torch_random_seed=cfg['seed'],
                             fewshot_random_seed=cfg['seed'])
    rows = []
    subset = task.config.task
    aggregates = result['results'][subset]
    normalized = 'acc_norm,none' in aggregates
    metric = 'acc_norm' if normalized else 'acc'
    prediction_key = 'prediction_norm' if normalized else 'prediction'
    for sample in result['samples'][subset]:
        scores = [float(entry[0]) for entry in sample['filtered_resps']]
        if normalized:
            lengths = [len(choice) for choice in task.doc_to_choice(sample['doc'])]
            scores = [score / length for score, length in zip(scores, lengths, strict=True)]
        prediction = max(range(len(scores)), key=scores.__getitem__)
        row = {'question_id': sample['doc']['id'], 'gold': sample['target'],
               prediction_key: prediction, 'acc': float(sample['acc'])}
        if normalized:
            row['acc_norm'] = float(sample['acc_norm'])
        rows.append(row)
    expected = len(expected_ids)
    if len(rows) != expected or {row['question_id'] for row in rows} != set(expected_ids):
        raise ValueError(f'{subset}/{split}: scored IDs differ from the pinned split')
    if not math.isclose(sum(row[metric] for row in rows) / expected, float(aggregates[f'{metric},none'])):
        raise ValueError('Per-question accuracy disagrees with aggregate accuracy')
    if any((row[prediction_key] == row['gold']) != bool(row[metric]) for row in rows):
        raise ValueError('Saved predictions disagree with the evaluator')
    write_csv(folder / 'predictions.csv', rows)
    metrics = {f'{split}/{name}': float(aggregates[f'{name},none'])
               for name in ('acc', 'acc_norm') if f'{name},none' in aggregates}
    return {**metrics, f'{split}/n_examples': expected}


def optimizer_steps(cfg, train_examples):
    if cfg.get('protocol') == 'polar-table2':
        from .experiment_plan import optimizer_steps as paper_optimizer_steps
        return paper_optimizer_steps(cfg, train_examples)
    effective_batch = cfg['microbatch'] * cfg['gradient_accumulation']
    return math.ceil(train_examples / effective_batch) * cfg['epochs']


def publish_test_metrics(folder, identity, summary, *, api=None):
    import wandb

    cfg = identity['config']
    subset = identity['task']
    saved_run = read_json(folder / 'wandb.json')
    target = [cfg['wandb_entity'], cfg['wandb_project'], 'runs', saved_run['id']]
    url = urlparse(saved_run['url'])
    path = url.path.strip('/').split('/')
    if url.hostname == 'forge.coreweave.com' and path[0] == 'wandb':
        path = path[1:]
    if path != target:
        raise ValueError(f'W&B destination does not match the training run: {folder}')
    run_path = '/'.join([*target[:2], target[-1]])
    if api is None:
        api = wandb.Api()
    keys = sorted(summary)
    for point in api.run(run_path).scan_history(keys=keys, page_size=100):
        if all(math.isclose(point[key], summary[key], rel_tol=1e-9) for key in keys):
            return 'already in history'

    test = folder / 'test'
    with wandb.init(entity=cfg['wandb_entity'], project=cfg['wandb_project'],
                    id=saved_run['id'], resume='must', dir=str(test), save_code=False) as run:
        # W&B assigns the next _step for the resumed run. Keep the actual training step too.
        run.log({'optimizer_step': identity['optimizer_steps'], **summary})
        run.summary.update(summary)
    return 'logged to history'


def score_test(folder, identity):
    cfg = identity['config']
    subset = identity['task']
    test = folder / 'test'
    test.mkdir(exist_ok=True)
    weights = folder / 'adapter' / 'adapter_model.safetensors'
    digest = hashlib.sha256()
    with weights.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    weights_sha = digest.hexdigest()
    split = 'test' if 'test' in task_sizes(subset) else 'validation'
    task = benchmark_task(cfg, subset, split=split)
    _, ids = training_split(task, cfg)
    if read_json(folder / 'dataset_ids.json') != ids:
        raise ValueError(f'Saved training split IDs differ from the pinned dataset: {folder}')
    manifest = {'task': subset, 'split': split, 'dataset_revision': cfg['dataset_revision'],
                'model_revision': cfg['model_revision'], 'adapter_sha256': weights_sha,
                f'{split}_ids': ids[split], 'num_fewshot': 0, 'batch_size': cfg['eval_batch']}
    summary_path = test / 'summary.json'
    if summary_path.is_file():
        if read_json(test / 'manifest.json') != manifest:
            raise ValueError(f'Existing test results refer to different inputs: {test}')
        summary = read_json(summary_path)
    else:
        adapter = folder / 'adapter'
        peft_cfg = PeftConfig.from_pretrained(str(adapter))
        if identity['method'] == 'polar':
            peft_cfg._register_custom_module({torch.nn.Linear: partial(
                PoLARLinear, parameterization_lora_S=peft_cfg.parameterize_S)})
        base = AutoModelForCausalLM.from_pretrained(
            cfg['model_id'], revision=cfg['model_revision'], torch_dtype=torch.float16,
            trust_remote_code=False, attn_implementation='sdpa')
        model = PeftModel.from_pretrained(base, str(adapter), config=peft_cfg, is_trainable=False)
        model = model.to('cuda:0').eval()
        if identity['method'] in NORMALIZED_METHODS:
            install_forward(model, select_factors(model, cfg['targets']), identity['method'], lambda: True)
        tokenizer = load_tokenizer(cfg)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        summary = evaluate(model, tokenizer, task, cfg, test, ids[split], split)
        torch.cuda.synchronize()
        summary.update({f'{split}/eval_seconds': time.perf_counter() - started,
                        f'{split}/eval_peak_gib': torch.cuda.max_memory_allocated() / 2**30})
        write_json(test / 'manifest.json', manifest)
        write_json(summary_path, summary)

    marker = test / 'wandb_synced.json'
    if not marker.is_file() or not read_json(marker).get('history_logged'):
        publish_test_metrics(folder, identity, summary)
        write_json(marker, {'wandb_url': read_json(folder / 'wandb.json')['url'],
                            'history_logged': True})
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--method', choices=['lora', 'polar', 'dora', 'fixed_f', LEARNED_NORM, *NORMALIZED_METHODS],
                        required=True)
    parser.add_argument('--task', choices=(*ARC_SPLITS, *PAPER_TASKS), required=True)
    parser.add_argument('--test', action='store_true', help='Score the saved adapter on the final labeled split')
    args = parser.parse_args()
    cfg = read_json(args.config)
    paper = cfg.get('protocol') == 'polar-table2'
    if cfg['norm_every'] < 1:
        raise ValueError('norm_every must be positive')
    official_sizes = task_sizes(args.task)
    train_n = training_count(cfg, official_sizes['train'])
    sizes = {**official_sizes, 'train': train_n}
    steps = optimizer_steps(cfg, train_n)
    learned = args.method == LEARNED_NORM
    normalized = args.method in NORMALIZED_METHODS
    if normalized and cfg['max_grad_norm'] <= 0:
        raise ValueError('The LR probe requires gradient clipping before the optimizer hook to unscale AMP gradients')
    capture_updates = target_capture_updates(cfg, steps) if learned else None
    if args.method == 'fixed_f' and not 0 < cfg['task_only_updates'] < steps:
        raise ValueError('Need an active optimizer step after task-only prefix')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Select one GPU runtime in Colab')
    set_seed(cfg['seed'])
    tracked_sources = sources(Path(__file__).resolve().parents[1])
    source_hash = hashlib.sha256(json.dumps(tracked_sources, sort_keys=True).encode()).hexdigest()
    identity = {'config': cfg, 'method': args.method, 'task': args.task,
                'split_sizes': sizes, 'optimizer_steps': steps, 'source_sha256': source_hash}
    regime = 'low-data' if train_n < official_sizes['train'] else 'full'
    group = f'{regime}-{args.task}-seed{cfg["seed"]}'
    name_prefix = f'{regime}-{args.task}-{args.method}'
    if regime == 'low-data':
        identity.update(data_regime=regime, train_n=train_n, subset_seed=cfg['subset_seed'])
        group = f'{regime}-{args.task}-n{train_n}-seed{cfg["seed"]}'
        name_prefix = f'{name_prefix}-n{train_n}'
    job_type = f'{regime}-train'
    if learned:
        identity['target_capture_updates'] = capture_updates
        group = f'learned-norm-ab-{regime}-seed{cfg["seed"]}'
        job_type = 'learned-norm-ab-train'
    if normalized:
        group = f'normalized-lora-{regime}-seed{cfg["seed"]}'
        job_type = 'normalized-lora-train'
    group = cfg.get('wandb_run_group', group)
    job_type = cfg.get('wandb_job_type', job_type)
    if cfg.get('source_platform') == 'modal':
        from .experiment_plan import TASK_GROUPS
        group = TASK_GROUPS[args.task]
        job_type = args.method
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    run_key = f'{name_prefix}-s{cfg["seed"]}-{digest}'
    attempts = sorted(args.output.glob(run_key + '*'))
    for previous in attempts:
        if not (previous / 'summary.json').is_file():
            continue
        if read_json(previous / 'run_config.json') != identity:
            raise ValueError(f'Completed run identity differs: {previous}')
        if args.test:
            score_test(previous, identity)
        else:
            print(f'Already complete: {previous}')
        return
    if args.test:
        raise FileNotFoundError(f'No completed run for {args.task}/{args.method} under {args.output}')
    name = run_key if not attempts else f'{run_key}-attempt{len(attempts) + 1}'
    folder = args.output / name
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / 'run_config.json', identity)
    write_json(folder / 'environment.json', {'python': sys.version, 'torch': str(torch.__version__),
               'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
               'gpu_bytes': torch.cuda.get_device_properties(0).total_memory,
               'packages': {name: importlib.metadata.version(name) for name in
                            ('transformers', 'accelerate', 'datasets', 'peft', 'lm_eval', 'wandb')}})
    (folder / 'pip-freeze.txt').write_text(subprocess.check_output(
        [sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')

    import wandb
    display_name = name
    if cfg.get('source_platform') == 'modal':
        rank_label = f'r{cfg["rank"]}'
        if cfg['model_id'] == 'meta-llama/Llama-2-7b-hf':
            rank_label += '-llama2-7b'
        if paper:
            rank_label += '-table2'
        if args.method == 'norm_direct':
            rank_label += f'-lam{cfg["spectral_lambda"]}'
            if 'spectral_target' in cfg:
                rank_label += f'-penalty-{cfg["spectral_target"]}'
        display_name = f'{rank_label}-{name}'
    with wandb.init(project=cfg['wandb_project'], entity=cfg['wandb_entity'], name=display_name,
                    group=group, job_type=job_type,
                    config=identity, dir=str(folder), save_code=False) as run:
        run.define_metric('optimizer_step')
        for prefix in ('train', 'norms', 'pi', 'validation', 'runtime'):
            run.define_metric(f'{prefix}/*', step_metric='optimizer_step')
        write_json(folder / 'wandb.json', {'id': run.id, 'url': run.url})
        task = benchmark_task(cfg, args.task)
        selected, ids = training_split(task, cfg)
        write_json(folder / 'dataset_ids.json', ids)
        tokenizer = load_tokenizer(cfg, training=True)
        tokenizer.padding_side = 'right'
        dataset = prepare_data(task, tokenizer, cfg, selected)
        if paper:
            from peft import prepare_model_for_kbit_training
            model = AutoModelForCausalLM.from_pretrained(
                cfg['model_id'], revision=cfg['model_revision'], trust_remote_code=False,
                torch_dtype=torch.float16, device_map={'': 0})
            model = prepare_model_for_kbit_training(model)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                cfg['model_id'], revision=cfg['model_revision'], trust_remote_code=False,
                torch_dtype=torch.float16, attn_implementation='sdpa')
        model.config.use_cache = False
        model = attach_adapter(model, args.method, cfg)
        factors = [] if args.method == 'dora' else select_factors(model, cfg['targets'])
        controller = FixedFrobenius(factors, cfg) if args.method == 'fixed_f' else None
        if learned:
            controller = LearnedFrobenius(factors, cfg, capture_updates)
        if normalized:
            controller = NormalizedFrobenius(model, factors, cfg, args.method)
        callback = RunMetrics(folder, factors, cfg, run)
        callbacks = [callback]
        if args.method == 'polar':
            if paper:
                from callbacks.landing_callback import LandingProjectionCallback
                callbacks.append(LandingProjectionCallback(lambda_regul=cfg['polar_landing_lambda'],
                                                            gradient_type='landing'))
            else:
                callbacks.append(landing_callback(cfg['polar_landing_lambda']))
        collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100,
                                        pad_to_multiple_of=8 if paper else None)
        trainer = PilotTrainer(model=model, controller=controller, identity=identity,
            args=TrainingArguments(output_dir=str(folder), num_train_epochs=cfg['epochs'],
                max_steps=-1 if paper else steps,
                per_device_train_batch_size=cfg['microbatch'], gradient_accumulation_steps=cfg['gradient_accumulation'],
                learning_rate=cfg['learning_rates']['lora' if normalized else 'fixed_f' if learned else args.method],
                optim=cfg['optimizer'],
                lr_scheduler_type=cfg['scheduler'], warmup_ratio=cfg['lr_warmup_ratio'],
                weight_decay=cfg['weight_decay'], max_grad_norm=cfg['max_grad_norm'],
                fp16=True, gradient_checkpointing=not paper,
                gradient_checkpointing_kwargs=None if paper else {'use_reentrant': False},
                seed=cfg['seed'], data_seed=None if paper else cfg['seed'],
                logging_steps=1, logging_strategy='steps', save_strategy='no' if paper else 'steps',
                save_steps=steps, logging_nan_inf_filter=paper, save_total_limit=1, report_to=[],
                dataloader_num_workers=0, dataloader_drop_last=False),
            train_dataset=dataset, data_collator=collator,
            processing_class=tokenizer, callbacks=callbacks)
        callback.trainer = trainer
        if normalized:
            pair_id = hashlib.sha256(json.dumps({'config': cfg, 'task': args.task, 'code': source_hash},
                                                sort_keys=True).encode()).hexdigest()[:12]
            common = args.output / 'shared' / f'{args.task}-{pair_id}'
            trainer.add_callback(NormalizationProbe(trainer, folder, common, run))
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        trainer.train()
        if trainer.state.global_step != steps or (not paper and not math.isclose(trainer.state.epoch, cfg['epochs'])):
            raise RuntimeError(f'Incomplete training: {trainer.state.global_step} steps, epoch {trainer.state.epoch}')
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - started
        train_peak = torch.cuda.max_memory_allocated() / 2**30
        if normalized and not controller.probe_done:
            raise RuntimeError('Training finished before a matched LR probe could run')
        if controller and (controller.activation_updates is None or
                           controller.successful <= controller.activation_updates):
            raise RuntimeError('Training finished without a successful constrained update')
        trainer.save_model(str(folder / 'adapter'))
        del trainer
        callback.trainer = None
        gc.collect()
        torch.cuda.empty_cache()
        summary = {'runtime/train_seconds': train_seconds, 'runtime/train_peak_gib': train_peak,
                   'trainable_parameters': trainable, 'optimizer_step': steps}
        if 'test' in sizes:
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            summary.update(evaluate(model, tokenizer, task, cfg, folder, ids['validation'], 'validation'))
            torch.cuda.synchronize()
            summary.update({'runtime/eval_seconds': time.perf_counter() - started,
                            'runtime/eval_peak_gib': torch.cuda.max_memory_allocated() / 2**30})
        if learned:
            summary.update({'train/target_capture_updates': capture_updates,
                            'train/projected_updates': controller.projected_updates})
        if normalized:
            summary['train/normalization_after_updates'] = controller.activation_updates
        run.log({**summary, **callback.norm_panels(wandb)})
        write_json(folder / 'summary.json', summary)
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
