"""Check the normalized method in tiny CPU Trainer runs."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import sys

import torch
from peft import PeftModel
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM, TrainingArguments, set_seed

from experiments.train_eval import NormalizationProbe, NormalizedFrobenius, PilotTrainer, attach_adapter, select_factors
from norm_direct.layer import NORMALIZED_METHODS


torch.set_num_threads(1)
set_seed(0)


class History:
    def __init__(self):
        self.rows = []

    def log(self, values):
        self.rows.append(values)


cfg = {'task_only_updates': 3, 'rank': 8, 'alpha': 32, 'dropout': 0.05,
       'targets': ['q_proj', 'v_proj'], 'seed': 0, 'min_frobenius': 1e-6,
       'pi_initial': 15, 'pi_next': 1, 'spectral_lambda': 0.01,
       'probe_learning_rates': [1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3]}

for target in ('a-raw', 'b-raw', 'a-normalized', 'b-normalized'):
    factors = [
        SimpleNamespace(name=str(index), gamma=gamma,
                        A=torch.tensor([[a_scale, 0., 0.], [0., 1., 0.]], requires_grad=True),
                        B=torch.tensor([[1., 0.], [0., b_scale], [0., 0.], [0., 0.]], requires_grad=True))
        for index, (gamma, a_scale, b_scale) in enumerate([(4., 3., 2.), (1., 5., 4.)])
    ]
    with patch('norm_direct.controller.install_forward') as install:
        ctrl = NormalizedFrobenius(None, factors, {**cfg, 'spectral_target': target}, 'norm_direct')
        assert install.call_args.args[2] == 'norm_direct'
    assert ctrl.penalty(1, 3) is None
    ctrl.after_step(False)
    assert ctrl.active
    selected = [f.A if target.startswith('a-') else f.B for f in factors]
    excluded = [f.B if target.startswith('a-') else f.A for f in factors]
    matrices = [m / m.norm() if target.endswith('-normalized') else m for m in selected]
    exact = torch.stack([torch.linalg.svdvals(m)[0] for m in matrices])
    loss = ctrl.penalty(2, 3)
    expected = exact.square().mean()
    torch.testing.assert_close(loss, expected)
    gradients = torch.autograd.grad(loss, selected + excluded, allow_unused=True)
    for grad, reference in zip(gradients[:2], torch.autograd.grad(expected, selected)):
        torch.testing.assert_close(grad, reference, atol=3e-6, rtol=3e-6)
    assert gradients[2:] == (None, None)
    with patch('torch.randn', side_effect=AssertionError('Persistent PI should reuse vectors')):
        torch.testing.assert_close(ctrl.penalty(3, 3), expected.detach())
    for f, m, sigma in zip(factors, matrices, exact):
        u, v = ctrl.state_dict()['vectors'][f.name]
        assert u.shape == (m.shape[0],) and v.shape == (m.shape[1],)
        approx, audited = ctrl.last_audit[f.name]
        torch.testing.assert_close(torch.tensor([approx, audited]), sigma.detach().expand(2))

data = [{'input_ids': [1, i, 4, 5], 'labels': [1, i, 4, 5]} for i in range(2, 18)]
mock_wandb = SimpleNamespace(Table=lambda **fields: fields, plot=SimpleNamespace(line=lambda *a, **kw: 'plot'))
with TemporaryDirectory() as tmp, patch.dict(sys.modules, {'wandb': mock_wandb}):
    root = Path(tmp)
    for method in NORMALIZED_METHODS:
        runs = []
        for probe in [True, False]:
            set_seed(0)
            folder = root / f'{method}-{probe}'
            folder.mkdir()
            base = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, use_cache=False))
            model = attach_adapter(base, method, cfg)
            ctrl = NormalizedFrobenius(model, select_factors(model, cfg['targets']), cfg, method)
            trainer = PilotTrainer(model=model, controller=ctrl, identity={'method': method},
                args=TrainingArguments(output_dir=str(folder), max_steps=4, per_device_train_batch_size=2,
                    gradient_accumulation_steps=2, learning_rate=4e-4, optim='adamw_torch',
                    report_to=[], use_cpu=True, disable_tqdm=True),
                train_dataset=data)
            run = History()
            from transformers import TrainerCallback

            class AfterUpdate(TrainerCallback):
                def on_optimizer_step(self, *args, **kwargs):
                    ctrl.after_step(trainer.accelerator.optimizer_step_was_skipped)

            trainer.add_callback(AfterUpdate())
            if probe:
                trainer.add_callback(NormalizationProbe(trainer, folder, root / 'common', run))
            trainer.train()
            assert ctrl.activation_updates == 1 and ctrl.successful == 4 and ctrl.vectors
            runs.append([p.detach().clone() for p in model.parameters() if p.requires_grad])
            if probe:
                assert ctrl.probe_done and len(run.rows) == 1
                with (folder / 'lr_probe.csv').open(newline='') as handle:
                    rows = list(csv.DictReader(handle))
                assert len(rows) == len(cfg['probe_learning_rates']) * 2
                assert {float(row['learning_rate']) for row in rows} == set(cfg['probe_learning_rates'])
        for probed, plain in zip(*runs):
            torch.testing.assert_close(probed, plain, atol=0, rtol=0)
    assert (root / 'norm_direct-True' / 'lr_probe_batch.json').read_bytes() == (
        root / 'norm_detach-True' / 'lr_probe_batch.json').read_bytes()

llama_cfg = {**cfg, 'rank': 32, 'targets': ['q_proj', 'k_proj', 'v_proj', 'up_proj', 'down_proj']}
for target in ('delta-w1', 'b-normalized'):
    base = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=1, num_attention_heads=4, use_cache=False))
    model = attach_adapter(base, 'norm_direct', llama_cfg)
    factors = select_factors(model, llama_cfg['targets'])
    ctrl = NormalizedFrobenius(model, factors, {**llama_cfg, 'spectral_target': target}, 'norm_direct')
    inputs = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 4]])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4e-4)
    model(input_ids=inputs, labels=inputs).loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    ctrl.after_step(False)
    assert ctrl.active and len(factors) == 5
    spectral_loss = ctrl.penalty(2, 3)
    assert torch.isfinite(spectral_loss) and spectral_loss.item() > 0
    (model(input_ids=inputs, labels=inputs).loss + llama_cfg['spectral_lambda'] * spectral_loss).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)

llama = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=1, num_attention_heads=4, use_cache=False)
base = LlamaForCausalLM(llama)
base_weights = {name: weight.clone() for name, weight in base.state_dict().items()}
dora = attach_adapter(base, 'dora', llama_cfg)
dora_params = [p for p in dora.parameters() if p.requires_grad]
assert any('lora_magnitude_vector' in name for name, p in dora.named_parameters() if p.requires_grad)
optimizer = torch.optim.AdamW(dora_params, lr=4e-4)
dora(input_ids=inputs, labels=inputs).loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in dora_params)
optimizer.step()
with TemporaryDirectory() as tmp, torch.no_grad():
    dora.save_pretrained(tmp)
    base = LlamaForCausalLM(llama)
    base.load_state_dict(base_weights)
    restored = PeftModel.from_pretrained(base, tmp, is_trainable=False).eval()
    torch.testing.assert_close(restored(input_ids=inputs).logits, dora.eval()(input_ids=inputs).logits)

print('Dense forward/backward, spectral gradients, persistent PI, probe restoration, and Llama DoRA reload passed.')
