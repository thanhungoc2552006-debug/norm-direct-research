"""Check six-run coverage, inherited sources, completion gating, and reporting."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent

from experiments.experiment_plan import collect, completed, plan, write_json

reference = json.loads((HERE / 'colab_reference.json').read_text())
for name, expected in reference['sources'].items():
    actual = hashlib.sha256((RUNNER / name).read_bytes()).hexdigest()
    assert actual == expected, f'Inherited Colab code differs: {name}'

cfg = {'tasks': ['arc_challenge', 'arc_easy'], 'ranks': [8], 'seeds': [0],
       'methods': ['lora', 'polar', 'norm_direct'], 'alpha_by_rank': {'8': 32},
       'training': reference['config']}
rows = plan(cfg)
assert len(rows) == 6
assert {(row['task'], row['method']) for row in rows} == {
    (task, method) for task in cfg['tasks'] for method in cfg['methods']}
for row in rows:
    assert row['rank'] == 8 and row['seed'] == 0
    assert row['config'] == reference['config']
    assert row['optimizer_steps'] == (70 if row['task'] == 'arc_challenge' else 142)
    assert row['config']['alpha'] / row['rank'] == 4
    assert row['config']['spectral_lambda'] == .01
    assert row['config']['pi_initial'] == 15 and row['config']['pi_next'] == 1

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for index, row in enumerate(rows):
        folder = root / f'full-{index}-fixture'
        identity = {'config': row['config'], 'method': row['method'], 'task': row['task']}
        write_json(folder / 'run_config.json', identity)
        write_json(folder / 'summary.json', {'validation/acc_norm': .5, 'runtime/train_seconds': 10.})
        write_json(folder / 'wandb.json', {'url': 'https://wandb.ai/fixture/project/runs/fixture'})
        assert completed(root, row) is None
        write_json(folder / 'test/summary.json', {'test/acc_norm': .6})
        assert completed(root, row) is None
        write_json(folder / 'test/wandb_synced.json', {})
        assert completed(root, row) == folder
    report = collect(root)
    assert len(report) == 6
    assert all(row['validation_acc_norm'] == .5 and row['test_acc_norm'] == .6 for row in report)
print('Six inherited Colab routes, 70/142 updates, completion gating and report verified.')
