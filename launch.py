"""Run the Qwen ARC experiment under the selected Modal profile."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('plan', 'checks', 'setup', 'train', 'status'),
                        default='plan')
    parser.add_argument('--config', type=Path, default=Path('configs/arc_qwen_r8.json'))
    parser.add_argument('--profile', help='Modal profile to use (required for remote operations)')
    args = parser.parse_args()
    stage = args.stage
    config_path = HERE / args.config
    if stage == 'plan':
        from experiments.experiment_plan import load, plan

        config = load(config_path)
        for row in plan(config):
            weight = (f' | lambda {row["config"]["spectral_lambda"]}'
                      if row['method'] == 'norm_direct' else '')
            target = (f' | penalty {row["config"]["spectral_target"]}'
                      if 'spectral_target' in row['config'] else '')
            print(f'{row["task"]} | {row["method"]} | rank {row["rank"]} | '
                  f'seed {row["seed"]} | {row["optimizer_steps"]} updates{weight}{target}')
        return 0

    if not args.profile:
        parser.error('--profile is required for remote operations')

    # Shell-level tokens take precedence over the CLI profile in Modal.
    env = os.environ.copy()
    for key in ('MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET', 'MODAL_PROFILE'):
        env.pop(key, None)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    env['ARC_MODAL_PROTOCOL'] = config['training'].get('protocol') or ''
    env['ARC_MODAL_SECRET'] = config['runtime']['secret_name']
    env['ARC_RESULTS_VOLUME'] = config['runtime']['results_volume']
    env['ARC_CACHE_VOLUME'] = config['runtime']['cache_volume']
    command = [sys.executable, '-X', 'utf8', '-m', 'modal', 'run',
               '--profile', args.profile, '--env', 'main']
    if stage == 'train':
        command.append('--detach')
    command.extend([str(HERE / 'modal_app.py'), '--stage', stage, '--config', str(config_path)])
    return subprocess.run(command, cwd=HERE, env=env).returncode


if __name__ == '__main__':
    raise SystemExit(main())
