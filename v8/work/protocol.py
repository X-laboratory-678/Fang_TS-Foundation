"""Experiment registry for TS-Foundation numerical schedules. NumPy is not needed to list training commands."""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import shlex
import subprocess
import sys

WORK = Path(__file__).resolve().parent
DOMS = ('electricity', 'environment', 'finance', 'industrial', 'mobility', 'retail')
SEEDS = (11, 29, 47)
ACTIVATIONS = ('k50_sft', 'k50_igatpa', 'k512_sft', 'k512_igatpa')
BASIS = (
    'last', 'mean', 'lag7', 'lag24', 'med24', 'lag96',
    'adap_lag', 'local_ar8', 'damped_trend', 'sparse_med',
    'lvl_med24', 'med7',
)


@dataclass(frozen=True)
class Run:
    name: str
    kind: str
    horizon: int = 24
    seed: int = 11
    arch: str = 'llama'
    exclude_domain: str = ''
    stage0: str = 'stage0_llama_v25_h24'
    stage0_samples: int = 96000
    stage1_epochs: int = 4
    batch_size: int = 48
    active_basis_k: int = 12
    blank_prompt: bool = False
    no_cpsc: bool = False
    replay_frac: float = .25
    anchor_lora: float = 400.
    anchor_head: float = 15.
    wrapper: str = ''

    @property
    def key(self):
        return f'{self.kind}_{self.seed}'

    def command(self, root):
        src = WORK / 'tsfoundation_v25'
        out = root / self.name
        prog = [str(src / 'stage1_controls.py'), self.wrapper] if self.wrapper else [str(src / 'train_v25.py')]
        args = [sys.executable, '-B'] + prog
        for k, v in asdict(self).items():
            if k in ('name', 'kind', 'stage0', 'wrapper') or v == '':
                continue
            if isinstance(v, bool):
                if v:
                    args.append('--' + k)
            else:
                args += ['--' + k, str(v)]
        if self.kind == 'prior':
            args += ['--stage0_only']
        elif self.stage0 and self.stage0 != self.name:
            args += ['--stage0_ckpt', str(root / self.stage0 / 'stage0_synth.pt')]
        args += ['--stage0_epochs', '1' if self.stage0_samples else '0', '--cap_real', '4500']
        return args + ['--out_dir', str(out)]


def registry():
    for h in (3, 24):
        s0 = f'stage0_llama_v25_h{h}'
        yield Run(s0, 'prior', h, stage0=s0, stage1_epochs=0)
        for s in SEEDS:
            yield Run(f'llama_v25_h{h}_s{s}', 'direct', h, s, stage0=s0, stage1_epochs=5 if h == 3 else 4)
        for s in SEEDS:
            yield Run(f'small_v25_h{h}_s{s}', 'small', h, s, 'small',
                      stage0=f'small_v25_h{h}_s11', stage1_epochs=20, batch_size=128,
                      anchor_lora=0., anchor_head=.05)
    for samples, marker, suffix in [(48000, '', '48'), (96000, '_96k', '_continuation')]:
        for abl, tag in [('6basis', 'six'), ('blank', 'generic')]:
            name = f'abl_v25_{abl}{marker}_h24_s11'
            yield Run(name, tag + suffix, stage0=name, stage0_samples=samples,
                      active_basis_k=6 if abl == '6basis' else 12, blank_prompt=abl == 'blank')
    for wrapper, kind, k in [('six', 'six', 6), ('blank', 'generic', 12)]:
        base = '6basis' if k == 6 else 'blank'
        for s in SEEDS:
            yield Run(f'paired96_{wrapper}_h24_s{s}', kind, seed=s,
                      stage0=f'abl_v25_{base}_96k_h24_s11', active_basis_k=k,
                      blank_prompt=k == 12, wrapper=wrapper)
    yield Run('abl_v25_no_stage0_h24_s11', 'abl_no_stage0', stage0='', stage0_samples=0,
              replay_frac=0., anchor_lora=0., anchor_head=0.)
    yield Run('abl_v25_no_cpsc_h24_s11', 'unshifted', no_cpsc=True)
    yield Run('paired96_no_anchor_h24_s11', 'no_anchor', anchor_lora=0., anchor_head=0., wrapper='no_anchor')
    yield Run('paired96_no_shift_repeated_h24_s11', 'repeated', wrapper='no_shift_repeated')
    for legacy in [False, True]:
        for d in DOMS:
            lkind = 'legacy_lodo' if legacy else 'lodo'
            yield Run('llama_v25_lodo'+('' if legacy else '4')+'_h24_'+d, lkind, exclude_domain=d,
                      stage1_epochs=3 if legacy else 4)
            yield Run('small_v25_lodo'+('' if legacy else '20')+'_h24_'+d, lkind,
                      arch='small', exclude_domain=d, stage0='small_v25_h24_s11',
                      stage1_epochs=15 if legacy else 20, batch_size=128, anchor_lora=0., anchor_head=.05)


RUNS = tuple(registry())
BY_NAME = {r.name: r for r in RUNS}
assert len(RUNS) == len(BY_NAME) == 52


def main():
    parser = argparse.ArgumentParser(description='Print the ordered commands for a named run and its prerequisites.')
    parser.add_argument('--run', choices=list(BY_NAME)+['stage2_h3', 'stage2_h24', 'all'])
    parser.add_argument('--out', type=Path, default=Path('runs'))
    parser.add_argument('--execute', action='store_true', help='Actually train, using the documented environment')
    args = parser.parse_args()
    if not args.run:
        if args.execute:
            parser.error('Specify --run to train.')
        print('\n'.join(BY_NAME))
        return
    root = args.out.resolve()
    emitted = set()

    def emit(key):
        if key in emitted:
            return
        emitted.add(key)
        if key.startswith('stage2_h'):
            h = key.split('_h')[1]
            names = [f'llama_v25_h{h}_s{s}' for s in SEEDS]
            for name in names:
                emit(name)
            command = [sys.executable, '-B', str(WORK / 'tsfoundation_v25/stage2_igatpa_v25.py'),
                       '--horizon', h, '--ckpt_dirs'] + [str(root / n) for n in names] + ['--out_dir', str(root / key)]
        else:
            r = BY_NAME[key]
            if r.stage0 and r.stage0 != r.name:
                emit(r.stage0)
            command = r.command(root)
        print(shlex.join(command), flush=True)
        if args.execute:
            dst = root / key
            if dst.exists():
                # Refuse to overwrite old or interrupted runs. Reuse completed prerequisites only.
                if key in BY_NAME and key != args.run and (dst / 'stage0_synth.pt').is_file():
                    if BY_NAME[key].kind == 'prior' or (dst / 'pilot_summary.json').is_file():
                        print('Reusing existing prerequisite:', key, flush=True)
                        return
                raise FileExistsError(dst)
            dst.mkdir(parents=True)
            with (dst / 'train.log').open('w') as logfile:
                subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT, check=True)
    for name in (list(BY_NAME)+['stage2_h3','stage2_h24'] if args.run == 'all' else [args.run]):
        emit(name)


if __name__ == '__main__':
    main()
