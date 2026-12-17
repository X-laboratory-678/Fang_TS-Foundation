"""Inspect learned 6-basis spectral anchor gate weights across domains, prompts, and horizons.

Reads directly from packaged raw gate logs in evidence/direct_predictions_evidence.zip
to reproduce the emergent domain routing and horizon phase-transition table.
"""
import json
import zipfile
from pathlib import Path
import numpy as np

from tsfoundation.features import BASIS_NAMES, DOMAINS

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_ZIP = REPO_ROOT / 'evidence' / 'direct_predictions_evidence.zip'


def load_mean_gates(zf: zipfile.ZipFile, run_names):
    loaded = [json.loads(zf.read(f'direct_tsf/{rn}/test_stage1_gates.json')) for rn in run_names]
    out = {}
    for dom in DOMAINS:
        out[dom] = {b: float(np.mean([g[dom][b] for g in loaded])) for b in BASIS_NAMES}
    return out


def print_table(title: str, gates_by_dom: dict) -> None:
    print(f'\n{title}')
    header = f'{"Domain":<13}' + ''.join(f'{b:>8}' for b in BASIS_NAMES)
    print(header)
    print('-' * len(header))
    for dom in DOMAINS:
        row = f'{dom:<13}' + ''.join(f'{gates_by_dom[dom][b]:8.3f}' for b in BASIS_NAMES)
        print(row)


def main() -> None:
    with zipfile.ZipFile(EVIDENCE_ZIP) as zf:
        dom_h24 = load_mean_gates(zf, [
            'v4shift_llama_domain_h24_s11',
            'v4shift_llama_domain_h24_s29',
            'v4shift_llama_domain_h24_s47',
        ])
        blk_h24 = load_mean_gates(zf, [
            'v4shift_llama_blank_h24_s11',
            'v4shift_llama_blank_h24_s47',
        ])
        dom_h3 = load_mean_gates(zf, [
            'v4shift6_llama_domain_h3_s29',
            'v4shift_llama_domain_h3_s47',
        ])

    print_table('H=24 Domain-Prompt (3-seed mean)', dom_h24)
    print_table('H=24 Blank-Prompt (2-seed mean)', blk_h24)
    print_table('H=3  Domain-Prompt (horizon phase transition)', dom_h3)


if __name__ == '__main__':
    main()
