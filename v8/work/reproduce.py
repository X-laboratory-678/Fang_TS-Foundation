"""Verify v8 data integrity and independently reconstruct the distributed tables on CPU.

This checks saved predictions, selection logs and diagnostic records. It does not
train a model, fetch data, load torch, or require the original filesystem layout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
from rescore import build, ARCHIVES, REF
from protocol import RUNS
from paper_checks import rebuild as rebuild_paper


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1<<20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def integrity():
    if ARCHIVES is None:
        raise FileNotFoundError('Missing evidence directory. Extract the complete release.')
    index = WORK/'DATA_SHA256SUMS'
    seen = set()
    for line in index.read_text().splitlines():
        code, name = line.split('  ',1)
        path = ARCHIVES/name[9:] if name.startswith('evidence/') else WORK/name
        if name in seen or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError('Unexpected manifest entry: '+name)
        if not path.is_file() or code != sha256(path):
            raise ValueError('Missing or changed evidence: '+name)
        seen.add(name)
    expected = {'evidence/'+z+'.zip' for z in ('direct_predictions_evidence','benchmark_controls_evidence')}
    for d in ('inputs','stage2_v25','scores'):
        expected |= {p.relative_to(WORK).as_posix() for p in (WORK/d).rglob('*') if p.is_file() and not p.name.startswith('.')}
    if seen != expected:
        raise ValueError('Unexpected data inventory: '+str(sorted(seen^expected)))
    print('Verified',len(seen),'frozen inputs and outputs.')


def compare_numbers(a, b, key):
    if isinstance(a, dict):
        assert set(a)==set(b),key
        for k in a:
            compare_numbers(a[k],b[k],key+'/'+str(k))
    elif isinstance(a, list):
        assert len(a)==len(b),key
        for i,v in enumerate(a):
            compare_numbers(v,b[i],key+'/'+str(i))
    elif isinstance(a,float):
        assert np.isclose(a,b,rtol=2e-9,atol=2e-9),key
    else:
        assert a==b,key


def verify(rebuilt, frozen):
    expected = {f.name for f in frozen.iterdir() if f.is_file() and not f.name.startswith('.')}
    assert expected == {f.name for f in rebuilt.iterdir()}, 'Scored file inventory differs'
    copied = 0
    for name in sorted(expected):
        a,b = frozen/name,rebuilt/name
        if (REF/name).exists():
            assert sha256(a)==sha256(b)==sha256(REF/name),name
            copied += 1
        elif name.endswith('.json'):
            compare_numbers(json.loads(a.read_text()),json.loads(b.read_text()),name)
        else:
            x,y = pd.read_csv(a),pd.read_csv(b)
            # Round-off in otherwise invariant unit transforms depends on BLAS.
            atol = 5e-6 if name=='scaling.csv' else 2e-9
            pd.testing.assert_frame_equal(x,y, check_dtype=False, check_exact=False, rtol=2e-8,atol=atol,obj=name)
    print('Verified',len(expected)-copied,'recomputed tables and figure inputs, plus',copied,'archived reference files.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='Retain recomputed tables in a new directory')
    parser.add_argument('--supplement-work', type=Path, help='Compare with the work directory from Data S1')
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O so that assertions are enabled.')
    integrity()
    with tempfile.TemporaryDirectory(prefix='tsf_v8_') as td:
        out = args.out if args.out else Path(td)/'scores'
        build(out)
        verify(out, WORK/'scores')
        read = lambda name: pd.read_csv(out/(name+'.csv'))
        book = read('v25_run_table')
        assert len(book)==len(RUNS) and book.run.nunique()==len(book)
        assert len(read('cv_replay'))==213 and len(read('stage2_readout_epochs'))==144
        assert read('temporal_overlap').common_targets.sum()==0
        assert read('augmented_separation').common_targets.sum()==0
        assert len(read('gift_series'))==262
        # Validate the scope explicitly. The complete tables have already been replayed.
        assert len(read('matched_target_update_runs'))==105
        assert len(read('forward_runs'))==105 and len(read('forward_selection'))==35
        assert len(read('forward_series'))==4031
        assert read('forward_counts').test.sum()==17561
        assert len(read('matched_language_epochs').query("seed!=11"))==44
        assert read('matched_checkpoints').query("model=='Time-LLM' and seed!=11").executed.eq(2200).sum()==4
        receipts = json.loads((WORK/'inputs/forward48/replay_receipts.json').read_text())
        traces = json.loads((WORK/'inputs/forward48/forecast_hashes.json').read_text())
        repeat = {a['task']:a for a in traces if a['method']=='TSF' and a['seed']==11 and a['mode']=='Shared'}
        assert len(receipts)==len(repeat)==7
        assert {a['task'] for a in receipts}==set(repeat)
        for a in receipts:
            b=repeat[a['task']]
            assert a['points_file_1']==b['points'] and a['source']==b['source']
            assert a['values']==b['n']*48 and a['unequal']==0
        print('24-step and 48-hour update records checked. Hourly test origins:',read('forward_counts').test.sum())
        print('H=24 domain holdout, matched pair:')
        print(read('lodo_v25_paired')[['subset','tsf','small','wins','n_series']].round(6).to_string(index=False))
        print('H=24 ablations, seed scores averaged within each comparison:')
        print(read('paired_ablation').query("metric=='main_m6'")[['variant','n','mean','mean_difference']].round(6).to_string(index=False))
        rebuild_paper(out, args.supplement_work)
        print('PASS. Selection criteria, split identities, test scores, sensitivity analyses, calibration and external summaries match.')


if __name__=='__main__':
    main()
