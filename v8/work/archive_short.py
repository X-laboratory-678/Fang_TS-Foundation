"""Optional assembly of the packaged, de-identified short-horizon validation inputs.
python archive_short.py /path/to/compact_review_20261213/artifacts [dest]
Only the numeric predictions, labels, observation IDs, metadata, and training receipts enter
the derivative files. Source files and parameters stay in the training environment.
"""
from pathlib import Path
import gzip,json,hashlib,sys,io,csv
import numpy as np
root=Path(sys.argv[1]);dest=Path(sys.argv[2]if len(sys.argv)>2 else 'scores');dest.mkdir(exist_ok=True,parents=True)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
data=[];receipts=[];ids=[]
for d in ('electricity','mobility'):
    for seed in (11,29,47):
        name={11:('a'if d=='electricity' else 'b'),29:'s29_'+d,47:'s47'}[seed]
        ctrl={11:d+'_s11',29:'s29_'+d,47:'s47'}[seed]
        run=root/('morn_h3_'+name);base=run/d
        aux=root/('morn_ctl_'+ctrl)/d/'controls'
        parent=read(run/'source.json')
        assert parent['seed']==seed and set(parent['source_domains'])==set(('environment','retail','electricity','industrial','finance','mobility'))
        shared=parent['adapter_sha256']
        cdir=base/'support50/candidates'
        rec=read(cdir/'receipt.json')
        assert not rec['synthetic_fallback'] and not rec['test_accessed'] and rec['source_adapter_sha256']==shared
        pp=lines(cdir/'preferences.jsonl')
        assert len(pp)==rec['accepted_pairs'] and rec['attempted_origins']==50
        for r in pp:
            assert r['source_adapter_sha256']==shared and r['window']['phase']=='preference_train'
            assert r['chosen_mae']<r['rejected_mae']
            ids.append(dict(d=d,seed=seed,window_id=r['window']['window_id'],chosen_mae=r['chosen_mae'],rejected_mae=r['rejected_mae']))
        assert len(set(r['window']['window_id']for r in pp))==len(pp)
        for kind,path in [('shared',base/'support0'),('full50',base/'support50/full/epoch12'),
                        ('truth50',aux/'continued_true_target_supervision/epoch12'),
                        ('time_matched',next((aux/'continued_supervision_time_matched').glob('epoch*'))),
                        ('pref_no_anchor',aux/'preference_without_anchor/epoch12')]:
            r=read(path/'receipt.json');assert not r['test_scored']
            y=path/'validation/predictions.jsonl'
            det=dict(d=d,seed=seed,arm=kind,shared=shared,attempted=rec['attempted_origins'],accepted=rec['accepted_pairs'],
                     predictions_sha=sha(y),receipt_sha=sha(path/'receipt.json'))
            if kind!='shared':
                assert r['source_adapter_sha256']==shared and r['unique_training_origins']==len(pp) and r['seed']==seed
                assert r['learning_rate']==3e-6 and r['beta']==.5
                assert r['eta']==(.2 if kind in ('pref_no_anchor','full50')else 0)
                assert r['anchor']==(0 if kind=='pref_no_anchor' else 1)
                assert sha(path/'policy/adapter_model.safetensors')==r['adapter_sha256']
                det.update({k:r[k]for k in ('optimizer_steps','training_seconds','unique_training_origins','anchor','eta','beta','adapter_sha256','learning_rate')})
            receipts.append(det)
            a=lines(y);assert len(a)==300
            for v in a:
                assert v['phase']=='validation' and v['domain']==d
                u={k:v[k]for k in ('window_id','series_id','prediction','raw_target','invalid')}
                assert np.isclose(np.abs(np.array(u['prediction'])-u['raw_target']).mean(),v['mae'],rtol=1e-8)
                data.append(dict(d=d,seed=seed,arm=kind,**u))
(dest/'h3_validation.jsonl.gz').write_bytes(gzip.compress(('\n'.join(json.dumps(u,separators=(',',':'))for u in data)+'\n').encode(),compresslevel=9,mtime=0))
(dest/'h3_receipts.json').write_text(json.dumps(receipts,indent=1))
with open(dest/'h3_training_ids.csv','w',newline='')as fh:
    cc=csv.DictWriter(fh,fieldnames=ids[0]);cc.writeheader();cc.writerows(ids)
print('Predictions, receipts, accepted origins:',len(data),len(receipts),len(ids))
