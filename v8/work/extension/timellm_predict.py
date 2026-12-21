"""Evaluate the selected language-backbone Time-LLM implementation on history-only inputs."""
from pathlib import Path
import argparse,sys,json,numpy as np,torch,hashlib,time

def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(a):
    here=a.project.resolve()/'experiments/minimal_campaign_20261211'
    sys.path.insert(0,str(here))
    import timellm_train_v2 as tm
    review=json.loads((a.run/'fit.json').read_text())
    h=review['h'];seed=review['seed']
    model,_=tm.construct(h,seed)
    assert review['implementation']==digest(Path(tm.__file__))
    ck=a.run/'selected_trainable.pt'
    assert review['sha']==digest(ck)
    saved=torch.load(ck,map_location='cpu',weights_only=True)
    assert set(saved)=={key for key,p in model.named_parameters() if p.requires_grad}
    result=model.load_state_dict(saved,strict=False)
    assert not result.unexpected_keys
    model.eval()
    labels=json.loads((a.input/'metadata.json').read_text())
    for cohort in (['original','external']if h==24 else ['original']):
        source=a.input/f'{cohort}_h{h}.npz'
        with np.load(source,allow_pickle=False)as z:
            assert set(z.files)=={'x','sid','w'}
            x,sid,w=[z[k]for k in ('x','sid','w')]
        assert len(w)==len(set(w))and x.shape==(len(w),96)
        dest=a.run/f'{cohort}.npz'
        begin=time.monotonic();forecasts=[]
        with torch.no_grad():
            for j,v in enumerate(x):
                frame=torch.tensor(v[None,:,None],device='cuda',dtype=torch.float32)
                forecasts.append(tm.predict(model,frame,labels[str(sid[j])])[0].float().cpu().numpy())
                if (j+1)%500==0:print(cohort,j+1,flush=True)
        p=np.asarray(forecasts,dtype=float)
        assert p.shape==(len(w),h)and np.isfinite(p).all()
        np.savez_compressed(dest,w=w,p=p)
        (a.run/f'{cohort}.json').write_text(json.dumps(dict(sha=digest(dest),base=review['sha'],n=len(w),h=h,
                  input=digest(source),metadata=digest(a.input/'metadata.json'),seed=seed,sec=time.monotonic()-begin),indent=2))
    print('Evaluated',h,seed,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['project','input','run']:parser.add_argument('--'+arg,required=True,type=Path)
    run(parser.parse_args())
