"""Paired Stage-1 variants for a fixed 96k synthetic checkpoint, H24.

Use the original trainer with unchanged optimizer and checkpoint rule.
Repeating original examples preserves exposure counts in the no-shift arm.
Generic prompts consume the full-model Stage-1 sampler's random draws.
"""
import json, os, sys
from pathlib import Path
import numpy as np

def main():
    source = Path(os.environ.get('TSF_TRAINER',Path(__file__).resolve().parent))
    sys.path.insert(0,str(source))
    import train_v25 as train
    arg=sys.argv.pop(1)
    if arg not in ('no_shift_repeated','blank','six','no_anchor'):
        raise SystemExit('expected no_shift_repeated, blank, six or no_anchor')
    def value(k):return sys.argv[sys.argv.index(k)+1]
    assert Path(value('--stage0_ckpt')).is_file()
    assert value('--horizon')=='24' and value('--stage1_epochs')=='4' and value('--batch_size')=='48'
    out=Path(value('--out_dir'));out.mkdir(exist_ok=True,parents=True)
    if arg=='no_shift_repeated':
        def identical_copies(x,y,domains,series_ids,window_ids,shifts=(1,2)):
            return {k:np.concatenate([v,v,v],axis=0) for k,v in dict(x=x,y=y,d=domains,sid=series_ids,w=window_ids).items()}
        train.apply_cpsc_shifts_v2=identical_copies
    if arg=='blank':
        assert '--blank_prompt' in sys.argv
        real0=train.make_real_prompts
        synth0=train.make_synth_prompts
        def blank_real(*args,**kw):
            if kw.get('rng') is not None:
                real0(*args,**dict(kw,blank=False))
                kw=dict(kw,rng=None)
            return real0(*args,**kw)
        def blank_synth(ds,feats,horizon,rng,p_drop=1.0):
            synth0(ds,feats,horizon,rng,p_drop=0.10)
            return [f'Forecast the next {horizon} steps from the 96-step numeric history:']*len(ds['d'])
        train.make_real_prompts=blank_real
        train.make_synth_prompts=blank_synth
    if arg=='six':assert value('--active_basis_k')=='6'
    if arg=='no_anchor':assert float(value('--anchor_lora'))==float(value('--anchor_head'))==0.0
    settings=dict(arm=arg,stage0=Path(value('--stage0_ckpt')).parent.name,stage1_seed=int(value('--seed')),stage0_samples=96000,stage1_epochs=4,batch_size=48)
    (out/'controlled_protocol.json').write_text(json.dumps(settings,indent=2))
    print(settings,flush=True)
    train.main()
if __name__=='__main__':main()
