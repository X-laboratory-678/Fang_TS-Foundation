"""Fit a constrained combination of history-based point forecasts on validation only.

The base always carries at least half of the weight. No benchmark comparator is an
input to the TS-Foundation combination. Apply the same selector independently to
every reference model used for a matched-control comparison.
"""
from itertools import combinations_with_replacement
from pathlib import Path
import json,argparse,sys
import numpy as np

HORIZONS=(3,24)
SEEDS=(11,29,47)
MODELS=('TSF','Chronos-2','Moirai-2','TimesFM-2.5','Small','Persistence')
BASIS=('base','context','delta','transition','last','recent','phase','occurrence','temporal','state')
PERIODS={'electricity':96,'environment':24,'finance':5,'industrial':12,'mobility':24,'retail':7}

def recent_reference(x,h):
    # Time since an observation gets an exponential weight, here over a short window.
    return np.broadcast_to(np.average(x[:,-6:],axis=1,weights=.68**np.arange(5,-1,-1))[:,None],(len(x),h))

def calendar_median(x,d,h):
    out=np.empty((len(x),h))
    for dom in np.unique(d):
        p=PERIODS[dom]
        idx=d==dom
        r=96//p
        out[idx]=np.median(x[idx,-r*p:].reshape(-1,r,p),axis=1)[:,np.arange(h)%p]
    return out

def occurrence(x,d,h):
    """Weighted empirical median favoring the latest weeks and corresponding weekday."""
    t=np.arange(-96,0)
    y=np.zeros((len(x),h))
    ii=np.argsort(x,axis=1)
    sx=np.take_along_axis(x,ii,axis=1)
    for j in range(min(7,h)):
        w=np.power(2.,t/28.)*(1+5*(t%7==j))
        cdf=np.cumsum(w[ii],axis=1)
        y[:,j]=sx[np.arange(len(x)),np.argmax(cdf>=.5*w.sum(),axis=1)]
    return y[:,np.arange(h)%7]

def matrix(x,d,h,base,aux):
    # Same candidates and same hyperparameter budget for each base model.
    fixed={'base':base,
        'context':.5*(aux['conv']+aux['dense']),
        'delta':aux['delta'],
        'transition':.5*(aux['tree_level']+aux['tree_deviation']),
        'last':np.broadcast_to(x[:,-1:],(len(x),h)),
        'recent':recent_reference(x,h),
        'phase':calendar_median(x,d,h),
        'occurrence':occurrence(x,d,h),
        'temporal':aux.get('temporal',base),
        'state':aux.get('state',base)}
    a=np.stack([fixed[n]for n in BASIS],axis=2)
    assert a.shape==(len(x),h,len(BASIS)) and np.isfinite(a).all()
    return a

def grid(domain,tier="extended"):
    # Add up to four eighths of correction, restricting support to two extra models.
    assert tier in ('limited','extended')
    idx=list(range(7))
    if domain=='retail':idx.append(BASIS.index('occurrence'))
    if tier=='extended':
        idx.append(BASIS.index('temporal'))
        if domain in ('environment','industrial'):idx.append(BASIS.index('state'))
    out=[]
    for size in range(5):
        for q in combinations_with_replacement(idx[1:],size):
            if len(set(q))<=2:
                row=np.bincount(q,minlength=len(BASIS)).astype(float)/8.
                row[0]=1-row.sum()
                out.append(row)
    return np.stack(out)

def origin_weights(sid,scale):
    _,order,n=np.unique(sid,return_inverse=True,return_counts=True)
    return 1/(scale*n[order]*len(n))

def correct(x,points):
    out=points.copy()
    idx=x.min(1)>=0
    out[idx]=np.maximum(out[idx],0.)
    return out

def score_grid(x,d,sid,y,s,mat,dom,options):
    m=d==dom
    hist=x[m]
    labels=y[m]
    prob=origin_weights(sid[m],s[m])
    q=mat[m].reshape(-1,len(BASIS))
    pred=correct(hist,(q@options.T).reshape(len(labels),y.shape[1],-1))
    loss=(np.abs(pred-labels[:,:,None]).mean(1)*prob[:,None]).sum(0)
    return loss

def fit(x,d,sid,target,scale,base,aux,penalty=.01,tier="extended",trace=None):
    """Minimize mean of per-series scaled MAE plus a relative movement penalty."""
    if tier=='extended': assert {'temporal','state'}.issubset(aux)
    h=target.shape[1]
    mat=matrix(x,d,h,base,aux)
    models={}
    records=[]
    for domain in sorted(set(d)):
        opts=grid(domain,tier)
        loss=score_grid(x,d,sid,target,scale,mat,domain,opts)
        rank=loss+penalty*loss[0]*(1-opts[:,0])**2
        j=int(rank.argmin())
        if trace is not None:
            trace[domain]=dict(loss=loss,selected=j,penalty=penalty)
        models[domain]=opts[j].tolist()
        records.append(dict(domain=domain,trials=len(opts),before=float(loss[0]),after=float(loss[j]),
                            weights={k:v for k,v in zip(BASIS,opts[j])if v>0}))
    return models,records

def forecast(x,d,h,base,aux,settings):
    if set(d)-set(settings):raise ValueError('No validated readout for new domain')
    m=matrix(x,d,h,base,aux)
    w=np.array([settings[k]for k in d])
    for name in ('temporal','state'):
        if (w[:,BASIS.index(name)]>0).any()and name not in aux:raise KeyError(name)
    assert (w>=0).all()and np.allclose(w.sum(1),1)and (w[:,0]>=.5).all()
    return correct(x,(m*w[:,None,:]).sum(-1))

def aggregate(values):
    return np.mean(np.stack(values),axis=0,dtype=np.float64)
