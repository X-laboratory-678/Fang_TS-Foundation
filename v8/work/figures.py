"""Render the archived score plots. For the article use Data S1's work/figures.py."""
from pathlib import Path
import json, sys, argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

F = Path(__file__).resolve().parent
G = F / 'figures'
G.mkdir(exist_ok=True)


def read(k):
    return pd.read_csv(F / 'scores' / (k + '.csv'))


ex = json.loads((F / 'scores/examples.json').read_text())

ink = '#143154'
mid = '#53677D'
gray = '#6E7F92'
light = '#D8E0E8'
muted = '#829BAE'
blue = '#134D99'
soft = '#6EA6C8'
b2 = '#134D99'
teal = '#007D75'
gold = '#B65A18'
violet = '#755891'
maroon = '#963F4C'
pale = '#E5EFF8'
mint = '#E6F2EB'
lilac = '#F0ECF5'
cream = '#FAF1E7'
lightbg = '#F5F7F9'

family = 'Liberation Sans' if any(i.name == 'Liberation Sans' for i in font_manager.fontManager.ttflist) else 'DejaVu Sans'
mpl.rcParams.update({
    'svg.fonttype':'none','svg.hashsalt':'tsf-v8','font.family': family, 'font.size': 7.3, 'axes.labelsize': 7.2, 'axes.labelcolor': ink, 'text.color': ink,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.5, 'axes.edgecolor': gray,
    'xtick.color': mid, 'ytick.color': mid, 'xtick.labelsize': 6.7, 'ytick.labelsize': 6.7,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.width': 0.48, 'ytick.major.width': 0.48,
    'axes.axisbelow': True, 'grid.color': light, 'grid.linewidth': 0.4, 'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'stixsans', 'lines.linewidth': 1.1,
    'axes.unicode_minus': True, 'axes.titleweight': 'regular', 'savefig.facecolor': 'white', 'figure.dpi': 120,
})

dom = ['electricity', 'environment', 'finance', 'industrial', 'mobility', 'retail']
long = ['Electricity', 'Air quality', 'Exchange rates', 'Industry', 'Bike rentals', 'Retail']
abbr = ['Power', 'Air', 'FX', 'Industry', 'Bikes', 'Retail']
bases12 = ['last', 'mean', 'lag7', 'lag24', 'med24', 'lag96', 'adap_lag', 'local_ar8', 'damped_trend', 'sparse_med', 'lvl_med24', 'med7']
base_short = ['Last', 'Mean', 'Lag 7', 'Lag 24', 'Med 24', 'Lag 96', 'Adap.', 'AR(8)', 'Damp.', 'Sparse', 'Lvl24', 'Med 7']


def canvas(w, h):
    global fig, a, W, H
    W, H = w, h
    fig = plt.figure(figsize=(w / 72, h / 72), facecolor='white')
    a = fig.add_axes([0, 0, 1, 1], frameon=False, xlim=(0, w), ylim=(h, 0))
    a.axis('off')


def ax(x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def box(x, y, w, h, c='#FFFFFF', line='#495866', r=3.3, lw=0.68, z=1):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', facecolor=c, edgecolor=line, linewidth=lw, zorder=z))


def rect(x, y, w, h, c, line='none', lw=0.5):
    a.add_patch(Rectangle((x, y), w, h, facecolor=c, edgecolor=line, linewidth=lw, zorder=2))


def tx(x, y, t, s=7.4, c=ink, b=False, ha='center', **kw):
    return a.text(x, y, t, fontsize=s, color=c, weight='bold' if b else 'normal', ha=ha, va='center', zorder=5, linespacing=1.08, **kw)


def ln(x, y, X, Y, c=ink, w=0.6, ls='-', **kw):
    a.plot([x, X], [y, Y], color=c, linewidth=w, ls=ls, zorder=3, **kw)


def arr(x, y, X, Y, c=ink, lw=0.85, scale=6, ls='-'):
    a.add_patch(FancyArrowPatch((x, y), (X, Y), arrowstyle='-|>', mutation_scale=scale, linewidth=lw, facecolor=c, edgecolor=c, shrinkA=0.5, shrinkB=0.5, linestyle=ls, zorder=4))


def pan(x, y, t, label=''):
    tx(x, y, t.upper(), 11, blue, True, ha='left')
    if label:
        tx(x + 15, y, label, 9.4, ink, True, ha='left')


def spark(x, y, w, h, data, c=blue, lw=0.7):
    z = np.array(data, dtype='float64')
    z = (z - z.min()) / (np.ptp(z) or 1)
    a.plot(x + np.linspace(0, w, len(z)), y + (1 - z) * h, color=c, lw=lw, zorder=4)


def out(name):
    fig.savefig(G / (name + '.pdf'), metadata={'Title': name, 'Author': 'TS-Foundation', 'CreationDate': None, 'ModDate': None})
    fig.savefig(G / (name + '.svg'), metadata={'Date':None})
    fig.savefig(G / (name + '.png'), dpi=450)
    fig.savefig(G / (name + '_preview.png'), dpi=146)
    plt.close(fig)


def grid(q, d='y'):
    q.grid(axis=d)
    q.tick_params(pad=2)


def marklegend(x, y, txt, c, marker='o', ls='-', s=7.0):
    if ls != 'None':
        ln(x, y, x + 12, y, c, 1.08, ls)
    if marker:
        a.plot(x + 6, y, marker, color=c, ms=2.9, mec=c, mew=0.6, zorder=5)
    tx(x + 16, y, txt, s, ha='left')


def ribbon(x, y, w, n, col):
    for j in range(n):
        rect(x + j * (w / n), y, w / n - 1, 8, col, '#6A7783', 0.42)


def graphical_abstract():
    """The physical timescale and the cross-domain comparison, using all test origins."""
    canvas(500,236)
    tx(5,10,'One daily cycle, two sampling rates',11.4,ink,True,'left')
    tx(495,10,'24-step forecasts',8.7,mid,False,'right')
    ln(5,22,495,22,light,.8)
    tx(5,35,'Measurement',8.45,mid,True,'left')
    tx(134,35,'Previous 96 observations',8.45,mid,True,'left')
    tx(496,35,'Mean weight on yesterday',8.45,mid,True,'right')
    g=read('gates').query("h==24 and method=='direct'").groupby('d')[bases12].mean()
    for i,(d,name,unit,step,k,col)in enumerate([
        ('electricity','Electricity load','Every 15 min',96,'lag96',blue),
        ('mobility','Bicycle demand','Every hour',24,'lag24',teal)]):
        y=57+35*i
        tx(5,y-4,name,9.3,ink,True,'left')
        tx(5,y+7,unit,8.2,mid,False,'left')
        for j in range(96):
            active=j>=96-step
            rect(135+2.25*j,y-6,1.68,13,col if active else '#CAD9E5')
        tx(374,y,'Lag '+str(step),8.65,col,True,'left')
        tx(496,y,f'{100*g.loc[d,k]:.1f}%',11.6,col,True,'right')
        assert g.loc[d].idxmax()==k
    tx(5,119,'Color marks one day of history. The gate weights average all forecast steps, test origins and three model runs.',8.25,mid,False,'left')
    ln(5,132,495,132,light,.8)
    tx(5,146,'Six-domain error reduction',11.4,ink,True,'left')
    tx(495,146,'Ensembles of three runs',8.7,mid,False,'right')
    tab=read('matched_overall').set_index(['h','model'])
    for j,(name,short)in enumerate([('Chronos-2','Chronos-2'),('Moirai-2','Moirai-2'),('TimesFM-2.5','TimesFM-2.5')]):
        tx(163+j*117,165,'vs. '+short,8.55,mid,True,'left')
    for i,(h,col)in enumerate([(3,blue),(24,teal)]):
        y=182+17*i
        tx(5,y,f'TS-Foundation, {h} steps',8.9,col,True,'left')
        for j,name in enumerate(['Chronos-2','Moirai-2','TimesFM-2.5']):
            x=163+j*117
            gain=100*(1-tab.loc[(h,'TSF'),'macro']/tab.loc[(h,name),'macro'])
            assert 0<gain<20
            rect(x,y-3.7,3.0*gain,7.4,col)
            tx(x+3.0*gain+4,y,f'{gain:.1f}%',8.4,col,True,'left')
    tx(5,224,'Seasonal MASE gives equal weight to each domain and to each series within it. All bars start at zero on a common scale.',8.25,mid,False,'left')
    out('graphical_abstract')


def diagram1():
    """Three routes: history features, prompt tokens, and directly constructed history bases."""
    canvas(526,300)
    pan(4,10,'A','One numerical forecaster per horizon across six domains')
    for j,r in enumerate(ex):
        y=29+j*14.35
        tx(6,y,long[j],7.35,ink,ha='left')
        spark(65,y-4.7,43,9.4,r['history'],mid,.66)
        ln(111,y,116,y,muted,.6)
    ln(116,29,116,100.75,muted,.6)
    arr(116,65,131,65)
    box(132,22,116,87,lightbg,light,3,.6)
    tx(190,34,'One input window',8.3,ink,True)
    for i,(msg,c) in enumerate([('Tokenized description',pale),('96 past observations',mint),('3 or 24 lead queries',lilac)]):
        box(139,44+i*20,102,16,c,'none',1.5)
        tx(190,52+i*20,msg,7.45)
    arr(249,65,263,65)
    box(264,22,122,87,'#E7F0FB',blue,4,.8)
    tx(325,35,'Llama-3-8B-Instruct',8.7,blue,True)
    tx(325,49,'4-bit base with LoRA',7.65)
    ln(273,58,377,58,'#B3C6DD')
    tx(325,71,'Gated numerical head',8.1,ink,True)
    tx(325,85,'Trainable components',7.4)
    tx(325,98,'≈ 0.68% of base size',7.5,teal,True)
    arr(386.5,65,399,65)
    tx(462,25,'Hourly bicycle demand',7.8,ink,True)
    r=ex[4]
    assert r['domain']=='mobility'
    q=ax(420,34,97,54)
    q.fill_between(range(1,25),r['lower'],r['upper'],color='#C8DCFA',lw=0)
    q.plot(range(-23,1),r['history'][-24:],c=mid,lw=.9)
    q.plot(range(1,25),r['median'],c=blue,lw=1.3)
    q.axvline(.5,c=muted,ls='--',lw=.55)
    q.set(xlim=(-23,24),xticks=[-18,0,24],yticks=[0,300,600],ylim=(0,max(730,max(r['upper'])*1.03)))
    q.tick_params(labelsize=6.3,length=1.7,pad=1.7)
    tx(464,107,'Rentals/h   ·   24 steps',7.1,mid)
    ln(4,119,522,119,light,.78)
    pan(4,133,'B','How the language model predicts a numerical trajectory')
    # The causal backbone predicts the weights and residuals. The history alone supplies the bases.
    box(5,150,114,113,lightbg,light,3,.65)
    tx(14,161,'Input tokens',8.15,ink,True,'left')
    for j,(name,count,width,col) in enumerate([
        ('Prompt','P',6,pale),('Statistics','1',1,cream),('Coarse','8',8,mint),
        ('Fine','24',24,mint),('Recent','6',6,mint),('Queries','H',5,lilac)]):
        y=174+14.6*j
        tx(14,y,name,7.45,ink,ha='left')
        ribbon(53,y-3.4,42 if width>1 else 6,width,col)
        tx(107,y,count,7.3,mid)
    arr(119,206,134,206)
    box(135,177,94,58,'#E7F0FB',blue,3,.75)
    tx(182,188,'Llama backbone',8.3,blue,True)
    tx(182,203,'Causal attention',7.3)
    tx(182,219,'H query states',7.7,ink,True)
    ln(229,206,238,206)
    ln(238,167,238,247)
    for y in [167,207,247]:arr(238,y,248,y)
    for k,(label,body,c)in enumerate([('12 logits','Softmax weights',pale),('1 residual','Median correction',lilac),('4 gap logits','Softplus(x − 1)',mint)]):
        yy=150+40*k
        box(249,yy,96,33,c,'none',2)
        tx(297,yy+10,label,8.1,ink,True)
        tx(297,yy+23,body,7.25,mid)
        arr(345,yy+16,361,yy+16)
    box(362,150,158,113,'#FFFFFF',light,3,.72)
    tx(441,161,'Weighted history bases',8.2,blue,True)
    tx(441,176,'Level, trend, lag and local AR',7.55)
    ln(371,187,511,187,light)
    tx(441,200,'Add the median residual',7.8,ink,True)
    tx(441,214,'Apply the four ordered gaps',7.55)
    ln(371,227,511,227,light)
    tx(441,240,'Apply the history-based floor',7.55)
    tx(441,254,'H × 5 values in original units',7.7,teal,True)
    # History-to-basis route bypasses the language model.
    ln(59,263,59,282,teal,.8)
    ln(59,282,523.5,282,teal,.8)
    ln(523.5,282,523.5,169,teal,.8)
    arr(523.5,169,518,169,teal,.85,5)
    tx(284,282,'  The 96 observations also supply 12 reference trajectories per window  ',7.6,teal,True,
       bbox=dict(facecolor='white',edgecolor='none',pad=.65))
    out('fig1')


def diagram2():
    canvas(526,284)
    pan(4,10,'A','Chronological target split for each series')
    for x0,x1,caption,c in [(6,263,'Shared training',pale),(263,340,'Adaptation',cream),
                            (340,417,'Validation',lilac),(417,520,'Testing',mint)]:
        rect(x0,24,x1-x0-1,20,c)
        tx((x0+x1)/2,34,caption,7.65,ink,True)
    for x,k in [(6,'0%'),(263,'50%'),(340,'65%'),(417,'80%'),(520,'100%')]:
        ln(x,44,x,47,mid)
        tx(x,54,k,7.2,mid,ha='left' if x==6 else ('right' if x==520 else 'center'))
    tx(263,68,'Targets stay inside one period. Each new forecast may use earlier observations from the preceding period.',7.65,mid)
    ln(5,79,520,79,light,.72)
    pan(4,92,'B','Learning the shared predictor')
    for x0,w,c,ttl,lines in [
        (6,118,cream,'Synthetic training', ['96,000 synthetic windows','Eight process families','One initial state per H']),
        (138,117,pale,'Pooled training', ['Six domains with shifts','25% synthetic replay','Three training seeds']),
        (269,124,lightbg,'Training objective', ['Weighted pinball loss','+ 0.20 D + 0.0001 R','+ two weight penalties']),
        (407,113,mint,'Model selection',['Validation MASE','One state per seed','Average three forecasts'])]:
        box(x0,106,w,68,c,'none',3)
        tx(x0+w/2,117,ttl,8.2,blue if ttl=='Pooled training' else ink,True)
        for j,t in enumerate(lines):
            tx(x0+w/2,134+13.25*j,t,7.35,mid if j==0 else ink)
        if x0!=407:arr(x0+w+.7,140,x0+w+13.5,140)
    ln(5,186,520,186,light,.72)
    pan(4,200,'C','Optional calibration within a target domain')
    box(6,214,116,63,lightbg,light)
    tx(64,225,'Frozen shared model',8.05,ink,True)
    tx(64,241,'50 or 512 earlier origins',7.25)
    tx(64,254,'Same support for both',7.25)
    tx(64,266,'calibration objectives',7.25)
    ln(122,245,130,245);ln(130,228,130,262)
    for j,(n,k,c) in enumerate([('Supervised','Preference weight 0',pale),('With preference','Preference weight 0.25',mint)]):
        cy=228+j*34
        arr(130,cy,138,cy)
        box(139,cy-14,114,28,c,'none',2)
        tx(196,cy-5,n,7.95,ink,True)
        tx(196,cy+6,k,7.05,mid)
        ln(253,cy,261,cy)
    ln(261,228,261,262);arr(261,245,269,245)
    box(270,214,124,63,lilac,'none',3)
    tx(332,225,'20 parameters per fit',8,ink,True)
    tx(332,241,'Purged target blocks',7.5)
    tx(332,254,'Relative gain ≥ 0.5%',7.45)
    tx(332,266,'Paired score ≥ 1.75',7.45)
    ln(394,245,401,245);ln(401,228,401,262)
    for j,(n,k,c) in enumerate([('Both criteria met','Use calibrated output',mint),('Otherwise','Reuse shared forecast',lightbg)]):
        cy=228+34*j
        arr(401,cy,409,cy)
        box(410,cy-14,110,28,c,'none',2)
        tx(465,cy-5,n,7.85,ink,True)
        tx(465,cy+6,k,7.05,mid)
    out('fig2')


def f3():
    import panels
    with mpl.rc_context():
        panels.primary()


def f4():
    import panels
    with mpl.rc_context():
        panels.applications()


def f5():
    canvas(520,258)
    pan(4,9,'A','Backbone comparison at 3 steps')
    pan(267,9,'B','Backbone comparison at 24 steps')
    ov=read('overall').set_index(['h','method'])
    seeds=[11,29,47]
    for j,h in enumerate((3,24)):
        left=5+263*j
        q=ax(left+11,42,229,57)
        marklegend(left+34,27,'TS-Foundation',blue,'o','None',7.45)
        marklegend(left+135,27,'Small encoder',gray,'s','None',7.45)
        pairs=np.array([[ov.loc[(h,f'{k}_{s}'),'mase']for k in ('direct','small')]for s in seeds])
        span=np.ptp(pairs)
        for i,(full,small)in enumerate(pairs):
            q.plot([full,small],[i,i],color='#ACBFD4',lw=1.4)
            q.plot(full,i,'o',color=blue,ms=4.6)
            q.plot(small,i,'s',color=gray,ms=4.1)
            q.text((full+small)*.5,i,f'{100*(1.-full/small):.1f}% lower',ha='center',va='center',
                   size=7.3,color=teal,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=2.0))
            for n,clr,sign in [(full,blue,-1),(small,mid,1)]:
                q.annotate(f'{n:.4f}',(n,i),xytext=(sign*5,0),textcoords='offset points',va='center',
                           ha='left' if sign>0 else 'right',size=7.3,color=clr,weight='bold'if sign<0 else 'normal')
        q.set(yticks=[],ylim=(2.45,-.45),
              xlim=(pairs.min()-.24*span,pairs.max()+.24*span))
        q.spines['left'].set_visible(False)
        q.tick_params(axis='y',length=0,labelsize=7.45)
        q.xaxis.set_major_locator(MaxNLocator(5))
        grid(q,'x')
        tx(left+137,124,'Six-domain MASE',7.6)
    ln(5,136,515,136,light,.7)

    pan(4,150,'C','Effects of changing the forecasting model or training procedure at 24 steps')
    methods=[('direct','TS-Foundation'),('six','Six active bases'),('generic','Generic description'),
             ('small','Small encoder')]
    al=read('ablation_summary')
    scores=al.pivot(index='variant',columns='seed',values='main_m6').loc[[k for k,_ in methods],seeds]
    assert np.isfinite(scores.values).all()
    means=scores.mean(axis=1,skipna=False)
    spread=scores.std(axis=1,ddof=1,skipna=False)
    xp=[9,194,253,312,429,509]
    for i,(x_,t)in enumerate(zip(xp,['Model or control','Minimum','Median','Maximum','Mean ± SD','Change'])):
        tx(x_,168,t,7.8,mid,True,'left'if i==0 else 'right')
    ln(5,175,515,175,muted,.5)
    for j,(k,name)in enumerate(methods):
        yy=183+j*14
        if j==0:rect(5,yy-6.8,510,13.6,pale)
        c=blue if not j else ink
        tx(xp[0],yy,name,8.05,c,j==0,'left')
        order_stats=np.sort(scores.to_numpy(),axis=1)
        for i,val in enumerate(order_stats[j]):
            tx(xp[i+1],yy,f'{val:.4f}',8.15,c,val==order_stats[:,i].min(),'right')
        avg=means[k]
        tx(xp[-2],yy,f'{avg:.4f} ± {spread[k]:.4f}' if np.isfinite(avg) else '–',8.15,c,avg==means.min(),'right')
        tx(xp[-1],yy,f'{avg-means.direct:+.4f}' if j and np.isfinite(avg) else '–',8.15,c,False,'right')
    ln(5,232,515,232,muted,.5)
    tx(8,245,'Three fits per method, each with 96,000 synthetic windows. Change is the control mean minus the TS-Foundation mean.',7.45,mid,ha='left')
    out('fig5')


def f6():
    canvas(524,283)
    pan(4,10,'A','Supervised adaptation on seven external tasks at 24 steps')
    task_names={'SZ_TAXI/15T':'Shenzhen taxi','bizitobs_l2c/H':'BizITObs L2C','covid_deaths':'COVID-19 deaths',
                'ett1/H':'ETT1','jena_weather/H':'Jena weather','m4_hourly':'M4 hourly','restaurant':'Restaurant'}
    data=read('matched_external_tasks').set_index('task').loc[list(task_names)]
    change=100*(1-data['TSF 512']/data.TSF)
    right=518
    for x,t in [(9,'Task'),(161,'Shared'),(228,'Adapted'),(right,'Reduction')]:
        tx(x,29,t,7.9,mid,True,'right' if x>10 else 'left')
    tx(252,29,'Decrease in TS-Foundation MASE (%)',7.9,mid,True,'left')
    ln(5,36,520,36,muted,.6)
    step=14
    height=7*step
    q=ax(252,37,205,height)
    q.barh(range(7),change,height=.56,color=blue,linewidth=0)
    q.set(xlim=(0,31.5),ylim=(6.5,-.5),xticks=[0,5,10,15,20,25,30],yticks=[])
    q.tick_params(axis='x',labelsize=7.15)
    grid(q,'x')
    for j,(k,label) in enumerate(task_names.items()):
        y=44+j*step
        tx(9,y,label,8.,ink,False,'left')
        tx(161,y,f'{data.loc[k,"TSF"]:.4f}',8.15,ink,False,'right')
        tx(228,y,f'{data.loc[k,"TSF 512"]:.4f}',8.15,blue,True,'right')
        tx(right,y,f'{change[k]:.2f}%',8.15,blue,True,'right')
    ln(5,155,520,155,light,.6)
    pan(4,168,'B','Five forecasters trained on the same 512 earlier windows per task')
    r=read('matched_external_overall').set_index('model')
    groups=[('TSF','TS-Foundation'),('Small','Small encoder'),('Chronos-2','Chronos-2'),('Moirai-2','Moirai-2'),('TimesFM-2.5','TimesFM-2.5')]
    stats=['mean','median','geometric']
    xp=[9,186,277,395,516]
    for i,(x,t)in enumerate(zip(xp,['Adapted model','Mean','Median','Geometric mean','Tasks improved'])):
        tx(x,185,t,7.85,mid,True,'right'if i else 'left')
    ln(5,192,520,192,muted,.5)
    rv=r.loc[[k+' 512'for k,_ in groups]]
    for j,(k,n)in enumerate(groups):
        y=200+13.5*j
        v=rv.loc[k+' 512']
        if not j:rect(5,y-6.5,515,13,pale)
        c=blue if not j else ink
        tx(xp[0],y,n,8.05,c,not j,'left')
        for x,col in zip(xp[1:4],stats):
            tx(x,y,f'{v[col]:.4f}',8.15,c,v[col]==rv[col].min(),'right')
        tx(xp[-1],y,f'{int(v.better_tasks)} / 7',8.1,c,False,'right')
    ln(5,262,520,262,muted,.5)
    tx(9,273,'All tasks have equal weight. Improvements compare each model with its own shared forecast. Bold in B marks the lowest MASE.',7.45,mid,ha='left')
    out('fig6')


def fs1():
    canvas(506,350)
    gates=read('gates').query("method=='direct'").groupby(['h','d'])[bases12].mean()
    for j,h in enumerate([3,24]):
        y=9+120*j
        pan(4,y,'AB'[j],f'Average basis weight at {h} steps (%)')
        base_names=['Last','Mean','Lag 7','Lag 24','Med 24','Lag 96','Adaptive','AR(8)','Trend','Recent','Level 24','Med 7']
        x0=65; wi=36.35
        vals=gates.loc[h].loc[dom].values*100
        for i,label in enumerate(base_names):
            tx(x0+(i+.5)*wi,y+17,label,7.1,mid,True)
        cmap=LinearSegmentedColormap.from_list('single_hue',['#F4F7FB','#A1C6EA','#316EAE','#103A74'])
        for k,v in enumerate(vals):
            yy=y+32+k*14
            tx(5,yy,long[k],7.4,ink,ha='left')
            for i,u in enumerate(v):
                rect(x0+i*wi,yy-6.8,wi-.8,13.4,cmap(u/100))
                tx(x0+(i+.5)*wi,yy,f'{u:.1f}',7.15,'white' if u>49 else ink,i==v.argmax())
    ln(5,238,501,238,light)
    pan(4,251,'C','Trajectory variation on changing targets at 24 steps')
    adapted=read('shape_audit').query("h==24 and method=='full50'")
    numeric=read('matched_shapes').query("h==24 and model in ['TSF','Chronos-2']").rename(columns={'model':'method'})
    sh=pd.concat([adapted,numeric],ignore_index=True).set_index(['group','method'])
    for j,(d,name) in enumerate([('non_retail','Five non-retail domains'),('retail','Intermittent retail'),('all','All six domains')]):
        x=5+j*166.5
        n=sh.loc[(d,'TSF'),'n_vary']
        tx(x+1,268,f'{name}  (n = {int(n):,})',7.9,ink,True,'left')
        for i,(dx,lab) in enumerate([(1,'Output'),(110,'Constant'),(157,'Low TV')]):
            tx(x+dx,282,lab,7.05,mid,True,'right' if i else 'left')
        ln(x,288,x+157,288,muted,.5)
        for i,(k,lab) in enumerate([('TSF','TSF ensemble'),('Chronos-2','Chronos-2'),('full50','Adapted text')]):
            tx(x+1,298+14*i,lab,7.35,blue if not i else ink,i==0,'left')
            for dx,col in [(110,'n_flat'),(157,'n_low')]:
                v=sh.loc[(d,k),col]
                tx(x+dx,298+14*i,f'{int(v):,}',7.6,blue if not i else ink,i==0,'right')
    tx(6,342,'Low TV means at most 10% of observed total variation. The two counts can overlap.',7.3,mid,ha='left')
    out('figS1')


def fs2():
    canvas(504,253)
    o=read('by_domain')
    d=read('dynamics')
    for j in [0,1]:
        for i,h in enumerate([3,24]):
            x=4+i*252
            y=9+j*115
            pan(x,y,'ABCD'[j*2+i],['Error','Interval coverage'][j]+f' at {h} steps')
            q=ax(x+30,y+12,207,71)
            table=(d if j else o)
            vals=table[table.h==h].pivot(index='d',columns='method',values='cov' if j else 'mase')
            vals=vals.loc[dom,[f'direct_{s}'for s in (11,29,47)]].values*(100 if j else 1.)
            vals=np.sort(vals,axis=1)
            for k in range(3):
                q.plot(np.arange(6)+(k-1)*.13,vals[:,k],ls='none',marker='os^'[k],color=[muted,blue,teal][k],ms=4)
            q.set_xticks(range(6),abbr)
            if j==0:
                q.set_ylim((.17,.79)if h==3 else (.54,1.25))
                q.set_ylabel('Seasonal MASE',labelpad=1)
            else:
                q.axhline(80,c=gold,lw=1,ls='--')
                q.set(ylim=(64,92), yticks=[65,75,80,85,90])
                q.set_ylabel('Coverage (%)',labelpad=1)
            assert vals.min()>=q.get_ylim()[0] and vals.max()<=q.get_ylim()[1]
            grid(q)
    for k,label in enumerate(['Minimum','Median','Maximum']):
        marklegend(65+k*80,238,label,[muted,blue,teal][k],'os^'[k],'None',7.5)
    marklegend(306,238,'Nominal 80% level',gold,None,'--',7.5)
    out('figS2')


def fs3():
    canvas(504,205)
    pan(4,9,'A','Calibrated forecasts on test windows')
    pan(261,9,'B','Text control on electricity validation')
    ro=read('stage2_readout_overall').set_index(['h','arm'])
    q=ax(41,46,199,110)
    marklegend(22,28,'Supervised',mid,'s','None',7.45)
    marklegend(100,28,'With preference',teal,'o','None',7.45)
    marklegend(185,28,'Shared',gray,None,'--',7.45)
    specs=[(h,k)for h in (3,24)for k in (50,512)]
    for i,(h,k)in enumerate(specs):
        for off,kind,col,mk in [(-.13,'sft',mid,'s'),(.13,'pref',teal,'o')]:
            g=1000*ro.loc[(h,f'k{k}_{kind}'),'delta_ens_vs_shared']
            q.plot([i+off,i+off],[0,g],color=col,lw=1.3)
            q.plot(i+off,g,marker=mk,c=col,ms=4)
    q.axhline(0,c=gray,lw=.8,ls='--')
    q.set(xticks=range(4),xticklabels=[f'{h} steps\nK = {k}' for h,k in specs],xlim=(-.5,3.5),ylim=(-1.05,1.1))
    q.set_ylabel('MASE reduction × 1,000',labelpad=1.8)
    grid(q)
    tx(139,192,'Positive values favor calibration over the shared ensemble.',7.2,mid,ha='center')
    t=read('atpo').query("domain=='electricity' and mode=='direct'").set_index('family')
    one=read('atpo_by_run').query("domain=='electricity' and mode=='direct'").set_index('arm')
    sh=t.loc['P','mae_mean']+t.loc['shared->P','mae_mean']
    marklegend(298,28,'Three-run mean ± SD',blue,'o','None',7.45)
    marklegend(413,28,'One paired fit',mid,'D','None',7.45)
    q=ax(346,46,153,110)
    labels=['Preference','Equal updates','Similar time','Original labels','Reversed labels']
    for j,arm in enumerate(['P','S','T','P11','F11']):
        if j<3:
            e=t.loc[arm,'mae_sd']
            u=t.loc[arm,'mae_mean']
            q.errorbar(u,j,xerr=e,fmt='o',color=blue,ms=4,elinewidth=1.,capsize=2)
        else:
            u=one.loc[arm,'mae'];e=0
            q.plot(u,j,'D',c=mid,ms=3.8)
        q.text(u+e+1,j,f'{u:.2f}',va='center',size=7.05,color=blue if j<3 else mid)
    q.axvline(sh,c=gray,lw=.9,ls='--')
    q.set(yticks=range(5),yticklabels=labels,xlim=(41,74),xticks=[45,55,65],ylim=(4.6,-.6))
    q.tick_params(axis='y',length=0,labelsize=7.35)
    q.spines['left'].set_visible(False)
    q.set_xlabel('MAE (kW)',labelpad=2);grid(q,'x')
    tx(386,192,f'Dashed line marks the shared text model at {sh:.2f} kW.',7.2,mid)
    out('figS3')


if __name__=='__main__':
    funcs={'GA':graphical_abstract,'1':diagram1,'2':diagram2,'3':f3,'4':f4,'5':f5,'6':f6,'S1':fs1,'S2':fs2,'S3':fs3}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',nargs='+',choices=list(funcs))
    parser.add_argument('--out',type=Path, help='Optional separate output directory')
    args=parser.parse_args()
    print("Drawing archived plots. For the article, use scripts/verify_reproducibility.py "
          "--data-s1 /path/to/Data_S1.zip --plot from the repository root.", flush=True)
    if args.out:
        G=args.out.resolve()
        G.mkdir(parents=True,exist_ok=True)
    import panels
    panels.figs=G
    for name in args.only or funcs:
        with mpl.rc_context():
            funcs[name]()
        print('Rendered figure',name)
