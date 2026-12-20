"""Accuracy and daily-pattern panels. Use measured forecast points without smoothing."""
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,PercentFormatter
import matplotlib.lines as ml
import matplotlib.patches as mp
import pandas as pd
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
figs=root/'figures';figs.mkdir(exist_ok=True)
def data(s):return pd.read_csv(root/'scores'/(s+'.csv'))
navy='#143154';blue='#134D99';teal='#007D75';orange='#B65A18';muted='#53677D';light='#D4DFEA';wash='#EFF6FA';violet='#7B6495';ink='#1F2D3D'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],
    'text.color':ink,'axes.labelcolor':ink,'axes.labelsize':8,'font.size':8,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'tsf-v8',
    'lines.linewidth':1.35,'ytick.labelsize':7.6,'xtick.labelsize':7.6,
    'axes.edgecolor':muted,'axes.linewidth':.55,'xtick.color':muted,'ytick.color':muted,
    'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.5,'ytick.major.width':.5,
    'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.pad':3,'ytick.major.pad':3,
    'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':7.5,'savefig.facecolor':'white',
    'figure.facecolor':'white','lines.solid_capstyle':'round'})
def fig(w,h):return plt.figure(figsize=(w,h),dpi=140)
def txt(f,x,y,text,sz=8,color=ink,b=False,ha='left',**kwargs):
    return f.text(x,y,text,fontsize=sz,color=color,fontweight='bold'if b else 'normal',ha=ha,va='center',**kwargs)
def title(f,x,y,letter,t,size=9.4):
    txt(f,x,y,letter,11,blue,True);txt(f,x+.031,y,t,size,navy,True)
def rule(f,x,y,w,col=light):
    f.add_artist(ml.Line2D([x,x+w],[y,y],transform=f.transFigure,color=col,linewidth=.65))
def out(f,name):
    for fmt in ['svg','pdf','png']:
        meta={'Date':None}if fmt=='svg'else({'CreationDate':None}if fmt=='pdf'else {})
        f.savefig(figs/(name+'.'+fmt),dpi=450,metadata=meta)
    f.savefig(figs/(name+'_preview.png'),dpi=145)
    plt.close(f)
def line_leg(f,x,y,items):
    for dx,txt0,col,style in items:
        if style=='fill':
            f.add_artist(mp.Rectangle((x+dx,y-.01),.034,.02,transform=f.transFigure,color=col,linewidth=0))
        else:
            f.add_artist(ml.Line2D([x+dx,x+dx+.034],[y,y],transform=f.transFigure,color=col,lw=1.6,linestyle=style))
        txt(f,x+dx+.043,y,txt0,7.65,ink)
def pair_leg(f,x,y):
    for i,label,col,shape in [(0,'3 steps',blue,'o'),(.127,'24 steps',teal,'s')]:
        f.add_artist(ml.Line2D([x+i],[y],transform=f.transFigure,marker=shape,markersize=4.1,color=col,lw=0))
        txt(f,x+i+.014,y,label,7.6,ink)
def score_card(f,x1,x2,y1,y2,seq,cols,heads,values):
    for xpos,name in zip(cols,heads):txt(f,xpos,y1,name,7.9,muted,True,ha='right')
    rule(f,x1,y1-.021,x2-x1)
    dy=(y1-y2)/len(seq)
    for j,(k,display)in enumerate(seq):
        yy=y1-(j+1)*dy
        if j==0:f.add_artist(mp.Rectangle((x1,yy-dy*.47),x2-x1,dy*.94,transform=f.transFigure,facecolor='#E8F2FC',lw=0,zorder=-1))
        txt(f,x1+.007,yy,display,8.25,blue if j==0 else ink,j==0)
        for x,val in zip(cols,values(k)):
            txt(f,x,yy,val,8.35,blue if j==0 else ink,j==0,ha='right')
    rule(f,x1,y2-dy*.53,x2-x1)
def pairplot(f,box,v,labels,xlim,ticks,fmt='count'):
    ax=f.add_axes(box);ax.set_xlim(*xlim);ax.set_ylim(len(labels)-.42,-.58)
    ax.set_xticks(ticks);ax.set_yticks(range(len(labels)),labels);ax.tick_params(axis='y',length=0,pad=5,labelcolor=ink)
    ax.grid(axis='x',lw=.5,color=light);ax.spines['left'].set_color(light)
    if fmt=='pct':ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    for j,(a,b)in enumerate(v):
        for x0,c,mark,off in [(a,blue,'o',-.196),(b,teal,'s',.196)]:
            yy=j+off
            ax.plot([0,x0],[yy,yy],color=c,lw=1.14,alpha=.68)
            ax.plot([x0],[yy],color=c,lw=0,marker=mark,markersize=3.55,mew=0)
            label=str(int(x0)) if fmt=='count' else f'{x0:.1f}'
            ax.annotate(label,(x0,yy),xytext=(4,-.2),textcoords='offset points',va='center',ha='left',fontsize=7.15,fontweight='bold',color=c)
    return ax
def primary():
    f=fig(7.14,5.19)
    z=data('matched_overall').set_index(['h','model'])
    r=data('matched_pairs').query("model=='TSF' and level=='series'").set_index(['h','comparator'])
    peers=[('Chronos-2','Chronos-2'),('Moirai-2','Moirai-2'),('TimesFM-2.5','TimesFM-2.5'),('Small','Small encoder'),('PatchTST','PatchTST'),('Time-LLM','Time-LLM')]
    assert 'Time-LLM' in z.index.get_level_values('model')
    slots=[('TSF','TS-Foundation')]+peers
    title(f,.014,.963,'A','Three-run ensembles across six domains')
    title(f,.521,.963,'B','Series with lower error for TS-Foundation')
    txt(f,.021,.907,'Seasonal MASE',7.9,muted,True)
    score_card(f,.014,.474,.907,.593,slots,[.368,.465],['3 steps','24 steps'],lambda k:[f'{z.loc[(h,k),"macro"]:.4f}' for h in (3,24)])
    pair_leg(f,.682,.911)
    pairplot(f,[.666,.589,.31,.289],[[r.loc[(h,k),'win']for h in (3,24)] for k,_ in peers],[v for _,v in peers],(0,47.5),[0,10,20,30,42])
    txt(f,.021,.523,'Each entry scores the mean forecast. Lower is better.',7.25,muted)
    txt(f,.668,.515,'Number of series out of 42',7.65,ink)
    rule(f,.014,.473,.966)
    title(f,.014,.426,'C','Error by forecast step at H = 24')
    title(f,.521,.426,'D','Reweighting after excluding one domain')
    line_leg(f,.017,.371,[(0,'TSF',blue,'-'),(.077,'Chronos-2',orange,'--'),(.211,'Moirai-2',teal,':'),(.315,'TimesFM-2.5',violet,'-.')])
    vals=data('matched_lead').query('h==24').set_index('lead').rename(columns={'TSF':'ensemble'})
    ax=f.add_axes([.085,.10,.378,.238]);ax.set_xlim(.7,24.3);ax.set_xticks([1,4,8,12,16,20,24])
    ax.set_ylabel('Seasonal MASE',labelpad=2.2);ax.set_ylim(.20,1.43);ax.set_yticks([.3,.6,.9,1.2])
    ax.axvspan(12.5,24.3,color=wash,zorder=0)
    ax.grid(axis='y',lw=.48,color=light)
    for k,c,sty,lw in [('TimesFM-2.5',violet,'-.',1.05),('Moirai-2',teal,':',1.5),('Chronos-2',orange,'--',1.2),('ensemble',blue,'-',1.7)]:
        ax.plot(vals.index,vals[k],lw=lw,color=c,linestyle=sty)
    ax.set_ylim(.2,max(1.43,vals[['Chronos-2','TimesFM-2.5','ensemble','Moirai-2']].max().max()+.045))
    ax.text(.03,.914,'Steps 13–24',fontsize=7.55,color=navy,fontweight='bold',transform=ax.transAxes)
    late=vals.loc[13:24].mean()
    ax.text(.03,.787,f"{100*(1-late['ensemble']/late['Chronos-2']):.1f}% below Chronos-2",fontsize=7.55,color=navy,transform=ax.transAxes,bbox=dict(facecolor='white',edgecolor='none',pad=.65))
    txt(f,.274,.029,'Forecast step',7.8,ink,ha='center')
    pair_leg(f,.682,.370)
    sens=data('matched_sensitivity').set_index(['h','excluded'])
    drop=[('electricity','Electricity'),('environment','Air quality'),('finance','FX'),('industrial','Industry'),('mobility','Bicycles'),('retail','Retail')]
    pairplot(f,[.668,.100,.31,.238],[[sens.loc[(h,d),'relative']for h in (3,24)]for d,_ in drop],['Excl. '+(v if v=='FX' else v.lower())for _,v in drop],(0,10.45),[0,2,4,6,8,10],fmt='pct')
    txt(f,.822,.029,'MASE reduction vs. Chronos-2',7.8,ink,ha='center')
    out(f,'fig3')
def applications():
    f=fig(7.14,4.08)
    cases={v['domain']:v for v in json.loads((root/'scores'/'dynamic_examples.json').read_text())}
    metrics=data('matched_profile').query("h==24").pivot(index='d',columns='model',values='mae')
    early=data('matched_profile').query('h==3').pivot(index='d',columns='model',values='mae')
    signals=data('matched_paths')
    cases_agg=data('matched_examples').query("model=='Chronos-2'").set_index('sid')
    gates=data('gates').query("method=='direct'").groupby(['h','d']).mean(numeric_only=True)
    line_leg(f,.124,.961,[(0,'Observed',ink,'-'),(.148,'TS-Foundation',blue,'-'),(.352,'Chronos-2',orange,'--'),(.512,'TSF 10th–90th percentiles','#CDDEF6','fill')])
    for j,(d,lab,unit,period,bname)in enumerate([('electricity','Electricity','Load (kW)',96,'lag96'),('mobility','Bicycle rentals','Rentals per hour',24,'lag24')]):
        xx=.011+.502*j
        title(f,xx,.881,'AB'[j],lab+'   /   '+['15-minute data','hourly data'][j],9.4)
        ta=cases[d];ax=f.add_axes([xx+.071,.447,.394,.38])
        sig=signals[signals.window==ta['window']].sort_values('lead')
        assert len(sig)==24 and np.allclose(sig.tsf,ta['median']) and np.allclose(sig.truth,ta['truth'])
        ta['peer']=sig.peer.tolist()
        ta['series_wins_c2']=int(cases_agg.loc[ta['series'],'lower'])
        assert ta['series_n']==cases_agg.loc[ta['series'],'n']
        y=ta['truth'];hr=ta['history'];x=np.arange(1,25);u=np.arange(-23,1)
        ax.axvspan(-23.6,.5,facecolor='#F4F6F9',zorder=0)
        ax.fill_between(x,ta['lower'],ta['upper'],color='#CDDEF6',lw=0,zorder=1)
        ax.plot(np.r_[u,x],hr[-24:]+y,lw=1.22,color=ink,zorder=3)
        ax.plot(x,ta['peer'],lw=1.15,color=orange,linestyle='--',zorder=4)
        ax.plot(x,ta['median'],lw=1.55,color=blue,zorder=5)
        ax.plot(x[::2],np.array(y)[::2],lw=0,marker='o',markerfacecolor=ink,markeredgecolor='white',markersize=2.25,markeredgewidth=.32,zorder=6)
        ax.axvline(.5,ls=(0,(2,2)),color=muted,lw=.8,zorder=2)
        ax.set_xlim(-23.5,24.5);ax.set_xticks([-18,-12,-6,0,6,12,18,24])
        ax.set_ylim(0,max(y+hr[-24:]+ta['upper']+ta['peer'])*1.165)
        ax.yaxis.set_major_locator(MaxNLocator(5));ax.grid(axis='y',lw=.46,color=light)
        ax.set_ylabel(unit,labelpad=2)
        ax.text(.025,.925,'History',transform=ax.transAxes,fontsize=7.7,color=muted)
        ax.text(.54,.925,'Forecast',transform=ax.transAxes,fontsize=7.7,color=muted)
        txt(f,xx+.266,.363,'Step relative to forecast origin',7.7,ink,ha='center')
        sid=ta['series']
        start=data('split_timestamps').query("series_id==@sid and phase=='sft'").iloc[0]
        stamp=pd.Timestamp(start.target_start)+pd.to_timedelta((int(ta['origin'])-int(start.start_index))*[15,60][j],unit='m')
        txt(f,xx+.266,.307,f"From {stamp.strftime('%d %b %Y, %H:%M')}   /   {[6,24][j]} h ahead",7.65,muted,ha='center')
        rule(f,xx+.002,.266,.463)
        txt(f,xx+.004,.217,['All 12 meters   ·   500 origins per horizon','Bicycle rentals   ·   136 origins at 24 steps, 500 at 3'][j],8.5,navy,True)
        ours=metrics.loc[d,'TSF'];peer=metrics.loc[d,'Chronos-2']
        txt(f,xx+.004,.157,f'24-step MAE   {ours:.2f} vs. {peer:.2f} '+['kW','rentals/h'][j]+f'  ({100*(1-ours/peer):.1f}% lower)',8.35,blue,True)
        txt(f,xx+.004,.099,f'Lag {period} (one day)   ·   {gates.loc[(24,d),bname]*100:.1f}% mean weight at H = 24',8.25,ink)
        left=early.loc[d,'TSF'];ref=early.loc[d,'Chronos-2']
        sub=f'3-step MAE   {left:.2f} vs. {ref:.2f} '+['kW','rentals/h'][j]+f'  ({100*(1-left/ref):.1f}% lower)'
        txt(f,xx+.004,.043,sub,7.9,muted)
    out(f,'fig4')
