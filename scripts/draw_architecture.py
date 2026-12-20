"""Draw a standalone, data-free overview of the numerical prediction path."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path as PlotPath

OUT=Path(__file__).resolve().parents[1]/'docs/assets/tsfoundation_architecture.svg'
matplotlib.rcParams.update({'svg.hashsalt':'tsfoundation-overview','svg.fonttype':'none',
    'font.family':'DejaVu Sans','figure.facecolor':'white'})
navy='#102f51'
blue='#1353b0'
teal='#007a70'
edge='#cbd8e7'
fg='#425974'
fig=plt.figure(figsize=(12,3.65))
ax=fig.add_axes([0,0,1,1])
ax.set(xlim=(0,1200),ylim=(365,0))
ax.axis('off')

def text(x,y,t,sz=12,co=navy,fw='normal',al='left'):
    ax.text(x,y,t,ha=al,va='center',size=sz,color=co,weight=fw)

def box(x,y,w,h,bg='#f6f9fc',bd=edge):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=11',
                                  facecolor=bg,edgecolor=bd,linewidth=1.05))

def arrow(x,y,x2,y2,c=fg):
    ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=12,
                                 linewidth=1.4,shrinkA=0,shrinkB=0,color=c))

text(24,30,'From a 96-point history to a numerical forecast',16,navy,'bold')
for x,label in [(25,'INPUTS'),(327,'SHARED ENCODER'),(640,'NUMERICAL HEAD'),(968,'OUTPUT')]:
    text(x,75,label,9.5,fg,'bold')
box(24,96,248,77)
box(24,188,248,80)
text(42,120,'Task description',11.5,navy,'bold')
text(42,150,'Token embeddings',10.6,fg)
text(42,214,'Past measurements',11.5,navy,'bold')
text(42,244,'Patches and statistics',10.6,fg)
box(324,96,260,172,'#eaf2ff',blue)
text(345,126,'Llama-3-8B-Instruct',12.3,blue,'bold')
for n,t in enumerate(['Causal attention','Low-rank adapters','One query per lead']):
    text(345,166+33*n,t,11,navy)
box(636,96,280,172)
text(657,126,'For each forecast step',11.6,navy,'bold')
for n,t in enumerate(['12 mixture weights','1 median correction','4 ordered quantile gaps']):
    text(657,166+33*n,t,11,navy)
box(966,96,210,172,'#e8f7f3',teal)
text(1071,132,'3 or 24 steps',12.4,teal,'bold','center')
for n,t in enumerate(['Median and','four quantiles','in original units']):
    text(1071,173+28*n,t,10.9,navy,'normal','center')
arrow(272,134,323,134)
arrow(272,229,323,229)
arrow(584,182,635,182)
arrow(916,182,965,182)
ax.add_patch(PathPatch(PlotPath([(145,269),(145,324),(325,324)]),lw=1.4,edgecolor=teal,facecolor='none'))
text(544,324,'12 candidate trajectories from history',11,teal,'bold','center')
ax.plot([763,806],[324,324],color=teal,lw=1.4)
arrow(806,324,806,269,teal)
fig.savefig(OUT,metadata={'Date':None,'Title':'TS-Foundation numerical forecasting pathway'})
OUT.write_text(''.join(line.rstrip()+'\n' for line in OUT.read_text().splitlines()))
