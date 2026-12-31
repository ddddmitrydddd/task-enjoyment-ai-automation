"""Recreate report figures from the released aggregate results."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
p=Path(__file__).resolve().parent.parent; r=p/'results'; out=p/'figures';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#172c3b','text.color':'#172c3b','axes.edgecolor':'#7f909c','figure.facecolor':'white','axes.facecolor':'white'})
def save(fig,name):
 fig.savefig(out/name,dpi=200,bbox_inches='tight',facecolor='white');plt.close(fig)
a=pd.read_csv(r/'5-step8-contrasts.csv').iloc[:4]
fig,ax=plt.subplots(figsize=(7.3,2.6),layout='constrained')
x=np.arange(4);ax.errorbar(x,a.estimate,yerr=[a.estimate-a.lo,a.hi-a.estimate],fmt='o',color='#174d65',capsize=4,lw=2);ax.axhline(0,color='#abb8bd',lw=1);ax.set(xticks=x,xticklabels=['1 → 2','2 → 3','3 → 4','4 → 5'],ylabel='Change in desire score',xlabel='Adjacent enjoyment categories',ylim=(-.75,.05))
for i,v in enumerate(a.estimate):ax.text(i+.12,v,f'{v:.3f}',va='center',fontsize=9)
save(fig,'5-enjoyment-contrasts.png')
d=pd.read_csv(r/'5-step25-enjoyment_desire_counts.csv',index_col=0); f=d.div(d.sum(axis=1),axis=0)*100
fig,ax=plt.subplots(figsize=(7.3,2.8),layout='constrained');bottom=np.zeros(len(f))
for c,color in zip(f.columns,['#24495e','#5a8295','#d5d9da','#e5ae76','#b65831']):
 ax.bar(f.index.astype(str),f[c],bottom=bottom,label=c,color=color,width=.72)
 bottom+=f[c].to_numpy()
ax.set(xlabel='Enjoyment category',ylabel='Percent of ratings',ylim=(0,100)); ax.legend(title='Desire score',ncols=5,loc='upper center',bbox_to_anchor=(.5,1.26),frameon=False)
save(fig,'5-response-distribution.png')
z=pd.read_csv(r/'5-step25-group_cv_folds.csv'); base=z.groupby(['held_out_group','model']).r2.mean()
n=pd.read_csv(r/'5-step21-summary.csv')
values=[n.query("subset=='all' and model=='features'").r2.iloc[0],n.query("subset=='all' and model=='worker'").r2.iloc[0],base.loc[('worker_code','features')],base.loc[('O*NET-SOC Code','features')],base.loc[('worker_code','capability only')],base.loc[('O*NET-SOC Code','capability only')]]
labels=['Random rows: features','Random rows: + worker ID','Held-out workers: features','Held-out occupations: features','Held-out workers: capability','Held-out occupations: capability']
fig,ax=plt.subplots(figsize=(7.3,3.0),layout='constrained');y=np.arange(len(values));ax.barh(y,np.array(values)*100,color=['#7c9cab','#174d65','#367c75','#367c75','#b6c1c5','#b6c1c5']);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set(xlabel='Mean cross-validated R² (%)',xlim=(0,40));ax.axvline(0,color='#7f909c',lw=.8)
for j,v in enumerate(values):ax.text(v*100+.6,j,f'{v*100:.2f}%',va='center',fontsize=9)
save(fig,'5-prediction.png')
