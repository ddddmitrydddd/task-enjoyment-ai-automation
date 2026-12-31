from pathlib import Path
import pandas as pd, numpy as np
from itertools import combinations
from scipy.stats import pearsonr
p=Path(__file__).resolve().parent; root=p.parent
r=pd.read_csv(root/'expert_rated_technological_capability.csv').drop_duplicates(); d=pd.read_csv(root/'workbank_step3/integrated.csv'); k='Task ID'; x='Automation Capacity Rating'; y='Automation Desire Rating'; r=r[r[k].isin(d[k])]; assert not r.duplicated([k,'User ID']).any()
t=d.groupby(k).agg(y=(y,'mean'),n=('expert_n','first'),occ=('O*NET-SOC Code','first')); g=r.groupby(k)[x]; t['x']=g.mean(); t['sd']=g.std(); pairs=pd.DataFrame([(i,a,b) for i,s in g for a,b in combinations(s,2)],columns=[k,'a','b']); pairs['diff']=(pairs.a-pairs.b).abs(); print('pairs',len(pairs),'exact', (pairs['diff']==0).mean(),'within1',(pairs['diff']<=1).mean(),'mean abs',pairs['diff'].mean()); print('task weighted',pairs.groupby(k)['diff'].mean().mean()); print(t.groupby('n').agg(tasks=('y','size'),x=('x','mean'),y=('y','mean'),sd=('sd','mean')))
# Method-of-moments random task intercept model, independent exchangeable rating errors assumption.
N=len(r); J=len(t); within=((r[x]-r[k].map(t.x))**2).sum()/(N-J); between=(t.n*(t.x-r[x].mean())**2).sum()/(J-1); n0=(N-(t.n**2).sum()/N)/(J-1); tau=(between-within)/n0; print('variance',within,tau,'ICC',tau/(tau+within)); print('mean reliability', (tau/(tau+within/t.n)).mean())
# Randomly split ratings within tasks with >=2 experts; symmetrize correlation and estimate split reliability across tasks.
rng=np.random.default_rng(61); groups=[s.to_numpy() for _,s in g if len(s)>=2]; vals=[]
for _ in range(1000):
 ab=np.array([rng.choice(s,2,replace=False) for s in groups]); vals.append(np.corrcoef(ab.T)[0,1])
print('random single rating correlations',np.quantile(vals,[.025,.5,.975]));
# Same tasks, full average vs random single expert; worker-level correlation.
sub=t[t.n>=3]; b=d[d[k].isin(sub.index)]; full=b[y].corr(b[k].map(sub.x)); vals2=[]
for _ in range(1000):
 draw={i:rng.choice(s.to_numpy()) for i,s in g if i in sub.index}; vals2.append(b[y].corr(b[k].map(draw)))
print('same sample 3+ full',full,'single',np.quantile(vals2,[.025,.5,.975])); t.to_csv(p/'task_reliability.csv'); pairs.to_csv(p/'rating_pairs.csv',index=False); pd.DataFrame({'single_rating_pair_correlation':vals,'single_rating_worker_correlation_3plus':vals2}).to_csv(p/'resampling.csv',index=False)
