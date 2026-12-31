import pandas as pd, numpy as np, statsmodels.api as sm
from pathlib import Path
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from scipy.stats import norm
p=Path(__file__).resolve().parent
d=pd.read_csv(p.parent/'workbank_step3/integrated.csv').rename(columns={'Automation Desire Rating':'y','expert_Automation Capacity Rating':'x','O*NET-SOC Code':'occ','Task ID':'task','worker_code':'worker'})
assert d[['y','x','occ','task','worker']].notna().all().all()
rows=[]
for label,a in [('all',d),('3+ experts',d[d.expert_n>=3])]:
 for kind in ['pooled','occupation fixed effects','worker fixed effects']:
  b=a.copy(); x=b.x; y=b.y
  if kind!='pooled':
   g='occ' if kind.startswith('occupation') else 'worker'; x=x-b.groupby(g).x.transform('mean'); y=y-b.groupby(g).y.transform('mean')
  X=sm.add_constant(x); m=sm.OLS(y,X).fit(); cov=cov_cluster_2groups(m,pd.factorize(b.worker)[0],pd.factorize(b.task)[0])[0]; se=np.sqrt(cov[1,1]); beta=m.params['x']; rows.append(dict(sample=label,model=kind,n=len(b),tasks=b.task.nunique(),workers=b.worker.nunique(),beta=beta,se=se,lo=beta-1.96*se,hi=beta+1.96*se,r2=m.rsquared))
r=pd.DataFrame(rows); r.to_csv(p/'models.csv',index=False); print(r.to_string(index=False))
t=d.groupby('task').agg(x=('x','first'),y=('y','mean'),n=('y','size')); print('task correlation',t.x.corr(t.y),'pooled correlation',d.x.corr(d.y)); print('rating counts',d.y.value_counts().sort_index().to_dict()); print('range',d.x.min(),d.x.max()); print('task counts',t.n.describe()); print('worker occ counts',d.groupby('worker').occ.nunique().value_counts()); print('task occ counts',d.groupby('task').occ.nunique().value_counts()); t.to_csv(p/'task_means.csv');
