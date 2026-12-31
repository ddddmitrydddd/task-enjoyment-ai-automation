import pandas as pd,numpy as np,statsmodels.api as sm
from pathlib import Path
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from sklearn.model_selection import GroupKFold,cross_val_score
from sklearn.linear_model import LinearRegression
p=Path(__file__).resolve().parent; d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); y='Automation Desire Rating'; cap='expert_Automation Capacity Rating'; worker='worker_code'; task='Task ID'; occ='O*NET-SOC Code'
blocks={'capability':[cap],'task requirements':[c for c in d if c.startswith('expert_') and c not in [cap,'expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance'],'occupation':[c for c in d if c.startswith('onet_')],'worker perceptions':['Enjoyment Rating','Core Skill Rating','Job Security Rating']}
rows=[]; co=[]; cols=[]
for name,add in blocks.items():
 cols+=add
 for mode in ['pooled','within worker']:
  use=[c for c in cols if mode=='pooled' or c not in blocks['occupation']]; a=d[[y]+use].copy(); a=(a-a.mean())/a.std();
  if mode=='within worker': a=a-a.groupby(d[worker]).transform('mean')
  m=sm.OLS(a[y],sm.add_constant(a[use])).fit(); groups=pd.factorize(d[worker])[0]; tasks=pd.factorize(d[task])[0]; cov=cov_cluster_2groups(m,groups,tasks)[0]; se=np.sqrt(np.maximum(np.diag(cov),0)); rows.append({'block':name,'mode':mode,'r2':m.rsquared,'n':len(a)})
  for c,b,s in zip(m.params.index,m.params,se): co.append(dict(block=name,mode=mode,variable=c,beta=b,se=s,lo=b-1.96*s,hi=b+1.96*s))
 for group in [worker,occ]:
  scores=cross_val_score(LinearRegression(),d[cols],d[y],groups=d[group],cv=GroupKFold(5),scoring='r2'); rows.append(dict(block=name,mode='held out '+group,r2=scores.mean(),n=len(d)))
pd.DataFrame(rows).to_csv(p/'model_comparison.csv',index=False); pd.DataFrame(co).to_csv(p/'coefficients.csv',index=False); print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(co).query('block=="worker perceptions" and mode=="within worker"').to_string(index=False)); print(pd.DataFrame(co).query('block=="occupation" and mode=="pooled"').to_string(index=False)); print(d.groupby('Enjoyment Rating')[y].agg(['mean','size'])); print(d['Self-reported Expertise'].value_counts())
