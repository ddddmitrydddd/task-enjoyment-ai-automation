import pandas as pd,numpy as np,statsmodels.api as sm
from pathlib import Path
from scipy.stats import t
p=Path(__file__).resolve().parent; d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); y='Automation Desire Rating'; cap='expert_Automation Capacity Rating'; w='worker_code'; o='O*NET-SOC Code'
cols=[cap]+[c for c in d if c.startswith('expert_') and c not in [cap,'expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance']+[c for c in d if c.startswith('onet_')]+['Enjoyment Rating','Core Skill Rating','Job Security Rating']
rows=[]
for mode in ['pooled','within worker']:
 a=d.copy(); use=[c for c in cols if mode=='pooled' or not c.startswith('onet_')]; z=(a[[y]+use]-a[[y]+use].mean())/a[[y]+use].std();
 if mode=='within worker':
  keep=a.groupby(w)[w].transform('size')>1; a=a.loc[keep]; z=z.loc[keep]; z=z-z.groupby(a[w]).transform('mean'); X=z[use]
 else: X=sm.add_constant(z[use])
 m=sm.OLS(z[y],X).fit(); n=len(a); k=np.linalg.matrix_rank(X); G=a[o].nunique(); scores=X.mul(m.resid,axis=0).groupby(a[o]).sum().values; bread=np.linalg.pinv(X.T@X); cov=bread@scores.T@scores@bread*(G/(G-1))*((n-1)/(n-k)); se=np.sqrt(np.diag(cov)); crit=t.ppf(.975,G-1)
 # nested worker effects are not counted twice in cluster correction; alternative full df shown
 fullfactor=np.sqrt((n-k)/(n-k-(a[w].nunique() if mode=='within worker' else 0)))
 for c,b,s in zip(X.columns,m.params,se): rows.append(dict(mode=mode,variable=c,beta=b,se=s,lo=b-crit*s,hi=b+crit*s,full_df_se=s*fullfactor,n=n,clusters=G,workers=a[w].nunique()))
r=pd.DataFrame(rows); r.to_csv(p/'occupation_clustered.csv',index=False); print(r.to_string(index=False))
