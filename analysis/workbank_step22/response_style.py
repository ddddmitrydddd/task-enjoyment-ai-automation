import pandas as pd,numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from pathlib import Path
p=Path(__file__).resolve().parent
d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); y='Automation Desire Rating'; w='worker_code'; cols=['Enjoyment Rating','Core Skill Rating','Job Security Rating']; rows=[]
for seed in range(10):
 for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(d)):
  a,b=d.iloc[tr].copy(),d.iloc[te].copy(); g=a.groupby(w); means=g[cols+[y]].mean(); counts=g.size(); extremes=a[cols].isin([1,5]).mean(axis=1).groupby(a[w]).mean(); center=a[cols].eq(3).mean(axis=1).groupby(a[w]).mean();
  for f in (a,b):
   for c in cols: f['hist_'+c]=f[w].map(means[c]);
   f['extreme']=f[w].map(extremes); f['center']=f[w].map(center); f['history']=f[w].map(means[y]); f['n']=f[w].map(counts)
  # training features must exclude own row to avoid target leakage
  for c in cols+[y]:
   dest='history' if c==y else 'hist_'+c; a[dest]=(a[dest]*a.n-a[c])/(a.n-1)
  for c,indicator in [('extreme',a[cols].isin([1,5]).mean(axis=1)),('center',a[cols].eq(3).mean(axis=1))]: a[c]=(a[c]*a.n-indicator)/(a.n-1)
  a=a[a.n>=2]; b=b[b.n>=2]; base=cols+['expert_Automation Capacity Rating']; style=['hist_'+c for c in cols]+['extreme','center'];
  for name,features in [('current',base),('style proxies',base+style),('history',base+['history']),('both',base+style+['history'])]:
   m=Ridge(alpha=5).fit(a[features],a[y]); rows.append(dict(seed=seed,fold=fold,model=name,n=len(b),r2=r2_score(b[y],m.predict(b[features]))))
r=pd.DataFrame(rows);r.to_csv(p/'folds.csv',index=False); s=r.groupby('model').agg(r2=('r2','mean'),n=('n','mean'));s.to_csv(p/'summary.csv');print(s)
