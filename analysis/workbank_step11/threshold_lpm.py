from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
from scipy.stats import t
p=Path(__file__).resolve().parent; d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); w='worker_code'; o='O*NET-SOC Code'; y='Automation Desire Rating'; e='Enjoyment Rating'
d=d[d.groupby(w)[w].transform('size')>1].copy()
controls=[c for c in d if c.startswith('expert_') and c not in ['expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance','Core Skill Rating','Job Security Rating']
X=pd.concat([pd.get_dummies(d[e],prefix='enjoy',dtype=float).drop(columns='enjoy_1'),d[controls],pd.get_dummies(d['Self-reported Expertise'],drop_first=True,dtype=float),pd.get_dummies(d['Task Type'],drop_first=True,dtype=float)],axis=1)
# Within-worker threshold probability models, no assumption of equal outcome spacing.
X=X-X.groupby(d[w]).transform('mean'); X=X.loc[:,X.std()>1e-10]; rows=[]
for k in range(1,5):
 Y=(d[y]>k).astype(float); Y=Y-Y.groupby(d[w]).transform('mean'); m=sm.OLS(Y,X).fit(cov_type='cluster',cov_kwds={'groups':d[o]},use_t=True)
 for a,b in [(1,2),(2,3),(3,4),(4,5),(1,5)]:
  c=np.zeros(X.shape[1]);c[X.columns.get_loc(f'enjoy_{b}')]=1
  if a!=1:c[X.columns.get_loc(f'enjoy_{a}')]=-1
  r=m.t_test(c);rows.append([k,f'{a}-{b}',r.effect.item(),*r.conf_int()[0],float(r.pvalue)])
 c=np.zeros(X.shape[1]);c[0]=4/3;c[3]=-1/3;r=m.t_test(c);rows.append([k,'first minus mean later',r.effect.item(),*r.conf_int()[0],float(r.pvalue)])
out=pd.DataFrame(rows,columns=['threshold','contrast','estimate','lo','hi','p']);out.to_csv(p/'thresholds.csv',index=False);print(out.to_string(index=False));print(len(d),d[w].nunique())
