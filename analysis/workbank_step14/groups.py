from pathlib import Path
import pandas as pd,numpy as np,statsmodels.api as sm
p=Path(__file__).resolve().parent
d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); w='worker_code'; o='O*NET-SOC Code'; y='Automation Desire Rating'; e='Enjoyment Rating'
d=d[d.groupby(w)[w].transform('size')>1].copy(); d['major']=d[o].str[:2]
controls=[c for c in d if c.startswith('expert_') and c not in ['expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance','Core Skill Rating','Job Security Rating']
X=pd.concat([d[[e]+controls],pd.get_dummies(d['Self-reported Expertise'],drop_first=True,dtype=float),pd.get_dummies(d['Task Type'],drop_first=True,dtype=float)],axis=1); X=X-X.groupby(d[w]).transform('mean'); Y=d[y]-d.groupby(w)[y].transform('mean')
counts=d.groupby('major')[o].nunique(); eligible=counts[counts>=5].index; d['group']=d.major.where(d.major.isin(eligible),'other'); rows=[]
for g in sorted(d.group.unique()):
 ix=d.group==g; a=X.loc[ix]; a=a.loc[:,a.std()>1e-10]; m=sm.OLS(Y[ix],a).fit(cov_type='cluster',cov_kwds={'groups':d.loc[ix,o]},use_t=True); rows.append([g,ix.sum(),d.loc[ix,w].nunique(),d.loc[ix,o].nunique(),m.params[e],*m.conf_int().loc[e]])
out=pd.DataFrame(rows,columns=['group','ratings','workers','occupations','enjoyment_slope','lo','hi']);out.to_csv(p/'groups.csv',index=False);print(out.to_string(index=False))
rows=[]
for g in sorted(d.group.unique()):
 ix=d.group!=g; m=sm.OLS(Y[ix],X.loc[ix]).fit();rows.append([g,m.params[e]])
pd.DataFrame(rows,columns=['excluded_group','slope']).to_csv(p/'leave_group_out.csv',index=False);print(rows)
