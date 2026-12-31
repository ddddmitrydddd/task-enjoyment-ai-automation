from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
p=Path(__file__).resolve().parent; d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); w='worker_code'; o='O*NET-SOC Code'; y='Automation Desire Rating'; e='Enjoyment Rating'; s='Core Skill Rating'; j='Job Security Rating'
d=d[d.groupby(w)[w].transform('size')>1].copy()
controls=[c for c in d if c.startswith('expert_') and c not in ['expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance']
base=pd.concat([pd.get_dummies(d[e],prefix='enjoy',dtype=float).iloc[:,1:],d[controls],pd.get_dummies(d['Self-reported Expertise'],drop_first=True,dtype=float),pd.get_dummies(d['Task Type'],drop_first=True,dtype=float)],axis=1)
Y=d[y]-d.groupby(w)[y].transform('mean'); rows=[]
for label,cols in [('skill only',[s]),('concern only',[j]),('joint',[s,j]),('interaction',[s,j])]:
 X=pd.concat([base,d[cols]],axis=1)
 if label=='interaction': X['skill_x_concern']=(d[s]-3)*(d[j]-3)
 X=X-X.groupby(d[w]).transform('mean'); X=X.loc[:,X.std()>1e-10]; m=sm.OLS(Y,X).fit(cov_type='cluster',cov_kwds={'groups':d[o]},use_t=True)
 for c in cols+(['skill_x_concern'] if label=='interaction' else []):
  rows.append([label,c,m.params[c],*m.conf_int().loc[c],m.pvalues[c],m.rsquared])
out=pd.DataFrame(rows,columns=['model','term','coefficient','lo','hi','p','within_r2']); out.to_csv(p/'results.csv',index=False); print(out.to_string(index=False)); print('within correlation', (d[[s,j]]-d.groupby(w)[[s,j]].transform('mean')).corr().iloc[0,1])
