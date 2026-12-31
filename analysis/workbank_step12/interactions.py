from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
p=Path(__file__).resolve().parent; d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); w='worker_code'; o='O*NET-SOC Code'; y='Automation Desire Rating'; e='Enjoyment Rating'; cap='expert_Automation Capacity Rating'
d=d[d.groupby(w)[w].transform('size')>1].copy()
controls=[c for c in d if c.startswith('expert_') and c not in ['expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance','Core Skill Rating','Job Security Rating']
D=pd.get_dummies(d[e],prefix='enjoy',dtype=float).drop(columns='enjoy_1'); X=pd.concat([D,d[controls],pd.get_dummies(d['Self-reported Expertise'],drop_first=True,dtype=float),pd.get_dummies(d['Task Type'],drop_first=True,dtype=float)],axis=1)
for c in D: X['int_'+c]=D[c]*(d[cap]-3)
X=X-X.groupby(d[w]).transform('mean'); X=X.loc[:,X.std()>1e-10]; Y=d[y]-d.groupby(w)[y].transform('mean'); m=sm.OLS(Y,X).fit(cov_type='cluster',cov_kwds={'groups':d[o]},use_t=True)
R=np.zeros((4,X.shape[1])); rows=[]
for i in range(1,6):
 c=np.zeros(X.shape[1]); c[X.columns.get_loc(cap)]=1
 if i>1:
  j=X.columns.get_loc('int_enjoy_'+str(i)); c[j]=1; R[i-2,j]=1
 r=m.t_test(c); rows.append([i,r.effect.item(),*r.conf_int()[0],float(r.pvalue)])
out=pd.DataFrame(rows,columns=['enjoyment','capability_slope','lo','hi','p']); out.to_csv(p/'slopes.csv',index=False); test=str(m.f_test(R)); (p/'joint_test.txt').write_text(test+'\n'); print(out.to_string(index=False)); print(test)
