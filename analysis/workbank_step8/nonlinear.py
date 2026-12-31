from pathlib import Path
import pandas as pd,numpy as np,statsmodels.api as sm
from scipy.stats import t
p=Path(__file__).resolve().parent; d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); w='worker_code'; o='O*NET-SOC Code'; y='Automation Desire Rating'; e='Enjoyment Rating'
d=d[d.groupby(w)[w].transform('size')>1].copy(); controls=[c for c in d if c.startswith('expert_') and c not in ['expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance','Core Skill Rating','Job Security Rating']; d['expertise']=d['Self-reported Expertise']; X=pd.concat([d[controls],pd.get_dummies(d.expertise,prefix='expertise',drop_first=True,dtype=float),pd.get_dummies(d['Task Type'],prefix='type',drop_first=True,dtype=float)],axis=1); X=X.loc[:,X.nunique()>1]; E=pd.get_dummies(d[e],prefix='enjoy',dtype=float).drop(columns='enjoy_1'); X=pd.concat([E,X],axis=1); X=X-X.groupby(d[w]).transform('mean'); Y=d[y]-d.groupby(w)[y].transform('mean'); m=sm.OLS(Y,X).fit(cov_type='cluster',cov_kwds={'groups':d[o]},use_t=True); rows=[]
for a,b in [(1,2),(2,3),(3,4),(4,5),(1,5)]:
 c=np.zeros(X.shape[1]); c[X.columns.get_loc(f'enjoy_{b}')]=1
 if a!=1:c[X.columns.get_loc(f'enjoy_{a}')]=-1
 r=m.t_test(c); rows.append([f'{a} to {b}',float(r.effect.item()),*r.conf_int()[0],float(r.pvalue)])
c=np.zeros(X.shape[1]); c[0]=4/3;c[3]=-1/3;r=m.t_test(c);rows.append(['first step minus mean later steps',float(r.effect.item()),*r.conf_int()[0],float(r.pvalue)])
R=np.zeros((3,X.shape[1]));
for j in range(3): R[j,j+1]=1;R[j,0]=-(j+2)
f=m.f_test(R); out=pd.DataFrame(rows,columns=['contrast','estimate','lo','hi','p']);out.to_csv(p/'contrasts.csv',index=False); print(out.to_string(index=False));print('nonlinearity',f,'n',len(d),'workers',d[w].nunique()); print(d.groupby(e)[y].agg(['size','mean'])); (p/'test.txt').write_text(str(f)+'\n'+str(d.groupby(e)[y].agg(['size','mean'])))
