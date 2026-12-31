from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from scipy.sparse import hstack,csr_matrix
p=Path(__file__).resolve().parent
d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); y=d['Automation Desire Rating'].to_numpy(); ids=['worker_code','Task ID']; d[ids]=d[ids].astype(str)
num=['Core Skill Rating','Job Security Rating','Importance','Frequency','Relevance']+[c for c in d if c.startswith(('expert_','onet_'))]; cat=['Enjoyment Rating','Self-reported Expertise','Task Type']; d[cat]=d[cat].astype(str)
models={'features':[], 'worker':ids[:1], 'task':ids[1:], 'both':ids}; alphas=[.1,.5,2,5,20,100]
def design(tr,te,cs):
 a,b=d.iloc[tr],d.iloc[te]; s=StandardScaler(); e=OneHotEncoder(handle_unknown='ignore'); X=hstack([csr_matrix(s.fit_transform(a[num])),e.fit_transform(a[cat])]); Z=hstack([csr_matrix(s.transform(b[num])),e.transform(b[cat])]);
 if cs:
  e=OneHotEncoder(handle_unknown='ignore'); X=hstack([X,e.fit_transform(a[cs])]); Z=hstack([Z,e.transform(b[cs])])
 return X.tocsr(),Z.tocsr()
rows=[]
for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=20261229).split(d)):
 for name,cs in models.items():
  losses=np.zeros(len(alphas))
  for i,j in KFold(4,shuffle=True,random_state=fold+91).split(tr):
   a,b=tr[i],tr[j]; X,Z=design(a,b,cs)
   for k,alpha in enumerate(alphas):
    pred=Ridge(alpha=alpha,solver='lsqr').fit(X,y[a]).predict(Z); losses[k]+=mean_squared_error(y[b],pred)
  alpha=alphas[np.argmin(losses)]; X,Z=design(tr,te,cs); pred=Ridge(alpha=alpha,solver='lsqr').fit(X,y[tr]).predict(Z)
  known=d.iloc[te].worker_code.isin(d.iloc[tr].worker_code).to_numpy()
  for subset,m in [('all',np.ones(len(te),bool)),('known worker',known),('unknown worker',~known)]:
   rows.append([fold,name,alpha,subset,m.sum(),r2_score(y[te][m],pred[m]),mean_squared_error(y[te][m],pred[m])**.5])
r=pd.DataFrame(rows,columns=['fold','model','alpha','subset','n','r2','rmse']);r.to_csv(p/'folds.csv',index=False); s=r.groupby(['subset','model'])[['n','r2','rmse']].mean();s.to_csv(p/'summary.csv');print(s);print(r[r.subset=='all'][['fold','model','alpha']].to_string(index=False))
