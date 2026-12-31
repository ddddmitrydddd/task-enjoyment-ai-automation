from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from scipy.sparse import hstack,csr_matrix
p=Path(__file__).resolve().parent
d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); y=d['Automation Desire Rating'].to_numpy(); ids=['worker_code','Task ID']; d[ids]=d[ids].astype(str)
num=['Core Skill Rating','Job Security Rating','Importance','Frequency','Relevance']+[c for c in d if c.startswith(('expert_','onet_'))]; cat=['Enjoyment Rating','Self-reported Expertise','Task Type']; d[cat]=d[cat].astype(str)
rows=[]
for seed in range(3):
 for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(d)):
  a,b=d.iloc[tr],d.iloc[te]; scaler=StandardScaler(); enc=OneHotEncoder(handle_unknown='ignore'); X=hstack([csr_matrix(scaler.fit_transform(a[num])),enc.fit_transform(a[cat])]).tocsr(); Z=hstack([csr_matrix(scaler.transform(b[num])),enc.transform(b[cat])]).tocsr()
  known=np.ones(len(te),bool)
  for c in ids: known &= b[c].isin(a[c]).to_numpy()
  for name,cs in [('features',[]),('features+worker',ids[:1]),('features+task',ids[1:]),('features+both',ids)]:
   if cs:
    e=OneHotEncoder(handle_unknown='ignore'); U=hstack([X,e.fit_transform(a[cs])]).tocsr(); V=hstack([Z,e.transform(b[cs])]).tocsr()
   else: U,V=X,Z
   for alpha in [0.5, 2, 5, 20, 100]:
    pred=Ridge(alpha=alpha,solver='lsqr').fit(U,y[tr]).predict(V)
    for subset,mask in [('all',np.ones(len(te),bool)),('both seen',known)]:
     rows.append([seed,fold,subset,name,alpha,mask.sum(),r2_score(y[te][mask],pred[mask]),mean_squared_error(y[te][mask],pred[mask])**.5])
r=pd.DataFrame(rows,columns=['seed','fold','subset','model','alpha','n','r2','rmse']);r.to_csv(p/'folds.csv',index=False);s=r.groupby(['subset','model','alpha'])[['n','r2','rmse']].mean();s.to_csv(p/'summary.csv');print(s)
