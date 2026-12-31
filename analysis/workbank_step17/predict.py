from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
p=Path(__file__).resolve().parent
d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); y=d['Automation Desire Rating'].to_numpy(); cols=['worker_code','Task ID']; d[cols]=d[cols].astype(str)
rows=[]
for seed in range(10):
 for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(d)):
  known=np.ones(len(te),dtype=bool)
  for c in cols: known &= d.iloc[te][c].isin(d.iloc[tr][c]).to_numpy()
  for subset,mask in [('all',np.ones(len(te),bool)),('both seen',known)]:
   for name,cs in [('mean',[]),('worker',[cols[0]]),('task',[cols[1]]),('both',cols)]:
    if cs:
     enc=OneHotEncoder(handle_unknown='ignore'); X=enc.fit_transform(d.iloc[tr][cs]); Z=enc.transform(d.iloc[te][cs]); pred=Ridge(alpha=5,solver='lsqr').fit(X,y[tr]).predict(Z)
    else: pred=np.repeat(y[tr].mean(),len(te))
    rows.append([seed,fold,subset,name,mask.sum(),r2_score(y[te][mask],pred[mask]),mean_squared_error(y[te][mask],pred[mask])**.5])
r=pd.DataFrame(rows,columns=['seed','fold','subset','model','n','r2','rmse']);r.to_csv(p/'folds.csv',index=False); s=r.groupby(['subset','model'])[['n','r2','rmse']].mean();s.to_csv(p/'summary.csv');print(s)
