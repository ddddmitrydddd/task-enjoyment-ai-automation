from pathlib import Path
import pandas as pd,numpy as np,statsmodels.api as sm
p=Path(__file__).resolve().parent
s=(p.parent/'workbank_step8/nonlinear.py').read_text().split('; m=sm.OLS')[0]
# reconstruct raw design before demeaning
exec(s.split('; X=X-X.groupby')[0])
d['task']=d[o].astype(str)+':'+d['Task ID'].astype(str)
# iteratively remove singleton workers/tasks for comparable sample
while True:
 a=d[(d.groupby(w)[w].transform('size')>1)&(d.groupby('task')['task'].transform('size')>1)]
 if len(a)==len(d):break
 d=a.copy()
Z=pd.concat([d[y].rename('outcome'),X.loc[d.index]],axis=1).astype(float)
rows=[]
for label,groups in [('worker FE',[w]),('task FE',['task']),('worker and task FE',[w,'task'])]:
 A=Z.copy()
 for i in range(2000):
  old=A.to_numpy().copy()
  for g in groups:A-=A.groupby(d[g]).transform('mean')
  if np.max(np.abs(A.to_numpy()-old))<1e-9:break
 else:raise RuntimeError('no convergence')
 Y=A.pop('outcome'); A=A.loc[:,A.std()>1e-8]; m=sm.OLS(Y,A).fit(cov_type='cluster',cov_kwds={'groups':d[o]},use_t=True)
 for name,weights in [('1 to 2',{'enjoy_2':1}),('1 to 5',{'enjoy_5':1}),('first minus later',{'enjoy_2':4/3,'enjoy_5':-1/3})]:
  c=np.array([weights.get(k,0) for k in A]);r=m.t_test(c);rows.append([label,name,len(d),d[w].nunique(),d.task.nunique(),d[o].nunique(),float(r.effect.item()),*r.conf_int()[0],float(r.pvalue),i+1])
out=pd.DataFrame(rows,columns=['model','contrast','n','workers','tasks','occupations','estimate','lo','hi','p','iterations']);out.to_csv(p/'results.csv',index=False);print(out.to_string(index=False))
