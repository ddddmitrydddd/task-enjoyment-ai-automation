"""Final audit: aggregate sample reconciliation, conditional threshold logits,
full fixed-effect df sensitivity, and genuinely group-held-out nested prediction."""
from pathlib import Path
import warnings, json
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import t, norm
from scipy.sparse import coo_matrix, hstack, csr_matrix
from scipy.sparse.csgraph import connected_components
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,mean_squared_error
p=Path(__file__).resolve().parent; root=p.parent
d=pd.read_csv(root/'workbank_step3/integrated.csv')
w='worker_code'; o='O*NET-SOC Code'; y='Automation Desire Rating'; e='Enjoyment Rating'
rw=pd.read_csv(root/'domain_worker_desires (1).csv'); re=pd.read_csv(root/'expert_rated_technological_capability.csv'); rm=pd.read_csv(root/'domain_worker_metadata.csv')
k='Task ID'; uid='User ID'; de=re.drop_duplicates(); linked=de[de[k].isin(rw[k])]
stats={'worker_rows':len(rw),'worker_ids':rw[uid].nunique(),'metadata_workers':rm[uid].nunique(),'metadata_only':int((~rm[uid].isin(rw[uid])).sum()),'expert_rows_raw':len(re),'expert_rows_dedup':len(de),'expert_ids_raw':re[uid].nunique(),'expert_ids_dedup':de[uid].nunique(),'expert_ids_linked':linked[uid].nunique(),'expert_tasks_all':de[k].nunique(),'expert_tasks_linked':linked[k].nunique(),'expert_rows_linked':len(linked),'expert_tasks_one_rating':int((linked.groupby(k).size()==1).sum()),'workers_single_rating':int((d.groupby(w).size()==1).sum())}
(p/'sample_audit.json').write_text(json.dumps(stats,indent=2))
pd.crosstab(d[e],d[y]).to_csv(p/'enjoyment_desire_counts.csv')
pd.crosstab(rm['Recruitment Source'],rm[uid].isin(rw[uid])).rename(columns={False:'metadata_only',True:'rated'}).to_csv(p/'metadata_coverage.csv')
assert d.groupby(w)[o].nunique().max()==1
# same controls as step8/11; no actual outcome involved in design
a=d[d.groupby(w)[w].transform('size')>1].sort_values(w).copy()
ctrl=[c for c in a if c.startswith('expert_') and c not in ['expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance','Core Skill Rating','Job Security Rating']
X=pd.concat([pd.get_dummies(a[e],prefix='enjoy',dtype=float).drop(columns='enjoy_1'),a[ctrl],pd.get_dummies(a['Self-reported Expertise'],prefix='expertise',drop_first=True,dtype=float),pd.get_dummies(a['Task Type'],prefix='type',drop_first=True,dtype=float)],axis=1)
X=X.loc[:,X.nunique()>1].astype(float)
# Sensitivity: count all absorbed worker/task df, even though nested in clusters, conservative.
a['task']=a[o].astype(str)+':'+a[k].astype(str)
while True:
 b=a[(a.groupby(w)[w].transform('size')>1)&(a.groupby('task')['task'].transform('size')>1)]
 if len(b)==len(a):break
 a=b.copy()
out=[]
for label,groups in [('worker FE',[w]),('worker + task FE',[w,'task'])]:
 A=pd.concat([a[y],X.loc[a.index]],axis=1)
 for i in range(2000):
  old=A.to_numpy().copy()
  for g in groups:A-=A.groupby(a[g]).transform('mean')
  if np.max(np.abs(A.to_numpy()-old))<1e-9:break
 else:raise RuntimeError('demeaning failed')
 Y=A.pop(y); A=A.loc[:,A.std()>1e-8]
 m=sm.OLS(Y,A).fit(cov_type='cluster',cov_kwds={'groups':a[o]},use_t=True)
 n=len(A); rank=int(np.linalg.matrix_rank(A)); nf=a[w].nunique()
 if len(groups)==2:
  ww=pd.factorize(a[w])[0]; tt=pd.factorize(a.task)[0]+nf
  graph=coo_matrix((np.ones(n),(ww,tt)),shape=(nf+a.task.nunique(),)*2)
  nf=nf+a.task.nunique()-connected_components(graph,directed=False,return_labels=False)
 # original cluster correction used n - number of columns, not rank; replace.
 ratio=(n-A.shape[1])/(n-rank-nf)
 for name,weights in [('1 to 2',{'enjoy_2':1}),('first minus later',{'enjoy_2':4/3,'enjoy_5':-1/3})]:
  c=np.array([weights.get(k,0) for k in A]); est=float(c@m.params); se=float(np.sqrt(c@m.cov_params()@c*ratio)); crit=t.ppf(.975,a[o].nunique()-1)
  out.append([label,name,n,rank,nf,est,se,est-crit*se,est+crit*se,2*t.sf(abs(est/se),a[o].nunique()-1)])
pd.DataFrame(out,columns=['model','contrast','n','rank','absorbed_rank','estimate','se','lo','hi','p']).to_csv(p/'full_df_sensitivity.csv',index=False)
# Conditional logits use only within-worker variable binary outcomes. Separate thresholds
# allow non-proportional odds; link avoids treating outcome categories as equidistant.
# Stable intercepts conditioned out; cluster sandwich from summed per-worker score.
rows=[]
for k0 in range(1,5):
 z=(a[y]>k0).astype(int); varying=z.groupby(a[w]).transform('nunique')>1
 b=a[varying].copy(); z=z.loc[b.index]; U=X.loc[b.index].copy()
 U=U.loc[:,(U-U.groupby(b[w]).transform('mean')).std()>1e-8]
 # scale continuous covariates only; do not center enjoyment indicators
 for c in U.columns[4:]: U[c]=(U[c]-U[c].mean())/U[c].std()
 model=ConditionalLogit(z.to_numpy(),U.to_numpy(),groups=b[w].to_numpy())
 fit=model.fit(method='bfgs',maxiter=200,disp=False)
 assert fit.mle_retvals['converged'] if hasattr(fit,'mle_retvals') else np.linalg.norm(model.score(fit.params))<0.1
 groups=b[[w,o]].drop_duplicates().sort_values(w); assert len(groups)==model._n_groups
 scores=pd.DataFrame([model.score_grp(j,fit.params) for j in range(model._n_groups)])
 cl=scores.groupby(groups[o].to_numpy()).sum().to_numpy(); H=-model.hessian(fit.params); inv=np.linalg.pinv(H); cov=inv@cl.T@cl@inv*(len(cl)/(len(cl)-1))
 for name,weights in [('1 to 2',{'enjoy_2':1}),('2 to 3',{'enjoy_3':1,'enjoy_2':-1}),('3 to 4',{'enjoy_4':1,'enjoy_3':-1}),('4 to 5',{'enjoy_5':1,'enjoy_4':-1}),('first minus later',{'enjoy_2':4/3,'enjoy_5':-1/3})]:
  c=np.array([weights.get(k,0) for k in U]); est=float(c@fit.params); se=float(np.sqrt(c@cov@c)); crit=t.ppf(.975,len(cl)-1)
  rows.append([k0,name,len(b),len(groups),len(cl),est,est-crit*se,est+crit*se,2*t.sf(abs(est/se),len(cl)-1),float(np.linalg.norm(model.score(fit.params)))])
r=pd.DataFrame(rows,columns=['threshold','contrast','n','workers','occupations','log_odds','lo','hi','p','score_norm']); r['holm_p_four_nonlinearity_tests']=np.nan; mask=r.contrast=='first minus later';r.loc[mask,'holm_p_four_nonlinearity_tests']=multipletests(r.loc[mask,'p'],method='holm')[1]; r.to_csv(p/'conditional_logit.csv',index=False)
print(r.to_string(index=False),flush=True)
# Nested grouped CV: both outer and inner split are on the same group level.
num=['Core Skill Rating','Job Security Rating','Importance','Frequency','Relevance']+[c for c in d if c.startswith(('expert_','onet_'))]; cat=[e,'Self-reported Expertise','Task Type']; target=d[y].to_numpy(); d[cat]=d[cat].astype(str)
def design(tr,te,cols):
 aa,bb=d.iloc[tr],d.iloc[te]; s=StandardScaler(); enc=OneHotEncoder(handle_unknown='ignore')
 return (hstack([csr_matrix(s.fit_transform(aa[cols])),enc.fit_transform(aa[cat])]).tocsr(),hstack([csr_matrix(s.transform(bb[cols])),enc.transform(bb[cat])]).tocsr())
rows=[]
for g in [w,o]:
 group=d[g].to_numpy()
 for f,(tr,te) in enumerate(GroupKFold(5).split(d,groups=group)):
  assert not set(group[tr])&set(group[te])
  assert not set(d.iloc[tr][w])&set(d.iloc[te][w])
  for name,cols in [('features',num),('capability only',['expert_Automation Capacity Rating'])]:
   alphas=[.1,.5,2,5,20,100]; losses=np.zeros(len(alphas))
   for i,j in GroupKFold(4).split(tr,groups=group[tr]):
    u,v=tr[i],tr[j]
    if name=='features': A,B=design(u,v,cols)
    else:
     s=StandardScaler(); A=s.fit_transform(d.iloc[u][cols]);B=s.transform(d.iloc[v][cols])
    for ix,alpha in enumerate(alphas):losses[ix]+=mean_squared_error(target[v],Ridge(alpha=alpha,solver='lsqr').fit(A,target[u]).predict(B))
   alpha=alphas[np.argmin(losses)]
   if name=='features':A,B=design(tr,te,cols)
   else:
    s=StandardScaler();A=s.fit_transform(d.iloc[tr][cols]);B=s.transform(d.iloc[te][cols])
   pred=Ridge(alpha=alpha,solver='lsqr').fit(A,target[tr]).predict(B)
   rows.append([g,f,name,len(te),alpha,r2_score(target[te],pred),mean_squared_error(target[te],pred)**.5])
r=pd.DataFrame(rows,columns=['held_out_group','fold','model','n','alpha','r2','rmse']);r.to_csv(p/'group_cv_folds.csv',index=False);r.groupby(['held_out_group','model'])[['r2','rmse']].agg(['mean','min','max']).to_csv(p/'group_cv_summary.csv')
print(r.groupby(['held_out_group','model'])[['r2','rmse']].mean(),flush=True)
