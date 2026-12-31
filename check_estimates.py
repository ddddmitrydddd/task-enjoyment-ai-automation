"""Project out explicit worker and task indicators using sparse least squares. Use the reported absorbed rank for the crossed CI."""
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from scipy.sparse.linalg import lsmr
from scipy.stats import t
from pathlib import Path
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'analysis/workbank_step3/integrated.csv')
reference=pd.read_csv(root/'results/5-step25-full_df_sensitivity.csv')
assert len(d)==5731
d=d[d.worker_code.duplicated(False)]
def indicators(key,drop=False):return csr_matrix(pd.get_dummies(d[key],drop_first=drop,dtype=float).values)
g=d['O*NET-SOC Code']
y=d['Automation Desire Rating'].values
for crossed in [False,True]:
 Z=indicators('worker_code')
 X=[indicators('Enjoyment Rating',True),indicators('Self-reported Expertise',True),d[['Core Skill Rating','Job Security Rating']].values]
 if crossed:Z=hstack([Z,indicators('Task ID')]).tocsr()
 else:X.extend([d[['Importance','Frequency','Relevance','expert_Automation Capacity Rating',
   'expert_Physical Action Requirement','expert_Involved Uncertainty',
   'expert_Domain Expertise Requirement','expert_Interpersonal Communication Requirement']].values,indicators('Task Type',True)])
 A=hstack(X).toarray()
 def proj(b):return b-Z@lsmr(Z,b,atol=1e-13,btol=1e-13,maxiter=2000)[0]
 B=np.column_stack([proj(b) for b in A.T])
 Y=proj(y);P=np.linalg.pinv(B);beta=P@Y
 U=pd.DataFrame((P*(Y-B@beta)).T).groupby(g.values).sum().values
 n,k=B.shape;df=n-k-(1926 if crossed else 0)
 for c in [[1,0,0,0],[4/3,0,0,-1/3]]:
  a=np.pad(c,(0,k-4));v=a@beta;h=np.linalg.norm(U@a)*np.sqrt(104/103*(n-1)/df)*t.ppf(.975,103)
  label='1 to 2' if c[0]==1 else 'first minus later'
  model='worker + task FE' if crossed else 'worker FE'
  expected=reference[(reference.model==model)&(reference.contrast==label)].iloc[0]
  np.testing.assert_allclose(v,expected.estimate,atol=1e-8)
  if crossed:
   np.testing.assert_allclose([v-h,v+h],[expected.lo,expected.hi],atol=1e-8)
  else:
   tab=pd.read_csv(root/'results/5-step8-contrasts.csv')
   row=tab.iloc[0 if c[0]==1 else -1]
   np.testing.assert_allclose([v-h,v+h],[row.lo,row.hi],atol=1e-8)
  print(model,label,v,v-h,v+h)
