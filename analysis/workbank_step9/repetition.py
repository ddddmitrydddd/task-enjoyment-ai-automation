import pandas as pd,numpy as np,statsmodels.api as sm
from pathlib import Path
from statsmodels.stats.multitest import multipletests
from scipy.stats import t
p=Path(__file__).resolve().parent; d=pd.read_csv(p.parent/'workbank_step3/integrated.csv'); y='Automation Desire Rating'; o='O*NET-SOC Code'; r='onet_Importance of Repeating Same Tasks'; cap='expert_Automation Capacity Rating'
occ=[c for c in d if c.startswith('onet_')]; task=[c for c in d if c.startswith('expert_') and c not in ['expert_n','expert_Human Agency Scale Rating']]+['Importance','Frequency','Relevance']; perceptions=['Enjoyment Rating','Core Skill Rating','Job Security Rating']; z=(d[[y]+task+occ+perceptions]-d[[y]+task+occ+perceptions].mean())/d[[y]+task+occ+perceptions].std(); rows=[]
for name,cols in [('unadjusted',[r]),('capability',[r,cap]),('task adjusted',[r]+task),('all occupations',task+occ),('full',task+occ+perceptions)]:
 X=sm.add_constant(z[cols]); m=sm.OLS(z[y],X).fit(cov_type='cluster',cov_kwds={'groups':d[o]},use_t=True); ci=m.conf_int();
 for c in cols: rows.append(dict(model=name,variable=c,beta=m.params[c],lo=ci.loc[c,0],hi=ci.loc[c,1],p=m.pvalues[c]))
a=pd.DataFrame(rows); ix=(a.model=='full')&a.variable.isin(occ); a.loc[ix,'holm_p']=multipletests(a.loc[ix,'p'],method='holm')[1]; a.to_csv(p/'models.csv',index=False)
# occupation-level equal weighting, leave one occupation out, and collinearity
q=z.assign(occupation=d[o]).groupby('occupation').mean(); cols=task+occ+perceptions; m=sm.OLS(q[y],sm.add_constant(q[cols])).fit(cov_type='HC3',use_t=True); print('equal occupation weight',m.params[r],m.conf_int().loc[r].tolist()); loo=[]
for g in q.index:
 k=d[o]!=g; m=sm.OLS(z.loc[k,y],sm.add_constant(z.loc[k,cols])).fit(); loo.append((g,m.params[r]))
pd.DataFrame(loo,columns=['excluded_occupation','beta']).to_csv(p/'leave_one_out.csv',index=False); print('LOO range',min(x[1] for x in loo),max(x[1] for x in loo)); print('VIF',1/(1-sm.OLS(z[r],sm.add_constant(z[[c for c in cols if c!=r]])).fit().rsquared)); print(a[a.variable==r].to_string(index=False)); print(a.loc[ix].to_string(index=False)); print('occupation correlations',q[occ].corr()[r].sort_values().to_string()); print('frequency correlation',z[r].corr(z['Frequency']))
