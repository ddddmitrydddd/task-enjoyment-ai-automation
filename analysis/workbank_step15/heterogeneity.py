from pathlib import Path
import pandas as pd,numpy as np,statsmodels.api as sm
p=Path(__file__).resolve().parent
# Reuse exact design construction from step 8, before model fitting.
s=(p.parent/'workbank_step8/nonlinear.py').read_text().split('; m=sm.OLS')[0]; exec(s.replace('p=Path(__file__).resolve().parent','p=Path(__file__).resolve().parent'))
d['major']=d[o].str[:2]; counts=d.groupby('major')[o].nunique(); d['group']=d.major.where(d.major.isin(counts[counts>=5].index),'other')
rows=[]
for g in ['all']+sorted(d.group.unique()):
 ix=d.group!=g if g!='all' else pd.Series(True,index=d.index)
 a=X.loc[ix]; a=a.loc[:,a.std()>1e-10]; m=sm.OLS(Y[ix],a).fit(cov_type='cluster',cov_kwds={'groups':d.loc[ix,o]},use_t=True)
 c=np.zeros(len(a.columns)); c[a.columns.get_loc('enjoy_2')]=4/3;c[a.columns.get_loc('enjoy_5')]=-1/3
 r=m.t_test(c); rows.append([g,ix.sum(),float(r.effect.item()),*r.conf_int()[0],float(r.pvalue)])
out=pd.DataFrame(rows,columns=['excluded_group','n','first_minus_later','lo','hi','p']);out.to_csv(p/'sensitivity.csv',index=False);print(out.to_string(index=False))
