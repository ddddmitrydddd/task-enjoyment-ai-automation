from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent.parent
x=pd.read_csv(root/'domain_worker_desires (1).csv')
y='Automation Desire Rating'; e='Enjoyment Rating'
c=[i for i in x if i.startswith('Reasons for Automation Desire - ')]
assert all(x[i].dtype==bool for i in c)
a=x.groupby(y)[c].agg(['size','sum','mean']); a.to_csv(root/'workbank_step24/reason_by_desire.csv')
b=x[x[y]>=3].groupby([y,e])[c].agg(['size','sum','mean']);b.to_csv(root/'workbank_step24/reason_by_desire_enjoyment.csv')
print(b.to_string())
