from pathlib import Path
import pandas as pd, zipfile, hashlib, json
root=Path(__file__).resolve().parent.parent; out=Path(__file__).parent
files=['domain_worker_desires (1).csv','expert_rated_technological_capability.csv','task_statement_with_metadata.csv','domain_worker_metadata.csv','db_29_2_text.zip','workbank-main.zip']
w,e,t,m=[pd.read_csv(root/f) for f in files[:4]]
z=zipfile.ZipFile(root/files[4]); read=lambda f:pd.read_csv(z.open('db_29_2_text/'+f+'.txt'),sep='\t')
key='Task ID'; soc='O*NET-SOC Code'; title='Occupation (O*NET-SOC Title)'; user='User ID'; y='Automation Desire Rating'
assert not w.duplicated([user,key]).any(); assert t[key].is_unique and m[user].is_unique
exact=e.duplicated().sum(); e=e.drop_duplicates(); assert not e.duplicated([user,key]).any()
cols=['Automation Capacity Rating','Physical Action Requirement','Involved Uncertainty','Domain Expertise Requirement','Interpersonal Communication Requirement','Human Agency Scale Rating']
a=e.groupby(key)[cols].mean().add_prefix('expert_');a['expert_n']=e.groupby(key).size()
d=w.merge(t[[key,soc,title,'Task','Importance','Frequency','Relevance','Task Type']],on=key,validate='many_to_one',suffixes=('','_meta')); assert (d[title]==d[title+'_meta']).all() and (d.Task==d.Task_meta).all();d=d.drop(columns=[title+'_meta','Task_meta']).merge(a,on=key,validate='many_to_one');assert len(d)==len(w)
o=read('Task Statements');j=t.merge(o,on=[key,soc],validate='one_to_one',suffixes=('','_onet'))
report={'raw_rows':dict(zip(files[:4],map(len,[w,pd.read_csv(root/files[1]),t,m]))),'workers':w[user].nunique(),'tasks':w[key].nunique(),'occupations':d[soc].nunique(),'expert_exact_duplicates_removed':int(exact),'expert_ids':e[user].nunique(),'onet_task_matches':len(j),'onet_task_text_exact':int((j.Task==j.Task_onet).sum()),'worker_metadata_matches':int(w[user].isin(m[user]).sum()),'desire_counts':w[y].value_counts().sort_index().to_dict(),'expert_n_per_task':d.drop_duplicates(key).expert_n.value_counts().sort_index().to_dict()}
for file,scale,names in [('Work Context','CX',['Freedom to Make Decisions','Determine Tasks, Priorities and Goals','Contact With Others','Consequence of Error','Importance of Repeating Same Tasks','Impact of Decisions on Co-workers or Company Results']),('Work Activities','IM',['Thinking Creatively','Making Decisions and Solving Problems','Updating and Using Relevant Knowledge','Assisting and Caring for Others'])]:
 q=read(file);q=q[q['Scale ID'].eq(scale)&q['Element Name'].isin(names)].copy();q.loc[q['Recommend Suppress'].eq('Y')|q['Not Relevant'].eq('Y'),'Data Value']=float('nan');p=q.pivot(index=soc,columns='Element Name',values='Data Value').add_prefix('onet_');d=d.merge(p,on=soc,how='left',validate='many_to_one')
report['missing_onet_rows']=d.filter(regex='^onet_').isna().sum().to_dict();report['missing_onet_occupations']=d.drop_duplicates(soc).filter(regex='^onet_').isna().sum().to_dict();report['integrated_rows']=len(d)
# Exclude free text and pseudonymous IDs from shared analytical output; use stable within-file worker codes.
d['worker_code']=pd.factorize(d[user],sort=True)[0]; keep=[key,soc,'worker_code',y,'Enjoyment Rating','Core Skill Rating','Job Security Rating','Self-reported Expertise','Importance','Frequency','Relevance','Task Type']+[c for c in d if c.startswith(('expert_','onet_'))];d[keep].to_csv(out/'integrated.csv',index=False)
report['sha256']={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files};(out/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
