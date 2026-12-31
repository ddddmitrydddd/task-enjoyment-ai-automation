"""Run archived analyses plus final QC, compare published aggregate results, regenerate plots."""
from pathlib import Path
import subprocess,sys,os,hashlib,re
import pandas as pd
p=Path(__file__).resolve().parent; a=p/'analysis'
for line in (p/'data/5-input-sha256.txt').read_text().splitlines():
 sha,name=line.split('  ',1);path=a/name
 if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:sys.exit(f'Missing or mismatched source file: {name}. See data/README.md.')
env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
for folder in sorted(a.glob('workbank_step*'),key=lambda f:int(f.name.split('step')[-1])):
 for script in sorted(folder.glob('*.py')):
  print(f'Running {folder.name}/{script.name}',flush=True)
  subprocess.run([sys.executable,str(script)],check=True,env=env)
for file in sorted((p/'results').glob('5-step*-*.csv')):
 m=re.match(r'5-step(\d+)-(.*)',file.name); n,name=m.groups()
 generated=a/('workbank_step'+n)/name
 assert generated.exists(),generated
 pd.testing.assert_frame_equal(pd.read_csv(file),pd.read_csv(generated),check_dtype=False,rtol=1e-5,atol=1e-7)
 print('MATCH',file.name)
subprocess.run([sys.executable,str(a/'plot_results.py')],check=True,env=env)
