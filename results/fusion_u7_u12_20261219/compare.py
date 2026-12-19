import csv
from pathlib import Path
def read(path,keys):
 with open(path) as f:
  return {tuple(r[a] for a in keys):r for r in csv.DictReader(f)}
with open('comparison.csv','w') as out:
 w=csv.writer(out)
 w.writerow(['experiment','model','ms','condition','metric','original','adaptive','delta'])
 for file,keys,metrics in [
 ('U7_summary','model ms subset','slope_deg strict_up_pct hit_pct target_deg other_abs_deg'),
 ('U12','model ms source method finger','target_deg hit_pct dominant_pct other_finger_joint_deg finger_energy_pct')]:
  path=file+'.csv'
  a=read(Path('../drive_ablation' if file.startswith('U7') else '../control2')/path,keys.split())
  b=read(path,keys.split())
  assert a.keys()==b.keys()
  for key in b:
   for m in metrics.split():
    x,y=float(a[key][m]),float(b[key][m])
    w.writerow([file[:3].rstrip('_'),*key[:2],'/'.join(key[2:]),m,x,y,y-x])
    if key[1]=='100' and key[2:] in [('all',),('transfer','ridge','all')]:
     print(*key,m,round(x,4),round(y,4))
