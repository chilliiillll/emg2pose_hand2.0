"""Plot test tracking errors from the completed user-weighted CSV."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
with (OUT/'horizon.csv').open(encoding='utf-8-sig') as fp:
    rows = list(csv.DictReader(fp))
fig, axes = plt.subplots(1,3,figsize=(10.8,3.8),sharex=True,sharey=True,layout='constrained')
groups = [('user','New user'),('stage','New stage'),('user_stage','New user and stage')]
for ax,(group,title) in zip(axes,groups):
    cur = sorted((r for r in rows if r['group']==group),key=lambda r:float(r['start_s']))
    assert len(cur)==50
    midpoint = [(float(r['start_s'])+float(r['end_s']))/2 for r in cur]
    for name,label,color,style in [('q0','Initial pose','#54616e','--'),('B','B','#185caa','-'),('BC','B+C','#ae492a','-')]:
        ax.plot(midpoint,[float(r[name]) for r in cur],label=label,color=color,ls=style,lw=2)
    ax.set(title=title,xlim=(0,5),xlabel='Time since initialization (s)')
    ax.grid(axis='y',color='0.9')
    ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('User-averaged MAE (degrees)')
axes[-1].legend(frameon=False,loc='lower right')
fig.suptitle('Five-second tracking across 39,806 test windows')
fig.savefig(OUT/'mae_by_horizon.png',dpi=200)
plt.close(fig)
