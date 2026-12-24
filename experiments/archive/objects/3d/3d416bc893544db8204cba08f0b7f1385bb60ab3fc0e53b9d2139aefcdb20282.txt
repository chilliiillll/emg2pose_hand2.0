import numpy as np,csv,json,openpyxl as xl
from pathlib import Path as P
out=P('supp20/evaluation')
data=dict(np.load(out/'records.npz'))
def add(key,x,w=None):
 a=data.setdefault(key,np.zeros((len(x),4,2)))
 a[:,k,0]=x
 a[:,k,1]=1 if w is None else w
for k,m in enumerate('ABCD'):
 d=P('supp20')/m
 z=dict(np.load(d/'drive_ablation/gru_mix.npz'))
 s=dict(np.load(d/'control2/gru_scan.npz'))
 if not k:ref=z;ids=s['ids']
 for j in z:
  if j!='pred':assert np.array_equal(ref[j],z[j])
 assert np.array_equal(ids,s['ids']) and len(ids)==48 and len(z['rec'])==883
 for h,t in enumerate([100,200,500]):
  p=z['pred'][:,:,h+1]
  x=p[np.arange(883),:,z['joint']]
  e=x[:,:1]-x
  other=(abs(p-p[:,:1]).sum(-1)-abs(e))/19
  a=f'u7/{t}/'
  add(a+'strict',np.all(np.diff(e,axis=1)>0,1))
  add(a+'hit',e[:,-1]>0)
  add(a+'slope',e@[-.8,-.4,0,.4,.8])
  for j in range(5):
   add(a+'target'+str(25*j),e[:,j])
   add(a+'other'+str(25*j),other[:,j])
  for src,b in [('local',s),('transfer',np.load(d/'control2/gru_transfer.npz'))]:
   arr=b['steering'][:,1,:,:,h]
   y=np.stack([arr[:,:,f,u] for f,u in enumerate([2,5,9,13,17])],2)*np.array([-1,1])[None,:,None]
   other=np.stack([abs(np.delete(arr[:,:,f],np.s_[4*f:4*f+4],axis=-1)) for f in range(5)],2)
   a=f'u12/{t}/{src}/'
   add(a+'dominance',(y>other.max(-1)).mean((1,2)))
   add(a+'target',y.mean((1,2)))
   add(a+'other',other.mean((1,2,3)))
   total=(arr**2).sum((1,2,3))
   add(a+'energy',total-(other**2).sum((1,2,3)),total)
rng=np.random.default_rng(42)
W=1
for name in ['rec','don']:
 _,codes=np.unique(z[name],return_inverse=True)
 n=max(codes)+1
 W=W*rng.multinomial(n,np.full(n,1/n),2000)[:,codes]
W=W[W.sum(1)>0].astype(float)
rows=[]
head=['metric','GRU','GRU Event','GPM','GPM Event','B-A','low95','high95','D-C','low95_D','high95_D','clusters_or_pairs']
for key,v in data.items():
 n=len(v)
 def ratio(x):return x[...,0]/x[...,1]
 avg=ratio(v.sum(0))
 if key.startswith('u7'):boot=W@v[:,:,0]/W.sum(1,keepdims=True)
 else:
  rng=np.random.default_rng(42)
  boot=np.concatenate([ratio(v[rng.integers(n,size=(50,n))].sum(1)) for _ in range(40)])
 row=[key,*avg]
 for j in [0,2]:row.extend([avg[j+1]-avg[j],*np.nanquantile(boot[:,j+1]-boot[:,j],[.025,.975])])
 rows.append(row+[n])
 if '/100/' in key or key.endswith(('recovery','peak','travel_deg','test/all')):print(key,*np.round(row[1:],5))
book=xl.Workbook()
book.remove(book.active)
with open(out/'comparison.csv','w') as f:csv.writer(f).writerows([head]+rows)
md=['| '+' | '.join(head)+' |','|'+'---|'*len(head)]
for group in ['amplitude','rollout','u7','u12']:
 sheet=book.create_sheet(group)
 sheet.append(head)
 sheet.freeze_panes='B2'
 obj=[]
 for r in rows:
  if r[0].startswith(group+'/'):
   obj.append(dict(zip(head,r)))
   sheet.append(r)
   md.append('| '+' | '.join(f'{x:.5f}' if isinstance(x,float) else str(x) for x in r)+' |')
 for col in sheet.columns:
  sheet.column_dimensions[col[0].column_letter].width=44 if col[0].column==1 else 16
  col[0].font=xl.styles.Font(bold=True,color='FFFFFF')
  col[0].fill=xl.styles.PatternFill('solid',fgColor='176360')
  for c in col[1:]:
   if c.column>1:c.number_format='0.00000'
 sheet.auto_filter.ref=sheet.dimensions
 (out/(group+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False))
book.save(out/'comparison.xlsx')
assert len(xl.load_workbook(out/'comparison.xlsx').sheetnames)==4
(out/'comparison.md').write_text('\n'.join(md)+'\n')
