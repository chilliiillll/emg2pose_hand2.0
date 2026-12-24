from pathlib import Path
import xlsxwriter as x,openpyxl as ox,zipfile,csv,numpy as np
out=Path('/mnt/data')
w=x.Workbook(out/'U8-U13-P2.xlsx')
head=w.add_format({'bold':True,'bg_color':'#143958','font_color':'white','valign':'vcenter'})
num=w.add_format({'num_format':'0.0000'})
wrap=w.add_format({'text_wrap':True,'valign':'vcenter'})
def table(name,rows):
 s=w.add_worksheet(name);s.hide_gridlines(2);s.freeze_panes(1,2)
 s.write_row(0,0,rows[0],head);s.set_row(0,26)
 for i,col in enumerate(rows[0]):s.set_column(i,i,max(12,len(col)+5,max(len(str(r[i])) for r in rows[1:] if r[i] is not None)))
 for a,row in enumerate(rows[1:],1):
  for b,value in enumerate(row):
   try:s.write_number(a,b,float(value),num if '.' in str(value) else None)
   except ValueError:s.write(a,b,value)
 s.autofilter(0,0,len(rows)-1,len(rows[0])-1)
 return s
overview=[['实验','观测量','GRU-5s','GPM-5s','口径'],['U9','有效秩',7.639,4.309,'100 ms 单帧脉冲，48 条录制'],['U10','双向命中率 %',76.67,54.926,'100 ms 镜像编辑，883 对'],['U11','增益 2 的额外伸展 °',5.036,3.742,'100 ms，883 对'],['U12','目标占优率 %',96.042,54.583,'留一录制，正则逆，100 ms'],['U13','释放后残留 %',61.588,70.453,'释放后 500 ms，831 对'],['P2','严格单调率改善（百分点）',1.623,10.532,'相对普通微调，100 ms，三种子平均']]
s=table('总览',overview);s.set_column(0,4,25);s.set_column(4,4,43)
for f in ['U8','U9','U9_RMS','U10','U11','U12','U13','P2','P2_seeds','P2_gain']:
 rows=list(csv.reader(open(f+'.csv')))
 sh=table(f,rows)
 if f=='U9_RMS':
  sh.freeze_panes(1,3);sh.set_column(3,42,10)
  sh.conditional_format(1,3,len(rows)-1,42,{'type':'2_color_scale','min_color':'#F2F9F9','max_color':'#0E937D'})
 if f in ['U11','U13']:
  chart=w.add_chart({'type':'scatter','subtype':'straight_with_markers'})
  for m,color in [('gru','#07877B'),('gpm','#CE6129')]:
   ids=[i for i,r in enumerate(rows) if r[0]==m and (f=='U13' or r[1]=='100')]
   chart.add_series({'name':m.upper(),'categories':[f,ids[0],2 if f=='U11' else 1,ids[-1],2 if f=='U11' else 1],'values':[f,ids[0],3 if f=='U11' else 2,ids[-1],3 if f=='U11' else 2],'line':{'color':color,'width':2.5}})
  chart.set_title({'name':'100 ms 增益响应' if f=='U11' else '500 ms 撤销编辑后的响应'})
  chart.set_x_axis({'name':'增益' if f=='U11' else '时间 (ms)'})
  chart.set_y_axis({'name':'额外伸展 (°)'})
  s.insert_chart('A10' if f=='U11' else 'A27',chart,{'y_scale':.9})
sh=w.add_worksheet('方法及指标');sh.set_column(0,0,116)
for i,line in enumerate(Path('README.md').read_text().splitlines()):
 sh.set_row(i,24+18*(len(line)//48));sh.write(i,0,line,head if line.startswith('#') else wrap)
w.close()
book=ox.load_workbook(out/'U8-U13-P2.xlsx');assert book['U8'].max_row==241 and len(book.worksheets[0]._charts)==2
with zipfile.ZipFile(out/'control_experiments.zip','w',8) as a:
 for path in [*Path('.').glob('*.csv'),Path('README.md'),Path('run.sh'),Path('pack.py'),Path('SHA256SUMS'),*Path('.').glob('*_scan.npz'),*Path('.').glob('*_transfer.npz'),*Path('.').glob('*_gain.npz'),*Path('.').glob('*_release.npz')]:a.write(path)
 for path in Path('../paired-5s-eval/scripts').glob('*.py'):
  if path.stem.startswith(('u_','drive_')):a.write(path,'scripts/'+path.name)
 for seed,folder in [(42,Path('.')),(43,Path('43')),(44,Path('44'))]:
  for pat in ['*.pt','*_train.csv','*_eval.npz']:
   for path in folder.glob(pat):a.write(path,f'weights/{seed}/{path.name}')
with zipfile.ZipFile(out/'control_experiments.zip') as a:
 assert a.testzip()==None and len([f for f in a.namelist() if f.endswith('.pt')])==12
