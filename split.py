from pathlib import Path
import csv,random,shutil
src=Path('02_datasets/grade');dst=src.with_name('pilot')
rows=list(csv.reader(open(src/'manifest.csv')))[1:]
random.Random(42).shuffle(rows)
n=0
with open('pilot_split.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['split','source','sha256','original'])
 for old,key,h,x in rows:
  split='test' if old=='test' else ('valid' if n<85 else 'train')
  n+=old!='test'
  for sub,ext in [('images','.jpg'),('labels','.txt')]:
   p=dst/split/sub;p.mkdir(exist_ok=True,parents=True)
   shutil.copyfile(src/old/sub/(h+ext),p/(h+ext))
  w.writerow([split,key,h,x])
(dst/'data.yaml').write_text((src/'data.yaml').read_text().replace('/grade','/pilot'))
