from pathlib import Path
import zipfile,random,hashlib,cv2,numpy as np,collections,csv
z=zipfile.ZipFile('02_datasets/unified.zip')
root=Path('02_datasets/grade')
root.mkdir(exist_ok=True)
seen=set(); hashes=set(); records=[]; rng=random.Random(42)
for split in ['test','valid','train']:
 items=sorted(x for x in z.namelist() if '/'+split+'/images/pap__' in x and x.endswith('.jpg'))
 rng.shuffle(items); counts=collections.Counter(); preview=[]
 for sub in ['images','labels']:(root/split/sub).mkdir(parents=True,exist_ok=True)
 for x in items:
  key=Path(x).name.split('.rf.')[0]
  if key in seen:continue
  b=z.read(x); h=hashlib.sha256(b).hexdigest()
  if h in hashes:continue
  lab=z.read(x.replace('/images/','/labels/')[:-4]+'.txt')
  a=np.fromstring(lab.decode(),sep=' ').reshape(-1,5)
  if not len(a) or not np.isin(a[:,0],[0,1,2]).all() or not ((a[:,1:]>=0)&(a[:,1:]<=1)).all() or a[:,3:].min()<=0:continue
  im=cv2.imdecode(np.frombuffer(b,np.uint8),1)
  if im is None:continue
  seen.add(key);hashes.add(h);counts.update(a[:,0].astype(int).tolist())
  (root/split/'images'/(h+'.jpg')).write_bytes(b)
  (root/split/'labels'/(h+'.txt')).write_bytes(lab)
  records.append((split,key,h,x))
  if len(preview)<12:
   im=cv2.resize(im,(160,160))
   for c,i,j,w,t in a:cv2.rectangle(im,(int(160*i-80*w),int(160*j-80*t)),(int(160*i+80*w),int(160*j+80*t)),[(255,255,0),(0,255,255),(0,0,255)][int(c)],1)
   preview.append(im)
 print(split,sum(r[0]==split for r in records),counts)
 if len(preview)==12:cv2.imwrite(split+'.jpg',np.vstack([np.hstack(preview[i:i+4]) for i in range(0,12,4)]))
with open(root/'manifest.csv','w',newline='') as f:csv.writer(f).writerows([('split','source','sha256','file')]+records)
(root/'data.yaml').write_text('train: train/images\nval: valid/images\ntest: test/images\nnames: [unripe, half_ripe, ripe]\n')
