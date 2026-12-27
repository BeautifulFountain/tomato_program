from rerun import *
import cv2,numpy as np
from ultralytics import YOLO
import ast
from matplotlib import pyplot as plt
from matplotlib import font_manager
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
arch,v=ast.literal_eval((out/'choice.txt').read_text().splitlines()[0])
m=YOLO(out/(arch+'_'+v)/'weights/best.pt')
data=root/'02_datasets'/('study_'+v)
def match(split):
 rec=[];counts=[]
 for r in m.predict(str(data/split/'images'),batch=8,stream=True,imgsz=640,rect=False,device=0,conf=.25,verbose=False):
  name=Path(r.path).stem
  gt=np.loadtxt(data/split/'labels'/(name+'.txt'),ndmin=2)
  boxes=gt[:,1:].copy()
  boxes[:,:2]-=boxes[:,2:]/2;boxes[:,2:]+=boxes[:,:2]
  avail=set(range(len(gt)));tp=[]
  for b,c,score in zip(r.boxes.xyxyn.cpu().numpy(),r.boxes.cls.cpu().numpy(),r.boxes.conf.cpu().numpy()):
   inter=np.maximum(0,np.minimum(boxes[:,2:],b[2:])-np.maximum(boxes[:,:2],b[:2])).prod(1)
   iou=inter/((boxes[:,2:]-boxes[:,:2]).prod(1)+(b[2:]-b[:2]).prod()-inter+1e-8)
   j=max((j for j in avail if gt[j,0]==c),key=lambda j:iou[j],default=None)
   correct=j is not None and iou[j]>=.5
   if correct:avail.remove(j)
   tp.append((float(score),int(correct),int(c)))
  size=np.sqrt(gt[:,3]*gt[:,4])*640
  group=np.digitize(size,[32,96])
  counts.append([[int(sum(group==q)),int(sum((group==q)&~np.isin(np.arange(len(gt)),list(avail))))] for q in range(3)])
  rec.append((name,len(gt),np.array(tp).reshape(-1,3)))
 return (rec,np.array(counts))
def metric(rec,t):
 a=np.concatenate([r[2] for r in rec]);a=a[a[:,0]>=t]
 tp=int(a[:,1].sum());fp=len(a)-tp;fn=sum(r[1] for r in rec)-tp
 return [tp,fp,fn,2*tp/(2*tp+fp+fn)]

a=[]
with open(out/'size.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','small','hit_s','medium','hit_m','large','hit_l','TP','FP','FN','F1'])
 for key in ['yolov8n_raw','yolo11n_raw','yolo11n_gamma','yolo11n_clahe','yolo11n_both']:
  m=YOLO(out/key/'weights/best.pt');data=root/'02_datasets'/('study_'+key.split('_')[1])
  rec,c=match('test');a.append(np.array([metric([r],.25)[:3] for r in rec]))
  assert c.sum(0)[:,1].sum()==metric(rec,.25)[0];w.writerow([key,*c.sum(0).flatten(),*metric(rec,.25)]);f.flush()
rng=np.random.default_rng(42)
idx=rng.integers(0,len(rec),size=(5000,len(rec)))
np.save(out/'matched.npy',np.array(a))
def f1(x):
 t,p,n=x[idx].sum(1).T
 return 200*t/(2*t+p+n)
for x,y in [(1,0),(2,1),(3,1),(4,1)]:print(x,y,np.percentile(f1(a[x])-f1(a[y]),[2.5,50,97.5]))
