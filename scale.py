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
 for r in m.predict(str(data/split/'images'),batch=4,stream=True,imgsz=side,rect=False,device=0,conf=.25,verbose=False):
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


with open(out/'scale.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['split','size','small','hits','medium','hitm','large','hitl','TP','FP','FN','F1'])
 def measure(split):
  rec,c=match(split);metrics=metric(rec,.25)
  assert c.sum(0)[:,1].sum()==metrics[0]
  w.writerow([split,side,*c.sum(0).flatten(),*metrics]);f.flush()
  return metrics[-1]
 scores={}
 for side in (640,960,1280):scores[side]=measure('valid')
 side=max(scores,key=scores.get)
 measure('test')
 r=m.val(data=str(data/'data.yaml'),split='test',imgsz=side,batch=4,device=0,workers=0,rect=False,project=str(out/'test'),name='scale',plots=True,verbose=False)
 print(side,r.box.mean_results(),r.box.ap50,r.box.r)
