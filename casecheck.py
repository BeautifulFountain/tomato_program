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
 rec=[]
 for r in m.predict(str(data/split/'images'),batch=8,stream=True,imgsz=640,rect=False,device=0,conf=.05,verbose=False):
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
  rec.append((name,len(gt),np.array(tp).reshape(-1,3)))
 return rec
def metric(rec,t):
 a=np.concatenate([r[2] for r in rec]);a=a[a[:,0]>=t]
 tp=int(a[:,1].sum());fp=len(a)-tp;fn=sum(r[1] for r in rec)-tp
 return [tp,fp,fn,2*tp/(2*tp+fp+fn)]
val=match('valid');ts=np.arange(10,91,5)/100
t=max(ts,key=lambda t:metric(val,t)[-1]);test=match('test')
with open(out/'threshold.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['split','conf','TP','FP','FN','microF1'])
 for x in ts:w.writerow(['val',x,*metric(val,x)])
 w.writerow(['test',t,*metric(test,t)])
print(t,metric(val,t),metric(test,t))
s=sorted(test,key=lambda r:metric([r],t)[-1])
fig,ax=plt.subplots(2,2,figsize=(8.5,7.5),layout='constrained')
for i,(name,n,_) in enumerate([s[100],s[20]]):
 img=cv2.imread(str(data/'test/images'/(name+'.png')))
 gt=np.loadtxt(data/'test/labels'/(name+'.txt'),ndmin=2)
 r=m.predict(img,conf=float(t),imgsz=640,rect=False,device=0,verbose=False)[0]
 for j,A in enumerate([gt,np.column_stack([r.boxes.cls.cpu().numpy(),r.boxes.xywhn.cpu().numpy()])]):
  a=ax[i,j];a.imshow(img[:,:,::-1]);a.axis('off');h,w=img.shape[:2]
  for c,x,y,b,d in A:a.add_patch(plt.Rectangle(((x-b/2)*w,(y-d/2)*h),b*w,d*h,fill=False,color=['#00f7fa','#ffe100','#ff328b'][int(c)],lw=1.5))
  a.set_title(('人工标注' if j==0 else '模型预测')+'　'+str(len(A))+' 个果实')
fig.savefig('cases.png',dpi=215);plt.close()
