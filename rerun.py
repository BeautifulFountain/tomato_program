from pathlib import Path
import csv,os,gc,json
root=Path(__file__).resolve().parent
out=Path(__file__).resolve().parent/'复验640'
out.mkdir(exist_ok=True)
os.environ['YOLO_CONFIG_DIR']=str(out/'config')
def run():
 from ultralytics import YOLO
 import torch
 assert torch.cuda.is_available()
 print(torch.cuda.get_device_name(),flush=True)
 def dataset(v):return str(root/'02_datasets'/('study_'+v)/'data.yaml')
 def train(arch,v):
  k=arch+'_'+v
  folder=out/k
  if not (folder/'weights/best.pt').exists():
   model=YOLO(root/'04_weights'/(arch+'.pt'))
   model.train(data=dataset(v),epochs=40,imgsz=640,batch=12,device=0,workers=2,amp=False,seed=42,hsv_h=0,hsv_s=0,hsv_v=0,project=str(out),name=k,exist_ok=True,cache='ram',plots=True,verbose=False,close_mosaic=8,optimizer='AdamW',lr0=.001,warmup_epochs=3,patience=40)
   del model
   gc.collect();torch.cuda.empty_cache()
  a=list(csv.DictReader(open(folder/'results.csv')))
  assert len(a)==40
  return max(float(r['metrics/mAP50-95(B)']) for r in a)
 scores={(arch,'raw'):train(arch,'raw') for arch in ['yolov8n','yolo11n']}
 arch=max(scores,key=scores.get)[0]
 for v in ['gamma','clahe','both']:scores[arch,v]=train(arch,v)
 best=max(scores,key=scores.get)
 (out/'choice.txt').write_text(str(best)+'\n'+str(scores))
 with open(out/'test.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['arch','preprocess','val_map','P','R','map50','map','greenAP','turnAP','ripeAP','greenR','turnR','ripeR'])
  for (arch,v),score in scores.items():
   k=arch+'_'+v
   m=YOLO(out/k/'weights/best.pt')
   r=m.val(data=dataset(v),split='test',imgsz=640,batch=12,device=0,workers=0,rect=False,project=str(out/'test'),name=k,plots=True,verbose=False)
   w.writerow([arch,v,score,*r.box.mean_results(),*r.box.ap50,*r.box.r]);f.flush()
if __name__=='__main__':run()
