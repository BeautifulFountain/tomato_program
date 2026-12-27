from pathlib import Path
import cv2,numpy as np,os,sys
from ultralytics import YOLO
base=Path(__file__).resolve().parent
import ast
if len(sys.argv)<2:
 raise SystemExit('python detect.py image.jpg')
results=base/'复验640'
arch,key=ast.literal_eval((results/'choice.txt').read_text().splitlines()[0])
m=YOLO(results/(arch+'_'+key)/'weights/best.pt')
for p in sys.argv[1:]:
 im=cv2.imdecode(np.fromfile(p,np.uint8),1)
 if im is None:continue
 if key in ['gamma','both']:im=cv2.LUT(im,np.uint8(np.rint(255*(np.arange(256)/255)**.8)))
 if key in ['clahe','both']:
  lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB);lab[:,:,0]=cv2.createCLAHE(2.,(8,8)).apply(lab[:,:,0]);im=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
 r=m.predict(im,imgsz=640,rect=False,conf=.25,verbose=False)[0]
 count=np.bincount(r.boxes.cls.cpu().numpy().astype(int),minlength=3)
 out=base/'demo';out.mkdir(exist_ok=True)
 dest=out/(Path(p).stem+'_detected.jpg')
 cv2.imencode('.jpg',r.plot())[1].tofile(str(dest))
 print('未成熟、转色、成熟',count,'输出',dest)
