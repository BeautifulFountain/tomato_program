import os,csv,cv2,numpy as np,shutil
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
base=Path('02_datasets/pilot')
def setup():
 rows=list(csv.reader(open('pilot_split.csv')))[1:]
 assert len({r[1] for r in rows})==len({r[2] for r in rows})==723
 lut=np.uint8(np.rint(255*(np.arange(256)/255)**0.8))
 ce=cv2.createCLAHE(2.,(8,8))
 for mode in ['raw','gamma','clahe','both']:
  root=base.parent/('study_'+mode)
  for split,key,h,x in rows:
   for folder in ['images','labels']:(root/split/folder).mkdir(parents=True,exist_ok=True)
   shutil.copyfile(base/split/'labels'/(h+'.txt'),root/split/'labels'/(h+'.txt'))
   im=cv2.imread(str(base/split/'images'/(h+'.jpg')))
   if mode in ['gamma','both']:im=cv2.LUT(im,lut)
   if mode in ['clahe','both']:
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB);lab[:,:,0]=ce.apply(lab[:,:,0]);im=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
   assert cv2.imwrite(str(root/split/'images'/(h+'.png')),im,[cv2.IMWRITE_PNG_COMPRESSION,1])
  (root/'data.yaml').write_text((base/'data.yaml').read_text().replace('/pilot','/study_'+mode))
  print('prepared',mode,flush=True)

if __name__ == '__main__':
 setup()
