from rerun import *
import cv2,numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
ds=root/'02_datasets'
items=[]
for p in (ds/'study_raw/valid/images').glob('*.png'):
 g=np.loadtxt(p.parent.parent/'labels'/(p.stem+'.txt'),ndmin=2)
 if len(np.unique(g[:,0]))==3:items.append((float(g[:,3:].prod(axis=1).mean()),p.name))
name=max(items)[1]
fig,axes=plt.subplots(2,4,figsize=(11,4.5),gridspec_kw={'height_ratios':[2,1]},layout='constrained')
for i,(mode,t) in enumerate(zip(['raw','gamma','clahe','both'],['原图','Gamma','CLAHE','Gamma + CLAHE'])):
 im=cv2.imread(str(ds/('study_'+mode)/'valid/images'/name))
 a,b=axes[:,i];a.imshow(im[:,:,::-1]);a.set_title(t);a.axis('off')
 h=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 b.hist(h.ravel(),bins=32,range=(0,256),weights=np.ones(h.size)*100/h.size,color='#22635b')
 b.set_xticks([0,128,255]);b.set_xlabel('灰度值')
 if not i:b.set_ylabel('占比（%）')
m=max(a.get_ylim()[1] for a in axes[1])
for a in axes[1]:a.set_ylim(0,m)
fig.savefig('pairs.png',dpi=200)
print(name)
