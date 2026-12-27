from pathlib import Path
import numpy as np,csv
root=Path('02_datasets/study_raw/test')
x=np.load('复验640/matched.npy');print(x.shape)
rows=[]
for j,p in enumerate(sorted((root/'images').glob('*.png'))):
 a=np.loadtxt(root/'labels'/(p.stem+'.txt'),ndmin=2)[:,1:]
 l=a[:,:2]-a[:,2:]/2;r=l+a[:,2:]
 m=np.maximum(0,np.minimum(r[:,None],r)-np.maximum(l[:,None],l)).prod(2);np.fill_diagonal(m,0)
 q=(m/a[:,2:].prod(1)[:,None]).max()
 assert np.all(x[:,j,0]+x[:,j,2]==len(a))
 rows.append([p.name,len(a),q,int(sum(np.sqrt(a[:,2:].prod(1))*640<32))])
with open('scene.csv','w',newline='') as f:csv.writer(f).writerows([['file','count','overlap','small']]+rows)
n,q,sm=np.array([a[1:] for a in rows]).T
for k in [(n<10)&(q<.25),(n<10)&(q>=.25),(n>=10)&(q<.25),(n>=10)&(q>=.25),n<10,n>=10]:
 z=x[:,k].sum(1);t,p,f=z.T
 print(k.sum(),n[k].sum(),sm[k].sum(),np.round(200*t/(2*t+p+f),2))
