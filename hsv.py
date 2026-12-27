from pathlib import Path
import cv2,numpy as np,csv
root=Path('02_datasets/study_raw')
def features(split):
 X=[];Y=[]
 for p in sorted((root/split/'images').glob('*.png')):
  im=cv2.imread(str(p));h,w=im.shape[:2];hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
  for c,x,y,a,b in np.loadtxt(root/split/'labels'/(p.stem+'.txt'),ndmin=2):
   crop=hsv[max(0,int((y-.32*b)*h)):int((y+.32*b)*h)+1,max(0,int((x-.32*a)*w)):int((x+.32*a)*w)+1]
   hist=cv2.calcHist([crop],[0,1],None,[18,4],[0,180,0,256])
   X.append(np.sqrt(hist.ravel()/hist.sum()));Y.append(int(c))
 return np.float32(X),np.int32(Y)
X,y=features('train')
np.savez("hsv_knn.npz",X=X,y=y)
def score(A,b,k):
 idx=np.argsort(-(A@X.T),axis=1)[:,:k];pred=np.eye(3)[y[idx]].sum(axis=1).argmax(axis=1)
 mat=np.bincount(3*b+pred,minlength=9).reshape(3,3)
 return np.mean(2*mat.diagonal()/(mat.sum(0)+mat.sum(1))),mat
A,b=features('valid')
k=max([1,3,5,9,15],key=lambda k:score(A,b,k)[0])
print('validation k',k,score(A,b,k))
f,mat=score(*features('test'),k)
print('test macro F1',f,'accuracy',mat.trace()/mat.sum(),mat)
np.savetxt('hsv_confusion.csv',mat,fmt='%d',delimiter=',')

