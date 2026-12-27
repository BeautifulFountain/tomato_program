import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':13,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(9.125,7.5),dpi=240,gridspec_kw={'width_ratios':[1.55,1]})
fig.subplots_adjust(left=.092,right=.982,top=.833,bottom=.103,wspace=.19,hspace=.18)
for j,(name,label,color,ls,m) in enumerate(zip(['yolov8n_raw','yolo11n_raw','yolo11n_gamma','yolo11n_clahe','yolo11n_both'],['YOLOv8n（原图）','YOLO11n（原图）','YOLO11n + Gamma','YOLO11n + CLAHE','YOLO11n + Gamma + CLAHE'],['#1265bd','#d53a1f','#008562','#8644ac','#ce8400'],['--','-','-','-.',':'],['o','s','^','D','v'])):
 rows=list(csv.DictReader(open('复验640/'+name+'/results.csv')))
 x=[int(r['epoch']) for r in rows];assert x==list(range(1,41))
 for i,k in enumerate(['mAP50','mAP50-95']):
  y=[100*float(r['metrics/'+k+'(B)']) for r in rows]
  for c,a in enumerate(axes[i]):
   t=30*c
   a.plot(x[t:],y[t:],color=color,label=label,ls=ls,lw=1.7,marker=m,ms=5.4,markevery=1 if c else (j,5),mec='white',mew=.48)
   a.set_xticks([31,34,37,40] if c else [1,5,10,15,20,25,30,35,40])
   a.set_xlim((30.7,40.3) if c else (.8,40.35))
   a.set_ylim([[(0,82),(71,78)],[(0,50),(39,48)]][i][c])
   if c:a.set_yticks([[72,74,76,78],[39,42,45,48]][i])
   else:a.set_ylabel(k.replace('-','–')+' (%)')
   a.grid(axis='y',color='#dedede',lw=.6)
   a.tick_params(labelsize=12)
   if not i:a.set_title(['完整训练过程','第31至40轮局部放大'][c],fontsize=14,pad=8)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,.989),frameon=False,ncol=3,columnspacing=1.15,handlelength=2,handletextpad=.4,fontsize=12)
fig.text(.52,.019,'训练轮次（epoch）',ha='center',fontsize=14)
fig.savefig('color4.png',facecolor='white')
