import sys,cv2,csv,json,numpy as np
sys.path.insert(0,'/root/w')
from lane_detector import *
P='/mnt/user-data/uploads/dev/autonomous-rc-race/output/race_20261224_191443'
r=list(csv.DictReader(open(P+'.csv')));W=np.array([float(x['wheel']) for x in r])
cfg=json.load(open('/root/w/config.json'));d=LaneDetector(cfg)
c=cv2.VideoCapture(P+'_original.avi');c.set(cv2.CAP_PROP_POS_FRAMES,150)
CM=10.5/100;N=10;buf=[];out=[]
for i in range(150,1660):
  ok,im=c.read();f=cv2.resize(im,(848,478),interpolation=3);l=d.detect(f)
  if i<235: continue
  v,vis=d.view.warp(f,l.horizon);g=cv2.cvtColor(v,6);buf.append((g,vis))
  if len(buf)<=N: continue
  g0,m0=buf.pop(0);m=(m0.astype(np.uint8)*255);m[:70]=0
  p=cv2.goodFeaturesToTrack(g0,120,.02,5,mask=m)
  if p is None or len(p)<8: continue
  q,s,_=cv2.calcOpticalFlowPyrLK(g0,g,p,None,winSize=(25,25),maxLevel=3);s=s[:,0]>0
  M,inl=cv2.estimateAffinePartial2D(p[s]-[[CAR_X,CAR_Y]],q[s]-[[CAR_X,CAR_Y]],ransacReprojThreshold=1.5)
  if M is None or inl.sum()<8: continue
  a=np.degrees(np.arctan2(M[1,0],M[0,0]));out.append((i-N//2,M[1,2]*CM/N*25,-a/N*25,M[0,2]*CM/N*25,np.hypot(M[0,0],M[1,0])))
o=np.array(out);np.save('/root/r/spd.npy',o);print('scale',d.view.scale,l.calibrated)
for a in range(240,1660,50):
  s=(o[:,0]>=a)&(o[:,0]<a+50)
  if s.sum()>5: print(a,'n',s.sum(),'wheel',W[a-10:a+40].mean().round(),'fwd cm/s',np.median(o[s,1]).round(1),'yaw',np.median(o[s,2]).round(1),'zoom',np.median(o[s,4]).round(3))
