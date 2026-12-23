import cv2,glob,os,math,numpy as np
F=[cv2.imread(f,-1) for f in sorted(glob.glob('/home/claude/els/k42/*.png'))]; h,w=F[0].shape[:2]
for f in F:
    r=f[int(h*.80):int(h*.965),int(w*.40):int(w*.56)]; k=r.astype(int); q=((k[...,2]>200)&(k[...,2]-k[...,1]>30)).astype(np.uint8); q=cv2.morphologyEx(q,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); q=cv2.GaussianBlur(cv2.dilate(q,np.ones((7,7),np.uint8))*255,(0,0),1.2)
    r[...,3]=(r[...,3]*(1-q/255.)).astype(np.uint8)
def hinge(f):
    k=f.astype(int); p=((k[...,2]-k[...,1]>24)&(k[...,2]>140)&(f[...,3]>200)).astype(np.uint8); p[int(h*.5):]=0; p=cv2.morphologyEx(p,cv2.MORPH_OPEN,np.ones((7,7),np.uint8)); n,l,s,c=cv2.connectedComponentsWithStats(p); L=R=np.nan; bl=br=0
    for i in range(1,n):
        if s[i,4]<4000 or s[i,3]<h*.18: continue
        if c[i][0]<w*.4 and s[i,4]>bl: L=s[i,0]+s[i,2]; bl=s[i,4]
        if c[i][0]>w*.6 and s[i,4]>br: R=s[i,0]; br=s[i,4]
    return L,R
H=np.array([hinge(f) for f in F],float)
for j in(0,1):
    v=H[:,j]; i=np.arange(len(v)); ok=~np.isnan(v); v=np.interp(i,i[ok],v[ok]); v=np.array([np.median(np.pad(v,3,mode='edge')[q:q+7]) for q in i]); H[:,j]=np.convolve(np.pad(v,4,mode='edge'),np.ones(9)/9,'valid')
print(h,w,H[::12].round())
yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
def flap(f,hl,hr,a):
    lim=np.clip((h*.50+18-yy)/36,0,1); s=1-.42*a*lim; l=xx<hl; r=xx>hr; dl=hl-xx; dr=xx-hr; e=np.where(l,dl,np.where(r,dr,0))
    mx=np.where(l,hl-dl/s,np.where(r,hr+dr/s,xx)).astype(np.float32); my=(yy+e*.10*a*lim).astype(np.float32)
    o=cv2.remap(f,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); d=np.clip(e/60,0,1)*a*lim*.22; o[...,:3]=np.clip(o[...,:3]*(1-d[...,None]),0,255); return o
for d in('ears','walk'):
    os.makedirs(f'/home/claude/els/{d}',exist_ok=True)
    for f in glob.glob(f'/home/claude/els/{d}/*.png'): os.remove(f)
P=[cv2.IMWRITE_PNG_COMPRESSION,1]
seq=list(range(36,97))+list(range(95,35,-1)); S=[]
for i in range(130): cv2.imwrite(f'/home/claude/els/walk/{i:03d}.png',F[min(96,int(i*.76))],P)
for n in range(121):
    i=seq[n]; t=n/24; u=(t-.35)%1.7; a=0
    if t>.35:
        for c0 in(0,.62):
            v=(u-c0)/.56
            if 0<v<1: a=math.sin(math.pi*v)**1.3
    o=flap(F[i],H[i,0],H[i,1],a) if a>0 else F[i]; cv2.imwrite(f'/home/claude/els/ears/{n:03d}.png',o,P)
    if n in(8,12,15,18,56,62,97): b=o[...,3:]/255.; S.append(cv2.resize((o[...,:3]*b+np.array([90,130,90])*(1-b)).astype(np.uint8),None,fx=.36,fy=.36,interpolation=cv2.INTER_AREA))
cv2.imwrite('/home/claude/fl.jpg',np.hstack(S))
