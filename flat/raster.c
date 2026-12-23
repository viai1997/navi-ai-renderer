// textured triangle mesh -> premultiplied BGRA layer, then composited over the canvas
#include <math.h>
#include <string.h>
#include <stdint.h>
void mesh(const uint8_t*tex,int tw,int th,const float*src,const float*dst,const int*tri,int nt,uint8_t*lay,int w,int h){
  for(int k=0;k<nt;k++){ const int*T=tri+3*k; const float*a=dst+2*T[0],*b=dst+2*T[1],*c=dst+2*T[2];
    const float*p=src+2*T[0],*q=src+2*T[1],*r=src+2*T[2];
    float D=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]); if(fabsf(D)<1e-4f)continue;
    int x0=(int)floorf(fminf(a[0],fminf(b[0],c[0]))),x1=(int)ceilf(fmaxf(a[0],fmaxf(b[0],c[0])));
    int y0=(int)floorf(fminf(a[1],fminf(b[1],c[1]))),y1=(int)ceilf(fmaxf(a[1],fmaxf(b[1],c[1])));
    if(x0<0)x0=0; if(y0<0)y0=0; if(x1>=w)x1=w-1; if(y1>=h)y1=h-1;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
      float u=((x-a[0])*(c[1]-a[1])-(c[0]-a[0])*(y-a[1]))/D, v=((b[0]-a[0])*(y-a[1])-(x-a[0])*(b[1]-a[1]))/D;
      if(u<-1e-3f||v<-1e-3f||u+v>1.001f)continue;
      float sx=p[0]+u*(q[0]-p[0])+v*(r[0]-p[0]), sy=p[1]+u*(q[1]-p[1])+v*(r[1]-p[1]);
      if(sx<0||sy<0||sx>=tw-1||sy>=th-1)continue;
      int ix=(int)sx,iy=(int)sy; float fx=sx-ix,fy=sy-iy; const uint8_t*t=tex+4*(iy*tw+ix); uint8_t o[4];
      for(int i=0;i<4;i++)o[i]=(uint8_t)((t[i]*(1-fx)+t[4+i]*fx)*(1-fy)+(t[4*tw+i]*(1-fx)+t[4*tw+4+i]*fx)*fy+.5f);
      uint8_t*d=lay+4*(y*w+x); if(o[3]>=d[3])memcpy(d,o,4);
    }}}
