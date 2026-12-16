#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
// Orthographic view-space triangles with interpolated vertex lighting and a depth buffer.
extern "C" void draw_mesh(int w,int h,uint8_t* rgb,const float* p,const float* shade,
                          const uint16_t* idx,int nf,const float* color) {
    std::vector<float> depth(w*h,-1e30f);
    for (int f=0; f<nf; ++f) {
        int a=idx[3*f], b=idx[3*f+1], c=idx[3*f+2];
        const float *u=p+3*a,*v=p+3*b,*s=p+3*c;
        float denom=(v[1]-s[1])*(u[0]-s[0])+(s[0]-v[0])*(u[1]-s[1]);
        if(std::abs(denom)<0.0001f) continue;
        int xmin=std::max(0,(int)std::floor(std::min({u[0],v[0],s[0]})));
        int xmax=std::min(w-1,(int)std::ceil(std::max({u[0],v[0],s[0]})));
        int ymin=std::max(0,(int)std::floor(std::min({u[1],v[1],s[1]})));
        int ymax=std::min(h-1,(int)std::ceil(std::max({u[1],v[1],s[1]})));
        for(int y=ymin;y<=ymax;++y) for(int x=xmin;x<=xmax;++x){
            float dx=x+.5f-s[0],dy=y+.5f-s[1];
            float i=((v[1]-s[1])*dx+(s[0]-v[0])*dy)/denom;
            float j=((s[1]-u[1])*dx+(u[0]-s[0])*dy)/denom;
            float k=1.f-i-j;
            if(std::min({i,j,k})<0) continue;
            float z=i*u[2]+j*v[2]+k*s[2];
            int pix=y*w+x;
            if(z<depth[pix]) continue;
            depth[pix]=z;
            float light=i*shade[a]+j*shade[b]+k*shade[c];
            for(int m=0;m<3;++m) rgb[3*pix+m]=(uint8_t)std::min(255.f,7+color[m]*light);
        }
    }
}
