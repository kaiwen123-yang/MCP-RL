// FP64 batched world-wise translation of tm02.s1_material.ReferenceColumns.
// Inputs and outputs are independent ragged cell slices. Newton convergence is
// collective within one actual world and boundary type, never across worlds.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

struct Matrix {
    double a,b,c,d;
};
struct Material {
    Matrix ce, co, v, free_map, mixed_map;
    double a,o;
};
struct Row {
    double e0,e1,q0,q1,s0,s1;
};
struct Eval {
    double e0,e1,s0,s1,g,v0,v1,r0,r1;
};

__device__ Eval evaluate(const Material& m, const Matrix& map, double e0, double e1,
                         const Row& old, double x, double y, double dt) {
    Eval r;
    r.e0=e0+map.a*x+map.b*y;
    r.e1=e1+map.c*x+map.d*y;
    r.s0=m.co.a*(r.e0-x)+m.co.b*(r.e1-y);
    r.s1=m.co.c*(r.e0-x)+m.co.d*(r.e1-y);
    r.g=(1.-m.o)*exp(-(r.s0*r.s0+2.*r.s1*r.s1)/(m.a*m.a));
    r.v0=(m.v.a*(x-old.q0)+m.v.b*(y-old.q1))/dt;
    r.v1=(m.v.c*(x-old.q0)+m.v.d*(y-old.q1))/dt;
    r.r0=(r.g+m.o)*r.v0-r.s0;
    r.r1=(r.g+m.o)*r.v1-r.s1;
    return r;
}

__device__ bool integrate(const Material& m, const Row& old, bool fixed, bool use,
                          double normal, double dt, Row& result, double& err) {
    const Matrix map=fixed?m.mixed_map:m.free_map;
    const double e0=(fixed && use)?normal:0.;
    const double e1=-(m.ce.c+m.co.c)/(m.ce.d+m.co.d)*e0;
    const Matrix deriv{m.co.a*(map.a-1.)+m.co.b*map.c,m.co.a*map.b+m.co.b*(map.d-1.),
                       m.co.c*(map.a-1.)+m.co.d*map.c,m.co.c*map.b+m.co.d*(map.d-1.)};
    double x=old.q0,y=old.q1;
    for(int it=0;it<=30;it++) {
        const Eval v=evaluate(m,map,e0,e1,old,x,y,dt);
        err=fmax(fabs(v.r0),fabs(v.r1));
        bool invalid=!isfinite(v.r0)||!isfinite(v.r1);
        if(__syncthreads_or(use && invalid)) return false;
        if(!__syncthreads_or(use && err>1e-8)) {
            result={v.e0,v.e1,x,y,m.ce.a*v.e0+m.ce.b*v.e1+v.s0,m.ce.c*v.e0+m.ce.d*v.e1+v.s1};
            return true;
        }
        if(it==30) return false;
        if(!use) continue;
        const double d0=-2.*v.g*(v.s0*deriv.a+2.*v.s1*deriv.c)/(m.a*m.a);
        const double d1=-2.*v.g*(v.s0*deriv.b+2.*v.s1*deriv.d)/(m.a*m.a);
        const double a=(v.g+m.o)*m.v.a/dt+v.v0*d0-deriv.a;
        const double b=(v.g+m.o)*m.v.b/dt+v.v0*d1-deriv.b;
        const double c=(v.g+m.o)*m.v.c/dt+v.v1*d0-deriv.c;
        const double d=(v.g+m.o)*m.v.d/dt+v.v1*d1-deriv.d;
        const double det=a*d-b*c;
        const double dx=(-d*v.r0+b*v.r1)/det;
        const double dy=(c*v.r0-a*v.r1)/det;
        double alpha=1.;
        const double merit=v.r0*v.r0+v.r1*v.r1;
        for(int bt=0;bt<16;bt++) {
            const Eval trial=evaluate(m,map,e0,e1,old,x+alpha*dx,y+alpha*dy,dt);
            if (bt==15 || err<=1e-8 ||
                trial.r0*trial.r0+trial.r1*trial.r1<=(1.-1e-4*alpha)*merit) break;
            alpha*=.5;
        }
        x+=alpha*dx;y+=alpha*dy;
    }
    return false;
}

__global__ void worlds(const Material* materials, const int* split, const int n,
       const double* norm, const double* area, Row* state, double* metrics, int* first_bad) {
    const int w=blockIdx.x,i=split[w]+threadIdx.x;
    const bool valid=i<split[w+1];
    const Material& m=materials[w];
    Row old=valid?state[i]:Row{};
    for(int k=0;k<10;++k) {
        int j=k*n+i;
        Row free{},fixed{};
        double rf=0.,rc=0.;
        if(!integrate(m,old,false,valid,0.,.0002,free,rf)) {
            if(threadIdx.x==0) first_bad[w]=2*k;
            return;
        }
        bool contact=valid && norm[j]<=free.e0;
        if(!integrate(m,old,true,contact,contact?norm[j]:0.,.0002,fixed,rc)) {
            if(threadIdx.x==0) first_bad[w]=2*k+1;
            return;
        }
        if(valid) {
            bool loaded=contact && fixed.s0<0.;
            old=loaded?fixed:free;
            metrics[3*j]=loaded?-old.s0*1.e6*.025*area[j]:0.;
            metrics[3*j+1]=contact?fmax(rf,rc):rf;
            metrics[3*j+2]=fmax(fabs(old.e0),fabs(old.e1));
        }
    }
    if(valid) state[i]=old;
}

extern "C" int w63_tm02(cudaStream_t stream,int batch,int threads,int n,
        const Material* parameters,const int* offsets,const double* normal,const double* area,
        Row* state,double* metric,int* first_bad) {
    worlds<<<batch,threads,0,stream>>>(parameters,offsets,n,normal,area,state,metric,first_bad);
    return cudaGetLastError();
}
