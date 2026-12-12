// Five prescribed deformations per initial state. Compute exact force response
// and reduce metrics on device without allocating per-candidate traces.
// Inputs are dimension-major, states and material coefficients are privileged.
#include <cuda_runtime.h>
#include <math.h>
__global__ void candidates(const double *law,const double *state,const double *wave,
                            const double *depth,double *scores,int n,int ticks){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int l=blockIdx.y;
    if(i>=n)return;
    law+=i;state+=i;
    const double K=law[0],Y=law[n],H=law[2*n],J=law[3*n],L=law[4*n],Yv=law[7*n],Hv=law[8*n];
    const double A=exp(-.0002/law[5*n]),B=exp(-.0002/law[6*n]);
    const double j=(1.-A)*J,k=(1.-B)*L,C=1./K+j+k;
    const double hrate=Hv>0?-expm1(-.0002/law[9*n])/Hv:0.;
    double c=state[0],h=state[n],q=state[2*n],r=state[3*n];
    double peak=0.,ss=0.,imp=0.;
    #pragma unroll 1
    for(int t=0;t<ticks;t++){
        double f=Y+H*c,s=Hv>0?Yv+Hv*h:1.e30;
        double w=(depth[l]*wave[t])/.05-c-h-A*q-B*r,D=C;
        double p=fmax(0.,w/D);
        if(f<=s){
            if(p>f){w+=f/H;D+=1./H;p=w/D;}
            if(p>s)p=(w+hrate*s)/(D+hrate);
        }else{
            if(p>s){w+=s*hrate;D+=hrate;p=w/D;}
            if(p>f)p=(w+f/H)/(D+1./H);
        }
        c+=fmax(0.,(p-f)/H);
        h+=hrate*fmax(0.,p-s);
        q=A*q+j*p;r=B*r+k*p;
        double F=p*.001,err=F-60.*wave[t];
        peak=fmax(peak,F);ss+=err*err;imp+=F;
    }
    scores[3*l*n+i]=peak;
    scores[(3*l+1)*n+i]=sqrt(ss/ticks);
    scores[(3*l+2)*n+i]=imp*.0002;
}
__global__ void choose(const double *scores,int *act,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int opt=-1;double cost=1.e100;
    #pragma unroll
    for(int l=0;l<5;l++){
        double peak=scores[3*l*n+i],value=scores[(3*l+1)*n+i];
        if(peak<=110. && value<cost){cost=value;opt=l;}
    }
    act[i]=opt;
}
extern "C" int select_action(const double *law,const double *state,const double *wave,
                             const double *depth,double *scores,int *act,int n,int ticks,cudaStream_t stream){
    candidates<<<dim3((n+127)/128,5),128,0,stream>>>(law,state,wave,depth,scores,n,ticks);
    int status=(int)cudaGetLastError();
    if(status)return status;
    choose<<<(n+127)/128,128,0,stream>>>(scores,act,n);
    return (int)cudaGetLastError();
}
