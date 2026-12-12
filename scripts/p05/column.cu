// Independent serial cap columns in FP64. Time-major layout [tick, column].
// Same constitutive update, work and loss definitions as p03/soil_core.py.
#include <cuda_runtime.h>
#include <math.h>
__device__ inline double energy(double c,double h,double q,double r,double H,double Hv,double J,double L){
  return .5*(H*c*c+Hv*h*h+(J>0?q*q/J:0.)+(L>0?r*r/L:0.));
}
template<bool pressure> __global__ void advance(const double *__restrict__ a, const double *__restrict__ x,
        const double *__restrict__ u, double *__restrict__ z,double *__restrict__ y,double *__restrict__ w,
        int n,int t,double dt){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    a+=i;x+=i;u+=i;z+=i;y+=i;w+=i;
    double K=a[0],Y=a[n],H=a[2*n],J=a[3*n],L=a[4*n],Yv=a[7*n],Hv=a[8*n];
    double A=exp(-dt/a[5*n]),B=exp(-dt/a[6*n]);
    double j=(1.-A)*J,k=(1.-B)*L,C=1./K+j+k;
    double hrate=Hv>0?-expm1(-dt/a[9*n])/Hv:0.;
    double c=x[0],h=x[n],q=x[2*n],r=x[3*n];
    double base=energy(c,h,q,r,H,Hv,J,L),prev=0.,strain=c+h+q+r;
    double peak=strain,low=0.,work=0.,visc=0.,plastic=0.,bias=0.;
    #pragma unroll 1
    for(int l=0;l<t;l++){
        double f=Y+H*c,s=Hv>0?Yv+Hv*h:1.e30,P;
        if(pressure){P=u[l*n]/.001;}
        else{
            double v=u[l*n]/.05-c-h-A*q-B*r,D=C;
            P=fmax(0.,v/D);
            if(f<=s){
                if(P>f){v+=f/H;D+=1./H;P=v/D;}
                if(P>s)P=(v+hrate*s)/(D+hrate);
            }else{
                if(P>s){v+=s*hrate;D+=hrate;P=v/D;}
                if(P>f)P=(v+f/H)/(D+1./H);
            }
        }
        double dc=fmax(0.,(P-f)/H),dh=hrate*fmax(0.,P-s);
        double Q=A*q+j*P,R=B*r+k*P;
        double e=P/K+c+dc+h+dh+Q+R;
        y[l*n]=pressure?e*.05:P*.001;
        peak=fmax(peak,e);work+=P*(e-strain);
        double v1=J>0?(P-.5*(Q+q)/J)*(Q-q):0.;
        double v2=L>0?(P-.5*(R+r)/L)*(R-r):0.;
        double v3=(P-Yv-Hv*(h+.5*dh))*dh;
        visc+=v1+v2+v3;low=fmin(low,fmin(v1,fmin(v2,v3)));
        plastic+=Y*dc+Yv*dh;
        bias+=.5*((P-prev)*(P-prev)/K+H*dc*dc);
        prev=P;strain=e;c+=dc;h+=dh;q=Q;r=R;
    }
    bias+=.5*prev*prev/K;
    double delta=energy(c,h,q,r,H,Hv,J,L)-base;
    z[0]=c;z[n]=h;z[2*n]=q;z[3*n]=r;
    const double m=.001*.05;
    w[0]=peak;w[n]=low;w[2*n]=m*work;w[3*n]=m*delta;w[4*n]=m*visc;
    w[5*n]=m*plastic;w[6*n]=m*bias;w[7*n]=m*(work-delta-visc-plastic-bias);
}
extern "C" int columns(const double *a,const double *x,const double *u,double *z,
                       double *y,double *w,int n,int t,double dt,int prescribed,cudaStream_t stream){
    if(prescribed) advance<true><<<(n+127)/128,128,0,stream>>>(a,x,u,z,y,w,n,t,dt);
    else advance<false><<<(n+127)/128,128,0,stream>>>(a,x,u,z,y,w,n,t,dt);
    return (int)cudaGetLastError();
}
