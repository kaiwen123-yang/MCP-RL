// Causal readout of frozen E4 residuals. Past data are the raw bridge packets.
#pragma once
namespace e5 {
static thread_local const double* params=nullptr;
static thread_local double* diagnostics=nullptr;
static thread_local int flags=0;
constexpr int lags[7]={0,1,2,5,10,20,40};
constexpr int D=168,H=96,K=14;
struct Correction {
    double position[2]{};
    bool update(const double*base,const double*ref,int tick){
        if(!params||!diagnostics||flags<0||flags>3)return false;
        const double*e=base+256*tick;
        double x[D],a[H],b[H],z[D],prediction[K]{};
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<7;i++){
            auto*p=x+24*i;
            const double*prior=base+256*max(0,tick-lags[i]);
            copy_n(prior,8,p);p[8]=prior[11];
            copy_n(prior+224,14,p+9);p[23]=ref[tick*3];
            for(int k=0;k<24;k++){volatile float q=float(p[k]);p[k]=q;}
        }
        const double*t=params;
        for(int j=0;j<3;j++){
            for(int i=0;i<D;i++)z[i]=clamp((x[i]-t[i])/t[D+i],-6.,6.);
            t+=2*D;
            auto layer=[&](const double*u,int n,double*out){
                for(int k=0;k<H;k++){out[k]=mju_dot(t,u,n);t+=n;}
                for(int k=0;k<H;k++)out[k]=max(0.,out[k]+*t++);
            };
            layer(z,D,a);layer(a,H,b);
            for(int k=0;k<K;k++){prediction[k]+=mju_dot(t,b,H);t+=H;}
            for(int k=0;k<K;k++)prediction[k]+=*t++;
        }
        for(int k=0;k<K;k++)prediction[k]/=3.;
        double*log=diagnostics+24*tick;
        copy_n(prediction,K,log);
        for(int k=0;k<4;k++)
#ifdef MCP_E6
            log[14+k]=max(0.,e[4+k]+20.*prediction[k]);
#else
            log[14+k]=max(0.,e[4+k]+clip(20.*prediction[k],30.));
#endif
        for(int k=0;k<2;k++){
            const double shift=clip(.012*prediction[k+4],.08);
            if(tick>0)position[k]+=.002*shift;
            log[18+k]=e[k]+shift;log[20+k]=position[k];
        }
        log[22]=std::chrono::duration<double,micro>(std::chrono::steady_clock::now()-start).count();
        log[23]=flags;
        return true;
    }
};
}
extern "C" void e5_config(const double*x,int mode,double*log){
    e5::params=x;e5::flags=mode;e5::diagnostics=log;
}
