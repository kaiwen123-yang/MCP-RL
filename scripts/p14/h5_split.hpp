// Optional separation of the inertia used to reconstruct contact forces and
// the acceleration integrated into base velocity. Never supplied with truth.
#pragma once
namespace h5 {
static thread_local int mode=0;
extern "C" void h5_set(int branch){mode=branch;}

struct Split {
    double low[3]{};
    bool update(int t,const mjModel*m,mjData*d,double*da,double*inv,double*v,double&height){
        if(mode==0||!t)return true;
        if(h4::mode!=2||mode<1||mode>3||!h4::trace)return false;
        auto z=h4::trace+32*t;
        const double dt=.002,rho=exp(-dt/.020);
        double delta[3]{};
        for(int j=0;j<3;j++)delta[j]=z[6+j]-z[3+j];
        const double clip_scale=min(1.,2.50/max(mju_norm3(delta),1.e-15));
        for(int j=0;j<3;j++){
            const double a=clip_scale*delta[j];
            low[j]=rho*low[j]+(1.-rho)*a;
            // 1: use balance for force only. 2: velocity only. 3: bounded high-pass for velocity.
            const double desired=(mode==2)?z[6+j]:z[3+j]+(mode==3?a-low[j]:0.);
            const double change=desired-z[9+j];
            v[j]+=dt*change;
            if(j==2)height+=dt*dt*change;
            z[9+j]=desired;
            if(mode==2)da[j]=z[3+j];
        }
        if(mode==2)mj_mulM(m,d,inv,da);
        return true;
    }
};
}
