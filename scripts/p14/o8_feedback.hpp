// Inputs available to the controller only. Timers never enter the policy.
#pragma once
namespace o8 {
static thread_local double *logp=nullptr;
static thread_local int policy=0,onset=0;
static thread_local bool opened=false;
static thread_local double down=0.,shear=0.,risk=0.;
extern "C" void o8_set(int code,int tick,double *buffer){
    opened=false;policy=code;onset=tick;logp=buffer;down=shear=risk=0.;
}
static inline void stamp(int tick,int k,double us){
    logp[12*tick+k]=us;
}
// Bits: 1 selective recovery, 2 traction governor, 4 reachable knee,
// 8 preserve existing M8 correction, 16 use only a 120-ms diagnostic window.
static void apply(const mjModel*m,const double*q,const double*v,const double*normal,
                  const double*past,int it,int decision,int used,double*delta){
    double *row=logp+it*12;
    double gap=10.,closest=10.,velocity=0.,sliding=0.;
    int leg=-1,supports=0;
    for(int f=0;f<4;++f){
        const int j=3*f+2;
        const double reach=m->jnt_range[2*(j+1)+1]-q[j+7];
        const double toward=max(0.,v[j+6]);
        const double predict=reach-.060*toward;
        if(predict<gap){gap=predict;leg=f;closest=reach;velocity=toward;}
        if(normal[f]>15.)++supports;
        if(it){
            const double* old=past+(it-1)*256;
            if(old[4+f]>15.)sliding=max(sliding,old[204+f]);
        }
    }
    shear=max(.93*shear,clamp((sliding-.075)/.20,0.,1.));
    const double level=clamp((.085-gap)/.12,0.,1.)*clamp(velocity/1.25,0.,1.);
    risk=max(.94*risk,level);
    if(used>=0&&it>=decision)opened=true;
    const bool armed=opened&&it>=onset && (!(policy&16)||it<onset+60);
    const bool legal=decision>=0&&used>=0&&it>=decision&&!joint4::trace[271];
    const bool engaged=armed && legal;
    // If no extra change is justified leave the chosen feasible programme intact.
    double gain=1.;
    if(engaged && (policy&1)){
        double err=hypot(delta[1],delta[2]);
        gain=clamp(max((err-.035)/.070,risk),0.,1.);
        if(supports<2||delta[0]<.08)gain=0.;
    }
    if(engaged && (policy&2)){
        gain*=1.-.90*shear;
    }
    if(engaged && !(policy&8)){
        for(int j=3;j<7;j++)delta[j]*=gain;
    }
    // Independent proprioceptive safety feedback can persist between contact events.
    const double target=(armed&&(policy&4)&&supports>=2)?min(1.25,1.25*risk):0.;
    down+=(target>down?.32:.085)*(target-down);
    if(down<1e-8)down=0.;
    row[4]=gap;row[5]=closest;row[6]=leg;row[7]=shear;row[8]=gain;
    row[9]=down;row[10]=risk;row[11]=supports;
}
static inline void traction(double *acc,int it){
    if(!opened||!(policy&2)||it<onset||((policy&16)&&it>=onset+60))return;
    const double cap=4.96-3.65*shear;
    const double scale=min(1.,cap/max(1e-8,hypot(acc[0],acc[1])));
    acc[0]*=scale;acc[1]*=scale;
}
}
