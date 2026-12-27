// Pre-commit options are programs protected by the same low-level lift guard.
// No force, actuator, bearing, command latency or release threshold is modified.
#pragma once
namespace c6 {
static thread_local int policy=0;
static thread_local double *baseline=nullptr;
extern "C" void c6_set(int mode,double*before){policy=mode;baseline=before;}

static void revise(int version,double*out){
    for(int j=0;j<6;j++){
        double* v=out+8*j;
        bool ready=v[0]<=.22 && v[1]<=.25 && v[2]>=.10;
        bool reserve=v[3]<=.22 && v[4]<=.25;
        if(version>=1 && j==0)v[6]=1.; // same protected action as the existing all-rejected fallback
        if(version==2 && reserve && !ready){
            if(v[5]>=-.005)v[6]=1.;
            if(j<4){
                const double shortfall=clamp((.18-v[2])/.18,0.,1.);
                // While permission is pending, all programs may have to stay on the old support.
                // Give them the same incoming/reserve weights as the delayed option.
                v[7]-=.60*(v[0]-v[3]+.16*shortfall);
            }
        }
    }
}
extern "C" void c6_check(int version,const double*input,double*output){
    copy_n(input,48,output);revise(version,output);
}
static void adjust(double*profile){
    if(baseline)copy_n(profile,48,baseline);
    revise(policy,profile);
}
}
