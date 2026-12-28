#pragma once
// World configuration has no pointer into the actor state.
namespace j8_ground {
static thread_local double left=0.,right=0.,friction=.5;
extern "C" void j8_patch(double l,double r,double mu){left=l;right=r;friction=mu;}
}
namespace j8 {
constexpr int cap=16;
static thread_local double *log=nullptr,*costs=nullptr,*raw=nullptr;
static thread_local int index=0;
static thread_local bool late_packet=false,short_pulse=false,repeat=false,projected=false;
extern "C" void j8_set(int flags,double*records,double*coeff,double*baseline){
    late_packet=flags&1;short_pulse=flags&2;repeat=flags&4;projected=flags&8;
    log=records;costs=coeff;raw=baseline;index=0;
}
}
