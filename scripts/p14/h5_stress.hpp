// Effort calibration stress is local to the inverse-dynamics observer.
// It never rewrites previous targets, measurements, actuation or contact constraints.
#pragma once
namespace h5 {
static thread_local double scale=1.;
static thread_local double* effort=nullptr;
extern "C" void h5_stress(double value,double*out){scale=value;effort=out;}

static bool perturb(const RobotSensors&sensor,const double*last,const double*q,const double*v,int t,double*u){
    if(!effort || scale<.8 || scale>1.2)return false;
    for(int k=0;k<12;k++){
        double a=.55*sensor.priorJoint[k]+.45*q[k],b=.55*sensor.priorVel[6+k]+.45*v[k];
        double torque=60.*(last[k]-a)-5.*b;
        u[k]=(t && scale!=1.)?last[k]+(scale-1.)*torque/60.:last[k];
        double effective=60.*(u[k]-a)-5.*b;
        if(abs(effective-(t?scale:1.)*torque)>1.e-8)return false;
        effort[24*t+k]=torque;
        effort[24*t+k+12]=effective;
    }
    return true;
}
}
