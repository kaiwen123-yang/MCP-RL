// Offline forward evaluation of the existing sensor map. No mj_step, no robot interface.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <memory>
using namespace std;
static int feet[]={26,39,52,65};
#include "h4_momentum.hpp"
#include "s_observer.hpp"
#ifdef MCP_K8
#include "k8_switch.hpp"
#endif

extern "C" int k5_apply(const mjModel*m,int n,int mode,const double*opt,const double*raw,double*res,double*log){
    if(!m || m->nu!=12||m->nv!=18||m->nq!=19||mode<1||mode>6||opt[7]!=0.||opt[6]!=0.)return 1;
    RobotSensors bridge(m,opt);
    h4::mode=mode<4?mode:2;h4::trace=log;h5::mode=mode>=4?mode-3:0;
#ifdef MCP_K8
    k8::FirstPassage trigger;
#endif
    for(int t=0;t<n;t++){
#ifdef MCP_K8
        if(mode!=4||!trigger.before(t,bridge,raw,res))return 8;
#endif
        // Simultaneously available joint angle, velocity and estimated effort; measured orientation, gyro, accelerometer.
        // The caller passes no Vicon, contact labels, pressure packets or gait plan.
        const double*x=raw+t*46,*q=x,*v=x+12,*tau=x+24,*quat=x+36,*gyro=x+40,*acc=x+43;
        double*y=res+t*48,e[256]{},previous[12];
        for(int j=0;j<12;j++){
            double theta=t?.55*bridge.priorJoint[j]+.45*q[j]:q[j];
            double speed=t?.55*bridge.priorVel[6+j]+.45*v[j]:v[j];
            // Invert only the affine input representation. This is not an issued or a recovered command.
            previous[j]=theta+(tau[j]+5.*speed)/60.;
            double decoded=60.*(previous[j]-theta)-5.*speed;
            if(abs(decoded-tau[j])>1.e-9)return 2;
            if(tau[j]<m->actuator_forcerange[2*j]||tau[j]>m->actuator_forcerange[2*j+1])y[47]+=1;
        }
        if(!h4::feed(t,bridge.model.get(),opt,acc,quat,bridge.dv,bridge.samples))return 3;
        if(!bridge.measure(t,q,v,quat,gyro,previous,0,e))return 4;
        auto pm=bridge.model.get();auto d=bridge.data.get();
        copy_n(e,3,y);
        copy_n(e+4,4,y+3);y[7]=e[11];
        copy_n(log+32*t+9,3,y+8);
        copy_n(e+168,12,y+35);
        for(int f=0;f<4;f++){
            for(int kind=0;kind<2;kind++){
                int g=feet[f];double J[54],pt[3];
                copy_n(d->geom_xpos+3*g,3,pt);if(kind==0)pt[2]-=.022;
                mj_jac(pm,d,J,nullptr,pt,pm->geom_bodyid[g]);
                for(int j=0;j<3;j++)y[11+kind*12+3*f+j]=-mju_dot(J+18*j,d->qvel,18);
            }
        }
    }
    h4::trace=nullptr;h4::mode=0;h5::mode=0;
    return 0;
}
