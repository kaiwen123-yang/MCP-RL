// L4. A single known 2 ms command queue. No simulated contact or future encoder readings.
// The torque interval below still uses the unmodified physical request constraints.
#pragma once
namespace latency4 {
static thread_local int mode=0;
static thread_local double* audit=nullptr;
extern "C" void l4_set(int id,double*log){mode=id;audit=log;}
struct Compensation {
    double correction[12]{};
    void forecast(int hold,int tick,const mjModel*m,mjData*d,const double *previous,
                  const double *pending,const double *applied,const double *qdd) {
        const double h=.002;
        if(hold!=1||!tick)return;
        double rows[12*18]{},inv[12*18]{};
        for(int i=0;i<12;i++)rows[18*i+6+i]=1.;
        mj_solveM(m,d,inv,rows,12);
        for(int i=0;i<12;i++){
            const double gain=60.,damp=5.;
            const double dq=d->qpos[7+i]-previous[64+i],dv=d->qvel[6+i]-previous[76+i];
            const double r=exp(-damp*h*inv[18*i+6+i]);
            const double slope=gain/damp*(pending[i]-applied[i]-dq);
            const double lag=r*dv+(1.-r)*slope;
            double advance=0.;
            if(mode==2)advance=dv;
            if(mode==3)advance=h*qdd[6+i];
            if(mode==4)advance=lag;
            if(mode==5)advance=.5*(lag+h*qdd[6+i]);
            if(mode==6)advance=.5*lag;
            const double delta=clip(advance,.8);
            const double travel=h*(d->qvel[6+i]+.5*delta);
            correction[i]=mode?clip(gain*travel+damp*delta,4.):0.;
            double*rec=audit+tick*60;
            rec[12+i]=correction[i];rec[24+i]=dv;rec[36+i]=lag;rec[48+i]=h*qdd[6+i];
        }
    }
};
}
