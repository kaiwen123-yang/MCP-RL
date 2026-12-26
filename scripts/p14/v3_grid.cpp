// No control policy. Replay the immutable commands of J2 on three nested physics grids.
// The first changed step starts from the same original integration history.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <limits>
using namespace std;
static int feet[]={26,39,52,65};
#include "o_world.hpp"
struct RestoreStep{
    mjModel*m;double dt;
    ~RestoreStep(){m->opt.timestep=dt;}
};
extern "C" int check_grid(mjModel*m,mjData*d,const double*cfg,const double*cmd,int n,int begin,int split,
                         double*trace,double*micro,double*report){
    std::lock_guard<std::mutex> serial(support_world::run_lock);
    if(mjcb_control||m->opt.integrator!=mjINT_EULER||m->opt.cone!=mjCONE_ELLIPTIC
       ||m->opt.timestep!=.0002||m->nv!=18||m->nq!=19||m->nu!=12||begin<0||n<=begin||split<1||split>4)return -1;
    RestoreStep save{m,m->opt.timestep};
    support_world::Patch patch(m,d,cfg);
    double origin=d->time;
    for(int it=0;it<n;it++){
        if(it==begin)m->opt.timestep=.0002/split;
        int slots=it<begin?10:10*split;
        patch.locate();mj_forward(m,d);
        double e[256]{};double*row=trace+it*48;
        copy_n(d->qpos,19,row);copy_n(d->qvel,18,row+19);
        for(int j=0;j<d->ncon;j++){
            auto&c=d->contact[j];int h=max(c.geom1,c.geom2);
            if(min(c.geom1,c.geom2)!=0)continue;
            for(int f=0;f<4;f++)if(feet[f]==h){
                double v[6];mj_contactForce(m,d,j,v);row[37+f]+=v[0];
            }
        }
        copy_n(cmd+it*12,12,d->ctrl);
        for(int j=0;j<slots;j++){
            patch.locate();mj_step(m,d);patch.observe(e);
            int problem=0;
            for(int q=0;q<d->ncon;q++){
                auto&c=d->contact[q];int h=max(c.geom1,c.geom2);
                if(min(c.geom1,c.geom2)!=0)continue;
                int f=0;while(f<4 && feet[f]!=h)f++;
                if(f==4){problem=1;continue;}
                double v[6];mj_contactForce(m,d,q,v);
                row[41+f]+=v[0]/slots;
                if(it>=begin)micro[((it-begin)*10*split+j)*4+f]+=v[0];
            }
            double R[9];mju_quat2Mat(R,d->qpos+3);
            if(d->qpos[2]<.12 || abs(atan2(R[7],R[8]))>1.2 || abs(R[6])>sin(1.2))problem=1;
            for(int a=0;a<12;a++){
                const double*q=m->jnt_range+2*(a+1);
                if(d->qpos[a+7]<q[0] || d->qpos[a+7]>q[1])problem=2;
            }
            row[45]=e[57];row[46]=e[58];row[47]=j+1;
            report[0]=max(report[0],max(e[184],e[188]));
            report[1]=max(report[1],e[186]);
            report[2]=e[185];report[3]=e[189];
            if(problem){report[4]=problem;return it+1;}
        }
        if(abs(d->time-origin-(it+1)*.002)>1.e-7)return -2;
    }
    return n;
}
