// Diagnostics only. Never read by the controller, permit logic or solver.
#pragma once
#include <array>
namespace d4 {
static thread_local std::array<double,32> logval{};
inline void tag_cell(int i, int j, int n, int m, int f, double t) {
    ++logval[0];
    // Raw i,j are measured relative to the original lower corner.
    if(i<0||i>=64||j<0||j>=20){
        if(!logval[1]){logval[2]=t;logval[3]=f;}
        ++logval[1];
    }
    if(i<0||i>=n||j<-(m-20)/2||j>=20+(m-20)/2)++logval[4];
}
inline void stop(const mjModel*m,const mjData*d,const double*rot,int sub,const int* feet,
                 const int* cells, const double*depth, double lo, double hi) {
    logval[5]=sub; logval[6]=d->qpos[2];
    logval[7]=atan2(rot[7],rot[8]); logval[8]=asin(clamp(-rot[6],-1.,1.));
    logval[9]=(logval[6]<.12 || abs(logval[7])>1.2 || abs(rot[6])>sin(1.2));
    for(int ci=0;ci<d->ncon;ci++){
        auto&c=d->contact[ci];
        if(min(c.geom1,c.geom2)!=0)continue;
        int g=max(c.geom1,c.geom2);
        if(find(feet,feet+4,g)==feet+4) {
            if(!logval[10]) {
                logval[11]=g;logval[12]=m->geom_bodyid[g];logval[13]=c.dist;
                logval[14]=c.pos[0];logval[15]=c.pos[1];logval[16]=(c.pos[0]>=lo&&c.pos[0]<hi);
            }
            ++logval[10];
        }
    }
    for(int j=0;j<4;j++){
        logval[17+j]=d->geom_xpos[3*feet[j]+2]-.022;
        logval[21+j]=cells[j]<0?0.:depth[cells[j]];
    }
}
}
extern "C" void d4_read(double* out) {
    std::copy(d4::logval.begin(),d4::logval.end(),out);
}
