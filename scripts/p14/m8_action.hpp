// Only estimate-side quantities are available here. No contact truth or patch labels.
#pragma once
namespace m8 {
static thread_local int mode=0;
static thread_local double *events=nullptr;
extern "C" void m8_set(int mask,double *buffer){mode=mask;events=buffer;}
static bool informative(const double *x){
    const double vx=x[96]*cos(x[97]),vy=x[96]*sin(x[97]);
    for(int offset:{0,48}){
        const double *u=x+offset;
        if(hypot(u[0]-vx,u[1]-vy)>.075)return true;
        for(int f=0;f<4;f++)if(u[4+f]>15. && u[39+f]>.12)return true;
    }
    return false;
}
// Bounded, directional feedback before lift. A capture-point correction at
// the next commanded swing is separated from the pre-lift wrench correction.
static void compute(const double*trace,const double*v,const double*r,
                    int it,int decision,int used,int transfers,double*rec){
    if(decision<0||used<0||trace[271]||it<decision||transfers>1||
       (transfers==1 && it!=int(trace[264])))return;
    int choice=int(trace[254]);
    const double* z=trace+200+8*choice;
    const double demand=clamp((.18-z[2])/.18,0.,1.);
    const double effort=clamp((z[0]+z[3])/.35,0.,1.);
    const double reach=clamp((.020-z[5])/.030,0.,1.);
    const double risk=max({effort,demand,reach});
    double dx=v[0]-r[0]*cos(r[1]),dy=v[1]-r[0]*sin(r[1]);
    double mag=hypot(dx,dy);
    double capture=sqrt(.295/9.81);
    double scalar=risk*min(capture,.022/max(mag,1.e-12));
    // Shift the desired ground reaction to brake a velocity error, and
    // move the landing point in the direction of the same velocity error.
    double acc=risk*min(4.,.65/max(mag,1.e-12));
    rec[0]=risk;rec[1]=dx;rec[2]=dy;rec[3]=-(mode&2?acc:0.)*dx;
    rec[4]=-(mode&2?acc:0.)*dy;
    if(transfers==1){
        rec[5]=(mode&4?scalar:0.)*dx;rec[6]=(mode&4?scalar:0.)*dy;
    }
}
}
