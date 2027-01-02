// T9. Only closed packets, commanded references and estimated kinematics.
// The world gets its own friction vector. None of the region coordinates are here.
#pragma once
namespace t9 {
enum {MENU=1, PREDICT=2, STEP=4, SHEAR=8, REPEAT=16, SAMPLE=32, SPLIT=64, TAIL=128};
struct Config {
    int mode=0;
    double *trace=nullptr, *ctrl=nullptr, *draw=nullptr;
    double trend[3]{},slip[4]{},risk=0.,urgent=0.;
    int steps=0;
};
static thread_local Config c;
extern "C" void t9_set(int mode,double *trace,double *friction,double *draw){
    c=Config{};c.mode=mode;c.trace=trace;c.ctrl=friction;c.draw=draw;
}
static bool flag(int bit){return (c.mode&bit)!=0;}
static double *row(int it){return c.trace+it*64;}
// Controller-side two-sample trend and queued servo residual. The underlying
// observer and hard release predicates are unchanged.
static void forecast(int it,int hold,const mjData*d,const double*past,const double *queued,
                     const double *applied,const double*n){
    double*o=row(it);
    const double* v=d->qvel;
    double uncertainty=0.,maxslip=0.,lag=0.;
    for(int j=0;j<3;j++){
        const double diff=it?v[j]-past[j]:0.;
        c.trend[j]=.76*c.trend[j]+.24*clip(diff,.045);
        uncertainty=max(uncertainty,abs(diff-c.trend[j]));
        o[j]=v[j]+hold*c.trend[j];
    }
    for(int f=0;f<4;f++){
        const double du=it?max(0.,past[204+f]-.045):0.;
        const double z=it && past[4+f]>15.?clamp(du/.23,0.,1.):0.;
        c.slip[f]=max(.955*c.slip[f],z);
        maxslip=max(maxslip,c.slip[f]);
        const double change=it?n[f]-past[4+f]:0.;
        o[4+f]=max(0.,n[f]+hold*.35*clip(change,20.));
        for(int j=3*f;j<3*f+3;j++)
            lag=max(lag,abs(queued[j]-applied[j]));
    }
    c.risk=maxslip;
    o[3]=min(1.,12.*uncertainty+2.*lag);
    o[8]=maxslip;o[9]=lag;
}
static void predict_accel(int it,int hold,double *qdd){
    if(!flag(PREDICT)||!hold)return;
    const double a=(1.-.7*row(it)[3]);
    for(int i=0;i<2;i++)qdd[i]=clip(qdd[i]-clip(14.*a*c.trend[i],.34),3.5);
}
static bool renew(int it,int dec,int transfers,int index){
    if(!flag(REPEAT)||dec<0||transfers<2||index>=13||it-dec<160)return false;
    // Three handovers normally, two when motion or support is under pressure.
    return transfers>=3 || c.risk>.16 || c.urgent>.25;
}
// Six current interventions, not the legacy duration/odd-even programs.
// The common wrench and backup checks are estimates, never lift permission.
// A candidate's speed/clearance/load burden is projected before the request.
static void menu(int it,const mjModel*m,const mjData*d,const double*r,const double*n,
                 int cand,const Leg*l,double t,double omega,int hold,double*options){
    double *o=row(it),*old=r9::row(it);
    const int a=1-cand,b=3-a;
    const double *obs=flag(PREDICT)?o+4:n;
    double arrival[2]{},ext=1.,reach=0.,minN=1.e4;
    for(int k=0;k<2;k++){
        int f=k?b:a,j=3*f+2;
        arrival[k]=r9::arrival(d,l[f],f,obs[f],t);
        ext=min(ext,m->jnt_range[2*(1+j)+1]-d->qpos[7+j]-.026*max(0.,d->qvel[6+j]));
        minN=min(minN,obs[f]);
        const auto*h=d->xanchor+3*(1+3*f);
        const auto*x=d->geom_xpos+3*feet[f];
        reach=max(reach,hypot(h[0]-x[0],h[1]-x[1]));
    }
    const double rem=q8::limit(m,d,cand,omega);
    const double loadTime=max(arrival[0],arrival[1])+.002*(1+hold);
    const double turn=clamp((abs(r[2])+abs(omega))/.9,0.,1.);
    const double due=clamp((.090+loadTime-rem)/.1,0.,1.);
    const double slip=c.risk;
    const double need=clamp((.24-ext)/.21,0.,1.);
    const double demand=clamp((reach-.11)/.12,0.,1.);
    const double support=clamp((28.-minN)/28.,0.,1.);
    // z0...z4 describe incoming and backup residuals prior to modulation.
    // Use the common solve, not the obsolete odd/even internal-force options.
    const double wrench=clamp(max(options[0],options[3])+.06*max(options[1],options[4]),0.,1.);
    const double uncertain=flag(PREDICT)?o[3]:0.;
    const double base=.20*due+.10*demand+.11*support+.11*need+.23*slip+.12*wrench+.06*turn;
    const double benefit[]={0.,.10*due+.07*support,.08*demand+.08*turn,
        .09*need+.065*turn,.08*due+.08*support+.05*demand,.20*slip+.04*turn};
    const double effort[]={0.,.043,.050,.068,.077,.052};
    const double height=d->qpos[2];
    const bool time=rem>.002*(1+hold);
    const bool ok[]={true,time&&ext>.085,time&&ext>.105&&reach<.32,
        height>.246&&need<.99,time&&ext>.13&&height>.241,
        obs[a]+obs[b]+obs[cand]+obs[3-cand]>30.};
    old[16]=arrival[0];old[17]=arrival[1];old[18]=rem;old[19]=rem-loadTime;
    o[10]=ext;o[11]=support;o[12]=wrench;o[13]=demand;
    for(int j=0;j<6;j++){
        auto*z=options+8*j;
        o[14+j]=z[6];o[20+j]=z[7];
        old[20]+=1.;
        z[6]=double(ok[j]);
        z[7]=clamp(base+effort[j]*(1.+.5*uncertain+.4*wrench)-benefit[j],0.,1.);
        old[21]+=z[6];old[22+j]=z[6];o[26+j]=z[7];
    }
}
// Leg-relative approach correction is independent of the event option.
// All eligible variants use the same continuously available low-level path.
static void body(int it,double omega,bool lift,double*qdd){
    double *o=row(it);const auto* p=r9::row(it);
    c.urgent=clamp((.065-p[6])/.11,0.,1.);
    double level=clamp(.55*c.urgent+.4*min(1.,abs(omega)/.6)+.18*o[3],0.,1.);
    if(flag(STEP)){
        o[32]=level;
        qdd[2]=clip(qdd[2]-.95*level,10.);
    }
    if(flag(SHEAR)){
        double shear=c.risk;
        double s=min(1.,(3.5-2.25*shear)/max(1.e-10,hypot(qdd[0],qdd[1])));
        qdd[0]*=s;qdd[1]*=s;qdd[5]=clip(qdd[5],30.-19.*shear);
        o[33]=s;
    }
    if(lift)++c.steps;
}
static void swing(int it,int f,Leg&l,const mjData*d,double omega){
    if(!flag(STEP))return;
    double*o=row(it);
    double severity=o[32],delta=min(.008*severity,max(0.,l.T-.158));
    const auto*hip=d->xanchor+3*(1+3*f);
    const double x=hip[0]-d->qpos[0],y=hip[1]-d->qpos[1];
    double dx=hip[0]+(d->qvel[0]-omega*y)*(l.T+.113)-l.goal[0];
    double dy=hip[1]+(d->qvel[1]+omega*x)*(l.T+.113)-l.goal[1];
    const double k=min(.24,.0075*severity/max(1.e-10,hypot(dx,dy)));
    l.goal[0]+=dx*k;l.goal[1]+=dy*k;
    l.T-=delta;o[34]=max(o[34],delta);o[35]=max(o[35],k*hypot(dx,dy));
}
static void damp(int it,int f,bool stance,const double *vel,double*acc){
    if(!flag(SHEAR)||!stance)return;
    const double gain=clamp(c.slip[f]*.8+.2*c.risk,0.,1.);
    for(int j=0;j<2;j++){
        double dv=gain*clip(36.*vel[j],9.);
        acc[j]-=dv;row(it)[36]=max(row(it)[36],abs(dv));
    }
}
static double cone(int it,int f,double lim){
    if(!flag(SHEAR))return lim;
    double corrected=min(lim,max(.085,lim*(1.-.36*c.slip[f]-.12*c.risk)));
    row(it)[37]=max(row(it)[37],lim-corrected);
    return corrected;
}
// Approximate each new option at mid-stance. Use the two wrench solves
// without the legacy odd/even force branch. Do not modify the MJ world.
template<class Return>
static void project(const Return& base,const mjModel*m,const mjData*d,int it,double*menu){
    double *o=row(it);const double*R=d->xmat+9;
    for(int j=0;j<6;j++){
        Return future=base;
        const double early=j==r9::DESCEND?.014:j==r9::STAGE?.009:0.;
        const double lower=j==r9::BODY?.009:j==r9::STAGE?.004:0.;
        const double dt=.5*(.200+.050-early),mass=base.weight/9.81;
        double vx=flag(PREDICT)?o[0]:d->qvel[0],vy=flag(PREDICT)?o[1]:d->qvel[1];
        const double speed=max(.001,hypot(vx,vy));
        const double step=(j==r9::PLACE||j==r9::STAGE)?min(.012,.035*speed):0.;
        for(int k=0;k<4;k++){
            double delta[3]={dt*vx,dt*vy,-lower};
            if(k==base.landing){
                delta[0]-=step*vx/speed;delta[1]-=step*vy/speed;
                if(j==r9::STAGE && future.trust[k]>0.)
                    future.trust[k]=min(1.1*base.weight,1.16*future.trust[k]);
            }
            if(flag(SHEAR))future.cone[k]=min(future.cone[k],
                max(.085,future.cone[k]*(1.-.36*c.slip[k]-.12*c.risk)));
            for(int axis=0;axis<3;axis++){
                double e[3]={R[axis],R[3+axis],R[6+axis]},shift[3];
                mju_cross(shift,e,delta);
                for(int b=0;b<3;b++)future.A[3+axis][3*k+b]-=shift[b]/.23;
            }
        }
        future.goal[2]-=mass*400.*lower;
        if(j==r9::TRACTION){
            const double scale=min(1.,2.05*mass/max(1.e-8,hypot(future.goal[0],future.goal[1])));
            future.goal[0]*=scale;future.goal[1]*=scale;
            future.goal[5]=clip(future.goal[5],10.*max(.00001,d->qM[m->dof_Madr[5]])/.23);
        }
        double next[4],backup[4];
        future.solve(0,false,next);future.solve(0,true,backup);
        const double risk=.14*min(1.,next[0]+.10*next[1])+.09*min(1.,backup[0]+.10*backup[1])+
            .07*clamp((.10-next[2])/.10,0.,1.);
        double *z=menu+8*j;
        z[7]=clamp(z[7]+risk,0.,1.);o[26+j]=z[7];
        o[40+j]=next[0];o[46+j]=next[1];o[52+j]=backup[0];o[58+j]=next[2];
    }
}
static int explore(int it,int index,const double*menu,int best){
    if(!flag(SAMPLE))return best;
    int n=0,labels[6];
    for(int j=0;j<6;j++)if(menu[8*j+6]>.5)labels[n++]=j;
    int pick=int(c.draw[index]*n);
    row(it)[38]=best;row(it)[39]=1./n;
    return labels[min(n-1,pick)];
}
}
