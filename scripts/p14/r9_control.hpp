// R9: constrained preparations on the nominal gait. The caller provides only
// estimator kinematics, estimated normal forces, the current command and clock.
#pragma once
namespace r9 {
constexpr int stride=30;
enum Option {KEEP=0,DESCEND=1,PLACE=2,BODY=3,STAGE=4,TRACTION=5};
static thread_local double *logbuf=nullptr;
static thread_local int mode=0,late=0,first=-1,target=-1;
static thread_local double gain=0.,height=0.;
extern "C" void r9_set(int code,int delayed,double *history){
    logbuf=history;mode=code;late=delayed;first=target=-1;gain=height=0.;
}
static bool bind(){return mode==1||mode==2;}
static double* row(int it){return logbuf+stride*it;}
// Per-foot arrival is not itself a transfer. A simultaneous dwell and the
// unchanged measured/planned/learned release checks must still hold.
static double arrival(const mjData*d,const Leg&l,int f,double normal,double t){
    double v[6]; // velocity of the estimated toe with respect to the estimated base frame
    const double *q=d->qpos,*dq=d->qvel;
    for(int j=0;j<3;j++){
        v[j]=d->geom_xpos[3*feet[f]+j]-q[j];
        v[3+j]=dq[j];
    }
    const double load=clamp((16.-normal)/16.,0.,1.);
    const double vz=dq[2]+dq[3]*v[1]-dq[4]*v[0];
    const double air=l.air?max(0.,l.t0+l.T-t):0.;
    const double gap=max(0.,d->geom_xpos[3*feet[f]+2]-.022+min(.012,.04*vz));
    return max(air,min(.095,gap/.55))+.006+.018*load;
}
static thread_local const Leg *legs9=nullptr;
static thread_local int cand9=0,hold9=0;
static thread_local double time9=0.,omega9=0.;
static void context(const Leg*l,int c,double t,double w,int h){
    legs9=l;cand9=c;time9=t;omega9=w;hold9=h;
}
static void screen(int it,const mjModel*m,const mjData*d,const double*r,const double*n,
                   const Leg*l,int cand,double t,double omega,int hold,double*menu){
    if(!bind())return;
    double *o=row(it);int a=1-cand,b=3-a;
    const double ta=arrival(d,l[a],a,n[a],t),tb=arrival(d,l[b],b,n[b],t);
    const double old=q8::limit(m,d,cand,omega);
    const double remain=old-max(ta,tb)-.002*(1+hold);
    const double turn=min(1.,abs(r[2])/.55+abs(omega-r[2]));
    double ext=1.;
    for(int f:{a,b}){
        int j=3*f+2;
        ext=min(ext,m->jnt_range[2*(1+j)+1]-d->qpos[7+j]-.025*max(0.,d->qvel[6+j]));
    }
    // Restrict only; never overrule the original C6 gate. The six actions
    // now prepare the nominal gait instead of forcing cadence switches.
    const bool allowed[6]={true,ext>.080,ext>.10 && remain>.004,
        d->qpos[2]>.234,ext>.07 && remain>.012,remain>.006};
    o[16]=ta;o[17]=tb;o[18]=old;o[19]=remain;
    for(int j=0;j<6;j++){
        double* z=menu+8*j;o[20]+=z[6];
        if(mode==2 && j && (!allowed[j] || (turn<.11 && remain>.12 && ext>.30)))z[6]=0.;
        o[21]+=z[6];o[22+j]=z[6];
    }
}
static void tick(int it,const mjModel*m,const mjData*d,const double*r,const double*n,
                 const Leg*l,int cand,double t,double omega,bool lift,int hold,int selected,
                 bool committed,double *qdd){
    if(!mode)return;
    double*o=row(it);int keep=lift?1-cand:cand,other=1-keep;
    int code=bind()?selected:mode-10;
    bool arm=committed;
    // Diagnostic arms use a causal command landmark. No future reversal time.
    if(mode>=10){
        if(first<0 && arm && (late?r[1]*r[2]<-.003:abs(r[1])>.345))first=it;
        arm=first>=0 && it-first<620;
    }
    const double old=q8::limit(m,d,keep,omega);
    double eta[2],risk[2];
    for(int side=0;side<2;side++){
        int f=side?3-other:other;
        const int j=3*f+2;
        const double* x=d->geom_xpos+3*feet[f];
        const double slack=m->jnt_range[2*(j+1)+1]-d->qpos[7+j];
        const double twist=omega*(x[1]-d->qpos[1]);
        const double reach=hypot(d->xanchor[3*(1+3*f)]-x[0],d->xanchor[3*(1+3*f)+1]-x[1]);
        risk[side]=clamp((reach-.125)/.14+.22*abs(twist)+.08*max(0.,d->qvel[j+6])
                         +.21*clamp((.5-slack)/.45,0.,1.),0.,1.);
        eta[side]=lift?.222+.022*risk[side]:arrival(d,l[f],f,n[f],t);
    }
    const double reserve=old-max(eta[0],eta[1])-.002*(1+hold);
    const double turning=clamp((abs(omega)+abs(r[2]))/.75,0.,1.);
    const double strain=clamp((.092-reserve)/.100,0.,1.);
    const double alarm=clamp(.48*turning+.72*strain+.20*max(risk[0],risk[1]),0.,1.);
    if(lift){
        // Choose exactly one leg, including the rear foot when its reach is worse.
        target=(risk[1]+.08*turning>risk[0])?3-other:other;
        gain=mode==2?clamp((alarm-.37)/.53,0.,1.):1.;
    }
    const double level=arm?(mode==2?max(gain,clamp((alarm-.54)/.38,0.,1.)):1.):0.;
    o[0]=arm?code:0;o[1]=target;o[2]=level;o[3]=old;o[4]=eta[0];o[5]=eta[1];o[6]=reserve;
    o[7]=keep;o[8]=lift;o[9]=turning;
    double delta=(code==BODY || code==STAGE)?(code==BODY?.009:.004)*level:0.;
    height+=clamp(delta-height,-.00018,.00028);
    if(height<1.e-9)height=0.;
    if(height>0.)qdd[2]=clip(qdd[2]-400.*height,10.);
    o[12]=height;
    if(code==TRACTION && level>0.){
        double norm=hypot(qdd[0],qdd[1]);
        const double cap=3.4-1.35*level,scale=min(1.,cap/max(1.e-8,norm));
        qdd[0]*=scale;qdd[1]*=scale;
        double before=qdd[5];qdd[5]=clip(qdd[5],20.-10.*level);
        o[13]=norm*(1.-scale);o[28]=abs(qdd[5]-before);
    }
}
static void foot(int it,int f,Leg&l,const mjData*d,double omega){
    if(!mode || f!=target)return;
    double*o=row(it);
    const int code=int(o[0]);const double u=o[2];
    if(u<=0.)return;
    int j=3*f+2;
    if(code==DESCEND || code==STAGE){
        double dt=min(max(0.,l.T-.156),u*(code==DESCEND?.014:.009));
        l.T-=dt;l.goal[2]-=.0025*u;
        o[10]=dt;o[29]=.0025*u;
    }
    if(code==PLACE || code==STAGE){
        const double *hip=d->xanchor+3*(1+j-2);
        const double dx=hip[0]-d->qpos[0],dy=hip[1]-d->qpos[1];
        const double T=l.T+.12,theta=omega*T;
        const double tx=hip[0]+d->qvel[0]*T+(cos(theta)-1.)*dx-sin(theta)*dy;
        const double ty=hip[1]+d->qvel[1]*T+sin(theta)*dx+(cos(theta)-1.)*dy;
        double x=tx-l.goal[0],y=ty-l.goal[1],norm=hypot(x,y);
        double k=min(.32,.012*u/max(1.e-8,norm));
        l.goal[0]+=k*x;l.goal[1]+=k*y;o[11]=k*norm;
    }
}
// Stage transfer only onto grounded toes. The actual release is decided by
// the original three-sample, load, plan and history checks on a later tick.
static void load(int it,int cand,const Leg*l,const double*n,double*w){
    if(!mode)return;
    double*o=row(it);
    if(o[0]!=STAGE || o[2]<=0. || o[8])return;
    for(int f:{1-cand,2+cand}){
        if(!l[f].air&&n[f]>15.&&w[f]>0.){
            double before=w[f];w[f]=min(1.,w[f]*(1.+.16*o[2]));
            o[14]+=w[f]-before;
        }
    }
}
}
// Plant-only identifiability experiment. Both worlds are identical until
// the first contact packet is closed. Only the evaluator knows the condition.
namespace r9_world {
static thread_local int onset=-1;
static thread_local bool bare=false;
extern "C" void r9_world_set(int delay,int hard){onset=delay;bare=bool(hard);}
template<class P> static void apply(P&p,const double*cfg,bool reveal){
    if(reveal){
        p.mu=cfg[2];p.capacity=cfg[3];p.maxsink=cfg[4];p.compliance=cfg[5];
        p.delta_mu=cfg[22];p.hardening=cfg[25];
    }else{
        p.mu=.5;p.capacity=1.e4;p.maxsink=0.;p.compliance=0.;p.delta_mu=0.;p.hardening=0.;
    }
}
}
