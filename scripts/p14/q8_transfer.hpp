// Q8. Inputs below are the proprioceptive estimate, the current command and the gait clock.
// No patch properties, future poses, independent score, or measured plant forces.
#pragma once
namespace q8 {
enum Mode {SHORTEN=1,PLACE=2,LOAD=4,RENEW=8,CONSTANT=16};
static thread_local int mode=0,flip=0;
static thread_local double *trace=nullptr;
static thread_local double window=0.,window_width=0.,severity=0.,phase_gain=0.;
static thread_local int since=-1;
extern "C" void q8_set(int m,int start,double from,double interval,double *buf){
    mode=m;flip=start;trace=buf;window=from;window_width=interval;
    severity=phase_gain=0.;since=-1;
}
static bool initial(int f){return (f==1||f==2)!=bool(flip);}
static double limit(const mjModel *m,const mjData *d,int diagonal,double omega){
    const double *q=d->qpos,*v=d->qvel;
    double t=.50;
    for(int f:{diagonal,3-diagonal}){
        const int k=3*f+2;
        const double knee=m->jnt_range[2*(k+1)+1];
        double slack=knee-q[k+7]-.025;
        if(slack<=0.)t=0.;
        else if(v[k+6]>.16)t=min(t,slack/v[k+6]);
        const double *hip=d->xanchor+3*(1+3*f),*toe=d->geom_xpos+3*feet[f];
        const double dx=hip[0]-toe[0],dy=hip[1]-toe[1],dz=hip[2]-toe[2];
        const double vx=v[0]-omega*(hip[1]-q[1]),vy=v[1]+omega*(hip[0]-q[0]);
        const double r2=.0955*.0955+2*.213*.213*(1.+cos(knee-.025));
        const double a=vx*vx+vy*vy,b=vx*dx+vy*dy,c=dx*dx+dy*dy+dz*dz-r2;
        if(c>=0.)t=0.;
        else if(a>1.e-6)t=min(t,(-b+sqrt(max(0.,b*b-a*c)))/a);
    }
    return clamp(t,0.,.50);
}
static void clock(const mjModel*m,const mjData*d,const Leg*legs,int cand,double omega,
                  const double*r,const double*normal,double t,double due,int it,int hold,double planned_swing,
                  bool lifting,bool measured,bool planned,bool ready,bool allowed){
    // Before the lift cand is in support. At a granted lift the other pair
    // becomes the retained support and cand starts the next swing.
    double *z=trace+it*20;
    const int keep=lifting?1-cand:cand,goal=1-keep;
    double tlim=limit(m,d,keep,omega),air=0.;
    for(int f:{goal,3-goal})if(legs[f].air)air=max(air,legs[f].t0+legs[f].T-t);
    const double bw=m->body_subtreemass[1]*9.81;
    double missing=clamp(max(1.-min(normal[goal],normal[3-goal])/(.10*bw),
                         1.-(normal[goal]+normal[3-goal])/(.65*bw)),0.,1.);
    double ts=lifting?planned_swing+.026:max(0.,air)+.006+.020*missing;
    double margin=tlim-ts-.002*(hold+1);
    double turn=clamp(abs(r[2])/.55+abs(omega-r[2]),0.,1.);
    double level=clamp((.048-margin)/.135,0.,1.)*(.35+.65*turn);
    if(lifting){
        since=it;
        phase_gain=(mode&CONSTANT)?.6:level;
    }
    severity=max(level,.93*severity);
    z[0]=keep;z[1]=tlim;z[2]=ts;z[3]=margin;z[4]=level;
    z[5]=t-due;z[6]=double(measured);z[7]=double(planned);
    z[8]=double(ready);z[9]=double(allowed);z[10]=double(lifting);
    z[11]=phase_gain;z[12]=turn;
}
static bool arm(int tick,double t){
    if(window<=0.)return true;
    const double *z=trace+20*tick;
    return t>=window && (z[3]<.045 || z[12]>.35 || t>=window+window_width);
}
static bool revisit(int it,int decision,int transfers,int episode){
    return (mode&RENEW)&&episode<8&&decision>=0&&transfers>=2&&it-decision>=200
           &&trace[it*20+3]<.015&&trace[it*20+12]>.35;
}
static double swing(int it,double duration,bool active){
    if(!(mode&SHORTEN)||!active)return duration;
    const double dt=min(max(0.,duration-.150),.020*phase_gain);
    trace[it*20+13]=dt;
    return duration-dt;
}
// Keep the nominal command. Recenter each future contact using a bounded
// constant-twist arc before descent. Never extend a leg beyond the old worst reach.
static void set_goal(int it,int f,double*goal,const double*q,const double*v,double yaw,
                    double omega,double T,double span,double hx,double hy,bool active){
    if(!(mode&PLACE)||!active||phase_gain<.01)return;
    const double vx=v[0],vy=v[1],w=clamp(omega,-1.,1.);
    double x[2],y[2],peak=0.;
    for(int j=0;j<2;j++){
        double t=T+(j?span:0.),theta=w*t;
        const double a=abs(w)<1.e-5?t:sin(theta)/w,b=abs(w)<1.e-5?0.:(1.-cos(theta))/w;
        x[j]=q[0]+a*vx-b*vy+cos(yaw+theta)*hx-sin(yaw+theta)*hy;
        y[j]=q[1]+a*vy+b*vx+sin(yaw+theta)*hx+cos(yaw+theta)*hy;
        peak=max(peak,hypot(goal[0]-x[j],goal[1]-y[j]));
    }
    double dx=.5*(x[0]+x[1])-goal[0],dy=.5*(y[0]+y[1])-goal[1];
    double s=min(.70,.016*phase_gain/max(1.e-9,hypot(dx,dy)));
    double after=0.;
    for(int j=0;j<2;j++)after=max(after,hypot(goal[0]+s*dx-x[j],goal[1]+s*dy-y[j]));
    if(after+.0005<peak){
        goal[0]+=s*dx;goal[1]+=s*dy;
        trace[it*20+14+f]=s*hypot(dx,dy);
    }
}
// Reweight only feet already estimated in contact. The load, streak,
// torque, range, and planned-unload decisions remain in the original core.
static void transfer(int it,double*wgt,const Leg*legs,int cand,const double*normal,
                     bool lifting,double time_to_due,bool enabled){
    if(!(mode&LOAD)||!enabled||lifting||time_to_due>.06||since<0)return;
    int a=1-cand,b=3-a;
    if(legs[a].air||legs[b].air||min(normal[a],normal[b])<12.||min(wgt[a],wgt[b])<=0.)return;
    double s=max(phase_gain,severity)*clamp((.06-time_to_due)/.045,0.,1.);
    for(int f:{a,b}){
        double w=wgt[f];wgt[f]=min(1.,w*(1.+.35*s));
        trace[it*20+18]+=wgt[f]-w;
    }
    trace[it*20+19]=s;
}
}
