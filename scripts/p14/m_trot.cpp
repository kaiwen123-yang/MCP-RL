// P14-M: simulation only. Floating-base inverse dynamics and contact-phased trot.
// Plant state is read from the original Go2 model; only twelve target positions are written.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <limits>
using namespace std;
static double clip(double x,double m){return clamp(x,-m,m);}
static void path(double x,double v,double y,double T,double s,double*o){
    double a=10*(y-x)-6*T*v,b=-15*(y-x)+8*T*v,c=6*(y-x)-3*T*v;
    o[0]=x+s*(v*T+s*s*(a+s*(b+s*c)));
    o[1]=v+s*s*(3*a+s*(4*b+s*5*c))/T;
    o[2]=s*(6*a+s*(12*b+s*20*c))/(T*T);
}
struct Leg {
    double t0=0,T=0,start[3]{},speed[3]{},goal[3]{},weight=1;
    bool air=false,hit=false;
};
static int feet[]={26,39,52,65};
static void state(const mjData*d,double*out){
    copy_n(d->qpos,19,out);
    copy_n(d->qvel,18,out+19);
}
extern "C" int run(mjModel*m,mjData*d,const double*ref,int n,const double*p,double*log,int*reason){
    using Clock=chrono::steady_clock;
    *reason=0;
    if(m->nv!=18||m->nq!=19||m->nu!=12||abs(m->opt.timestep-.0002)>1.e-12) return -1;
    double tstart=d->time, xref=d->qpos[0],yref=d->qpos[1];
    // p: swing,overlap,height,clearance,placement,gain,forward,velocityK,postureK,footK,drag,width,...
    const double T=p[0],overlap=p[1],period=T+overlap;
    Leg leg[4];int next=0;
    double due=T*.5+overlap;
    int streak[4]={}; int bearing[4]={}; double prevF[4]={}; double cmdmargin=1e3,actmargin=1e3;
    for(int it=0; it<n; ++it) {
        auto begin=Clock::now();
        double t=it*.002;
        mj_forward(m,d);
        const double *r=ref+it*3,*q=d->qpos,*v=d->qvel;
        double yaw=atan2(d->xmat[9+3],d->xmat[9]);
        double roll=atan2(d->xmat[9+7],d->xmat[9+8]),pitch=asin(clamp(-d->xmat[9+6],-1.,1.));
        double ex=r[0]*cos(r[1]),ey=r[0]*sin(r[1]),yawerr=remainder(r[1]-yaw,2*M_PI);
        double omega=clip(r[2]+2.7*yawerr,1.);
        double *out=log+it*128;
        state(d,out);
        double J[4][54],V[4][3],jd[54],feetpos[4][3],qdd[18]{},tau[18];
        double acc[4][3]{},force[4][3]{};
        bool contact[4]{};
        double normal[4]={};
        for(int ci=0;ci<d->ncon;ci++){
            auto& c=d->contact[ci];
            for(int f=0;f<4;f++) if((c.geom1==0&&c.geom2==feet[f])||(c.geom2==0&&c.geom1==feet[f])){
                double wrench[6];mj_contactForce(m,d,ci,wrench);
                normal[f]+=wrench[0];contact[f]=true;
            }
        }
        int cand=next?1:0;
        bool ready=true;
        for(int f=0;f<4;f++) {
            streak[f]=contact[f]?streak[f]+1:0;
            auto &l=leg[f];
            if(!it && (f==1||f==2)) l.weight=0;
            if(f!=cand && f!=3-cand && streak[f]<2)ready=false;
        }
        double bw=m->body_subtreemass[1]*9.81;
        int a=1-cand,bfoot=3-a;
        for(int f=0; f<4; ++f){
            bearing[f]=(normal[f]>=.10*bw)?bearing[f]+1:0;
            out[122+f]=normal[f];
        }
        bool measured=bearing[a]>=3 && bearing[bfoot]>=3 && (normal[a]+normal[bfoot])>=.65*bw;
        bool planned=prevF[a]+prevF[bfoot]>=.80*bw && prevF[cand]+prevF[3-cand]<=.20*bw;
        out[126]=int(measured)+2*int(planned);
        bool grant=measured && planned;
        bool lift=t>=due-1.e-8 && ready && grant;
        if(lift){next=1-next;due=t+period;}
        double kz=p[8];
        double xerr=clip(xref-q[0],.2),yerr=clip(yref-q[1],.2);
        qdd[0]=clip(p[7]*(ex-v[0])+p[12]*xerr,3.5);
        qdd[1]=clip(p[7]*(ey-v[1])+p[12]*yerr,3.5);
        qdd[2]=clip(kz*(p[2]-q[2])-1.6*sqrt(kz)*v[2],10.);
        qdd[3]=clip(-p[13]*roll-1.55*sqrt(p[13])*v[3],105.);
        qdd[4]=clip(-p[13]*pitch-1.55*sqrt(p[13])*v[4],105.);
        qdd[5]=clip(15*(omega-v[5]),45.);
        double level=0;
        for(int f=0;f<4;f++){
            Leg& l=leg[f]; int g=feet[f],body=m->geom_bodyid[g];
            double *pos=feetpos[f];copy_n(d->geom_xpos+3*g,3,pos);
            bool initial=!it&&(f==1||f==2);
            if(initial || (lift&&(f==cand||f==3-cand))){
                l.t0=t;l.T=initial?.097:T;l.air=true;l.hit=false;
                copy_n(pos,3,l.start);
                double sv[6];mj_objectVelocity(m,d,mjOBJ_GEOM,g,sv,0);copy_n(sv+3,3,l.speed);
                double step=l.T+.5*(T+2*overlap);
                double hx=(f<2?.1934:-.1934)+p[6],hy=(f%2?-1:1)*p[11];
                double h=yaw+omega*step;
                l.goal[0]=q[0]+cos(h)*hx-sin(h)*hy+step*((1-p[4])*ex+p[4]*v[0])+p[5]*(v[0]-ex);
                l.goal[1]=q[1]+sin(h)*hx+cos(h)*hy+step*((1-p[4])*ey+p[4]*v[1])+p[5]*(v[1]-ey);
                l.goal[2]=.021;
            }
            double s=l.T?(t-l.t0)/l.T:1.;
            if(l.air && s>.62 && contact[f])l.hit=true;
            if(l.air&&(s>=1.-1.e-8||l.hit)){l.air=false;}
            if(l.air)l.weight=0;
            else {
                l.weight=contact[f]?clamp(l.weight+.002/p[14],.0,1.):0.;
                if(f==(next?1:0)||f==3-(next?1:0)){
                    if(due-t<p[14] && ready)l.weight*=clamp((due-t)/p[14],.08,1.);
                }
            }
            double pt[3];copy_n(pos,3,pt);if(!l.air)pt[2]-=.022;
            mj_jac(m,d,J[f],nullptr,pt,body);
            mj_jacDot(m,d,jd,nullptr,pt,body);
            mju_mulMatVec(V[f],J[f],v,3,18);
            double rhs[3],hessian[9]{},right[3]{};
            for(int b=0;b<3;b++){
                double target[3]{};
                if(l.air){
                    path(l.start[b],l.speed[b],l.goal[b],l.T,clamp(s,0.,1.),target);
                    if(b==2 && l.t0>0){
                        double u=clip(s,1.);
                        double c=p[3];
                        target[0]+=c*16*u*u*(1-u)*(1-u);
                        target[1]+=c*32*u*(1-u)*(1-2*u)/l.T;
                        target[2]+=c*32*(1-6*u+6*u*u)/(l.T*l.T);
                    }
                    acc[f][b]=target[2]+p[9]*(target[0]-pos[b])+1.65*sqrt(p[9])*(target[1]-V[f][b]);
                } else {
                    acc[f][b]=-p[15]*V[f][b];
                    if(b==2&&!contact[f])acc[f][b]+=max(-50.,-2400.*(pos[b]-.018));
                }
                rhs[b]=acc[f][b]-mju_dot(jd+18*b,v,18)-mju_dot(J[f]+18*b,qdd,6);
                auto j=J[f]+18*b+6+3*f;
                for(int a=0;a<3;a++){
                    right[a]+=j[a]*rhs[b];
                    for(int z=0;z<3;z++)hessian[3*a+z]+=j[a]*j[z];
                }
            }
            for(int a=0;a<3;a++)hessian[4*a]+=.00004;
            mju_cholFactor(hessian,3,1e-12);
            mju_cholSolve(qdd+6+f*3,hessian,right,3);
            for(int a=0;a<3;a++)qdd[6+3*f+a]=clip(qdd[6+3*f+a],600);
            level+=l.weight;
        }
        mj_mulM(m,d,tau,qdd);
        for(int a=0;a<18;a++)tau[a]+=d->qfrc_bias[a]-d->qfrc_passive[a];
        double H[36]{},b[6],u[6];copy_n(tau,6,b);
        for(int f=0;f<4;f++){
            double w=leg[f].weight;
            for(int ax=0;ax<3;ax++){
                auto j=J[f]+18*ax;
                for(int a=0;a<6;a++)for(int z=0;z<6;z++)H[6*a+z]+=j[a]*j[z]*w;
            }
        }
        for(int a=0;a<6;a++)H[7*a]+=a<3?.0008:.00008;
        mju_cholFactor(H,6,1e-11);mju_cholSolve(u,H,b,6);
        for(int f=0;f<4;f++){
            for(int ax=0;ax<3;ax++)force[f][ax]=leg[f].weight*mju_dot(u,J[f]+18*ax,6);
            double *fr=force[f];
            fr[2]=clamp(fr[2],0.,180.);
            double ratio=min(1.,p[16]*fr[2]/max(hypot(fr[0],fr[1]),1e-10));
            fr[0]*=ratio;fr[1]*=ratio;prevF[f]=fr[2];
            for(int ax=0;ax<3;ax++)for(int a=0;a<18;a++)tau[a]-=J[f][18*ax+a]*fr[ax];
        }
        int sat=0;
        for(int a=0;a<12;a++){
            double vel=v[6+a],pos=q[7+a],motor=p[10]*tanh(vel*5)*m->dof_frictionloss[6+a];
            double need=tau[6+a]+motor;
            double lo=max(m->actuator_forcerange[2*a],60*(m->actuator_ctrlrange[2*a]+1e-6-pos)-5*vel);
            double hi=min(m->actuator_forcerange[2*a+1],60*(m->actuator_ctrlrange[2*a+1]-1e-6-pos)-5*vel);
            if(!isfinite(need)||lo>hi){*reason=3;return it;}
            double use=clamp(need,lo,hi);
            sat+=abs(use-need)>1e-7;
            double input=pos+(use+5*vel)/60;
            if(!isfinite(input)||input<m->actuator_ctrlrange[2*a]||input>m->actuator_ctrlrange[2*a+1]){
                *reason=4;return it;
            }
            d->ctrl[a]=input;
            out[37+a]=input;out[49+a]=use;out[61+a]=need;
            cmdmargin=min(cmdmargin,min(input-m->actuator_ctrlrange[2*a],m->actuator_ctrlrange[2*a+1]-input));
        }
        out[73]=sat;out[74]=lift;out[75]=level;
        for(int f=0;f<4;f++){
            out[76+f]=leg[f].air;out[80+f]=contact[f];out[84+f]=leg[f].weight;
            for(int i=0;i<3;i++)out[88+3*f+i]=force[f][i];
            for(int i=0;i<3;i++)out[100+3*f+i]=feetpos[f][i];
        }
        out[112]=xerr;out[113]=yerr;out[114]=yawerr;out[115]=omega;
        out[116]=chrono::duration<double,micro>(Clock::now()-begin).count();
        xref+=.002*ex;yref+=.002*ey;
        for(int sub=0;sub<10;sub++){
            mj_step(m,d);
            out[127]++;
            bool nonfoot=false,on[4]{};
            for(int ci=0; ci<d->ncon;ci++){
                auto&co=d->contact[ci];
                if(co.geom1!=0&&co.geom2!=0)continue;
                int foot=max(co.geom1,co.geom2);
                int k=0;while(k<4&&feet[k]!=foot)k++;
                if(k>=4)nonfoot=true;else on[k]=true;
            }
            for(int f=0;f<4;f++) if(on[f]){
                double sv[6];mj_objectVelocity(m,d,mjOBJ_GEOM,feet[f],sv,0);
                out[117]+=.0002*hypot(sv[3]-.022*sv[1],sv[4]+.022*sv[0]);
            }
            for(int a=0;a<12;a++){
                double q0=d->qpos[a+7];auto box=m->jnt_range+2*(a+1);
                actmargin=min(actmargin,min(q0-box[0],box[1]-q0));
                out[118]+=.0002*abs(d->actuator_force[a]*d->qvel[6+a]);
                out[119]=max(out[119],abs(d->actuator_force[a])/m->actuator_forcerange[2*a+1]);
            }
            out[120]=actmargin;out[121]=cmdmargin;
            double rot[9];mju_quat2Mat(rot,d->qpos+3);
            if(nonfoot||d->qpos[2]<.12||abs(atan2(rot[7],rot[8]))>1.2||abs(rot[6])>sin(1.2)){*reason=1;return it+1;}
            if(actmargin<0){*reason=2;return it+1;}
            if(abs(d->time-tstart-(it*10+sub+1)*.0002)>1.e-7){*reason=5;return it+1;}
        }
    }
    return n;
}
