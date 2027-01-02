// P14-O: M plus a separate observation path, command FIFO and local yielding terrain.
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
#ifdef MCP_Q8
#include "q8_transfer.hpp"
#ifdef MCP_R9
#include "r9_control.hpp"
#ifdef MCP_T9
#include "t9_control.hpp"
#endif
#endif
#endif
static void state(const mjData*d,double*out){
    copy_n(d->qpos,19,out);
    copy_n(d->qvel,18,out+19);
}
#ifdef MCP_D4
#include "d4_contact.hpp"
#endif
#ifdef MCP_J8
#include "j8_context.hpp"
#endif
#include "o_world.hpp"
#ifdef MCP_D6
#include "d6_contact.hpp"
#endif
#ifdef MCP_JOINT
#include "z_policy.hpp"
#endif
#ifdef MCP_INERTIAL
#ifdef MCP_H4
#include "h4_momentum.hpp"
#endif
#include "s_observer.hpp"
#ifdef MCP_CORRECT
#include "s2_accel.hpp"
#ifdef MCP_HISTORY
#include "s3_pair.hpp"
#endif
#endif
#endif
#if defined(MCP_PROBE) || defined(MCP_CHAIN)
#include "a2_probe.hpp"
#endif
#ifdef MCP_J4
#ifdef MCP_U5
#include "c5_interval.hpp"
#endif
#ifdef MCP_P8
#include "p8_action.hpp"
#endif
#include "j4_actor.hpp"
#ifdef MCP_M8
#include "m8_action.hpp"
#ifdef MCP_O8
#include "o8_feedback.hpp"
#endif
#endif
#endif
#ifdef MCP_E5
#include "e5_residual.hpp"
#endif
#ifdef MCP_L4
#include "l4_compensation.hpp"
#endif
#ifdef MCP_G4
#include "g4_line.hpp"
#endif
#ifdef MCP_H5_STRESS
#include "h5_stress.hpp"
#endif
extern "C" int rollout(mjModel*m,mjData*world,const double*ref,int n,const double*p,double*log,int*reason,
        const double*cfg,const double*weights,double*extra
#ifdef MCP_WALKWAY
        ,double*material_log
#endif
        ){
    std::lock_guard<std::mutex> serial(support_world::run_lock);
    mjData*d=world;
    const int sense=int(cfg[7]),lag=int(cfg[8]),hold=int(cfg[9]);
    if(sense<0||sense>3||lag<0||lag>=32||hold<0||hold>=32||m->nsensordata<85)return -1;
#ifdef MCP_JOINT
    // Protected M low level, packet at -2 ms, controlled early and late actions.
    if(sense!=0 || hold!=0 || int(cfg[12])!=4 || !weights)return -1;
    EventActor actor(cfg+18);
    int pre=0,post=0;const int wait=int(cfg[12]),cut=int(cfg[13]);
#else
#ifdef MCP_J4
    if(!joint4::opts||!joint4::trace||sense!=3||lag!=0||int(cfg[12])!=4)return -1;
    joint4::Actor choice;
#ifdef MCP_J8
    if(!j8::log || !j8::costs || !j8::raw)return -1;
    int episode8=0;
#ifdef MCP_M8
    if(!m8::events)return -1;
#endif
    auto reset8=[&](){
        joint4::trace=j8::log+272*episode8;
        c6::baseline=j8::raw+48*episode8;
        j8::index=episode8;
    };
    reset8();
#endif
    int pre=0;
    const int post=0,wait=int(cfg[12]),cut=int(cfg[13]);
#else
    const int pre=int(cfg[10]),post=int(cfg[11]),wait=int(cfg[12]),cut=int(cfg[13]);
#endif
#endif
#ifdef MCP_D4
    d4::logval.fill(0.);
#endif
    support_world::Patch patch(m,world,cfg);
#ifdef MCP_R9
    if(!r9::logbuf || sense!=3)return -1;
    if(r9_world::bare)j8_ground::left=j8_ground::right=0.;
    if(r9_world::onset>=0)r9_world::apply(patch,cfg,false);
#endif
#ifdef MCP_INERTIAL
    if(!weights)return -1;
    RobotSensors bridge(m,weights);
#ifdef MCP_T9
    mjModel*plantModel=m;
    if(!t9::c.trace||!t9::c.ctrl||!t9::c.draw)return -1;
    if(t9::flag(t9::SPLIT))copy_n(t9::c.ctrl,12,bridge.model->dof_frictionloss+6);
#endif
#ifdef MCP_E5
    e5::Correction observer5;
#endif
#ifdef MCP_CORRECT
    AccelCorrection correction;
#endif
#else
    LearnedObserver observer(weights);
#endif
    unique_ptr<mjData,decltype(&mj_deleteData)> estimate((sense&1)?mj_makeData(m):nullptr,mj_deleteData);
    double queue[32][12]{},last[12];
    copy_n(world->ctrl,12,last);
    int watch=-1,arm=-1,event=-1,decision=-1,consumed=-1;
#ifdef MCP_ADAPT
    double travel[4]{},enabled_until=-1.;
#endif
#ifdef MCP_SUPPORT
    int priorHit[4]={-1000,-1000,-1000,-1000};
    double ramp[4]{},slip[4]{};
#ifdef MCP_TOOLKIT
    const double* gain=cfg+18;
#elif defined(MCP_CROSS)
    const double* gain=weights+4;
#else
    const double* gain=weights;
#endif
#ifdef MCP_TOOLKIT
    int flags=0;
#else
    const int flags=int(gain[9]);  // 1 search, 2 ramp memory, 4 traction response
#endif
#endif
#ifdef MCP_LATCH
    int seen[4]={-2,-2,-2,-2};
#endif
    bool closed=false;
#ifdef MCP_CHAIN
    int swing_choice=-1;
#ifdef MCP_RECOVER
    double lowering=0.;
#endif
#endif

    using Clock=chrono::steady_clock;
    *reason=0;
    if(m->nv!=18||m->nq!=19||m->nu!=12||abs(m->opt.timestep-.0002)>1.e-12) return -1;
    double tstart=d->time, xref=d->qpos[0],yref=d->qpos[1];
    // p: swing,overlap,height,clearance,placement,gain,forward,velocityK,postureK,footK,drag,width,...
    const double T=p[0],overlap=p[1],period=T+overlap;
    if(sense&1)xref=yref=0.;
    Leg leg[4];int next=0;
#ifdef MCP_Q8
    if(!q8::trace)return -1;
    next=q8::flip;
#endif
    double due=T*.5+overlap;
    int streak[4]={}; int bearing[4]={}; double prevF[4]={}; double cmdmargin=1e3,actmargin=1e3;
    for(int it=0; it<n; ++it) {
        auto begin=Clock::now();
        double t=it*.002;
        d=world;
#ifdef MCP_WALKWAY
        patch.record=material_log+it*32;
#endif
        patch.locate();
        mj_forward(m,d);
#ifdef MCP_O8
        o8::stamp(it,0,chrono::duration<double,micro>(Clock::now()-begin).count());
#endif
#ifdef MCP_INERTIAL
#ifdef MCP_SUPPORT
#ifdef MCP_CROSS
#if defined(MCP_ADAPT) || defined(MCP_HISTORY)
        double*e=extra+it*256;
#else
        double*e=extra+it*240;
#endif
#else
        double*e=extra+it*224;
#endif
#elif defined(MCP_CORRECT)
        double*e=extra+it*208;
#else
        double*e=extra+it*192;
#endif
#else
#ifdef MCP_JOINT
        double*e=extra+it*256;
#elif defined(MCP_PROBE)
        double*e=extra+it*192;
#elif defined(MCP_TOOLKIT)
        double*e=extra+it*224;
#else
        double*e=extra+it*128;
#endif
#endif
        double *out=log+it*128;
        state(world,out);
        bool touch[4]{};double actual[4]{};
        for(int ci=0;ci<world->ncon;ci++){
            auto& c=world->contact[ci];
            for(int f=0;f<4;f++) if((c.geom1==0&&c.geom2==feet[f])||(c.geom2==0&&c.geom1==feet[f])){
                double wrench[6];mj_contactForce(m,world,ci,wrench);
                actual[f]+=wrench[0];touch[f]=true;
            }
        }
        const double *imu=world->sensordata+81,*gyro=world->sensordata+75;
        copy_n(actual,4,e+12);copy_n(world->qpos+7,12,e+64);copy_n(world->qvel+6,12,e+76);
        copy_n(gyro,3,e+112);copy_n(imu,4,e+115);
        for(int f=0;f<4;f++){
            e[16+f]=touch[f];
            e[20+f]=patch.id[f];
        }
#ifdef MCP_INERTIAL
#ifdef MCP_H4
        if(sense!=3 || lag || !h4::feed(it,bridge.model.get(),weights,world->sensordata+72,imu,bridge.dv,bridge.samples))return -1;
#endif
#ifdef MCP_H5_STRESS
        double proxy[12];
        if(!h5::perturb(bridge,last,e+64,e+76,it,proxy))return -1;
#ifdef MCP_T9
        if(t9::flag(t9::SPLIT))m=bridge.model.get();
#endif
        if(!bridge.measure(it,e+64,e+76,imu,gyro,proxy,lag,e))return -1;
#else
        if(!bridge.measure(it,e+64,e+76,imu,gyro,last,lag,e))return -1;
#endif
#ifdef MCP_CORRECT
        correction.correct(bridge,last,world->sensordata+72,imu,weights,it,e);
#endif
#else
        if(weights){
            observer.infer(it,e+64,e+76,imu,gyro,last);
            double R[9];mju_quat2Mat(R,imu);
            observer.estimate(it,lag,atan2(R[3],R[0]),e);
            e[10]=max(0,it-lag);
        } else if(sense)return -1;
#endif
#ifdef MCP_E5
        if(sense!=3 || !observer5.update(extra,ref,it))return -1;
        const double*residual=e5::diagnostics+24*it;
#endif
        if(sense&1){
            d=estimate.get();
            d->time=t;
            d->qpos[0]=e[8];d->qpos[1]=e[9];d->qpos[2]=e[3];
            copy_n(imu,4,d->qpos+3);copy_n(e+64,12,d->qpos+7);
            copy_n(e,3,d->qvel);copy_n(gyro,3,d->qvel+3);copy_n(e+76,12,d->qvel+6);
#ifdef MCP_E5
            if(e5::flags&1){
                for(int i=0;i<2;i++){
                    d->qvel[i]=residual[18+i];
                    d->qpos[i]+=residual[20+i];
                }
            }
#endif
            // Only kinematics, inertia, bias/passive forces are used from this predicted state.
#ifdef MCP_INERTIAL
            mj_fwdPosition(bridge.model.get(),d);mj_fwdVelocity(bridge.model.get(),d);
#else
            mj_forward(m,d);
#endif
        }
#ifdef MCP_O8
        o8::stamp(it,1,chrono::duration<double,micro>(Clock::now()-begin).count());
#endif
        const double *r=ref+it*3,*q=d->qpos,*v=d->qvel;
        double yaw=atan2(d->xmat[9+3],d->xmat[9]);
        double roll=atan2(d->xmat[9+7],d->xmat[9+8]),pitch=asin(clamp(-d->xmat[9+6],-1.,1.));
#ifdef MCP_JOINT
        double yawerr=remainder(r[1]-yaw,2*M_PI);
#else
        double ex=r[0]*cos(r[1]),ey=r[0]*sin(r[1]),yawerr=remainder(r[1]-yaw,2*M_PI);
#endif
        double omega=clip(r[2]+2.7*yawerr,1.);

        double J[4][54],V[4][3],jd[54],feetpos[4][3],qdd[18]{},tau[18];
        double acc[4][3]{},force[4][3]{};
        bool contact[4]{};
        double normal[4]={};
        for(int f=0;f<4;f++){
            normal[f]=(sense&2)?e[4+f]:actual[f];
#ifdef MCP_E5
            if(e5::flags&2)normal[f]=residual[14+f];
#endif
            contact[f]=(sense&2)?normal[f]>cfg[14]:touch[f];
        }
#ifdef MCP_LATCH
        // Only this event clock changes. No ground ID, magnitude or future contacts.
        if(watch>=0 && event<0 && it>arm+int(.80*T/.002) &&
             (contact[watch] || seen[watch]==it-1))event=it;
#else
        if(watch>=0 && event<0 && it>arm+int(.80*T/.002) && contact[watch])event=it;
#endif
        int age=event<0?-1:it-event;
#ifdef MCP_T9
        t9::forecast(it,hold,d,it?e-256:e,it?queue[(it-1)%32]:last,last,normal);
#endif
        if(age>=0 && age>=wait && decision<0){
            decision=it;
            // At the first new lift the old support is irrevocably gone for this decision.
            if(!closed && age+hold<=cut)consumed=decision+hold;
        }
#ifdef MCP_U5
        // No new pulse after the last observation at the start of event+3.
#ifdef MCP_U6
        // A command issued at age k first acts during [k+hold,k+hold+1).
        // The last measurement available to the high-level policy is taken at age 3.
        bool probing=age>=0 && age+hold<3 && age<wait;
#else
        bool probing=age>=0 && age<3 && age<wait;
#endif
#else
        bool probing=age>=0 && age<wait;
#endif
#ifdef MCP_J4
#ifdef MCP_Z5
        if(age==0){
            auto start=Clock::now();
            choice.begin(extra,r,it,watch);
            auto&record=joint4::trace;
#ifdef MCP_M8
            record[269]=choice.pre;
#ifdef MCP_P8
            const bool available=p8::permit(record,episode8,choice.pre);
            if((m8::mode&1) && ((p8::mask&p8::GATE)?!available:!m8::informative(record))){
#else
            if((m8::mode&1) && !m8::informative(record)){
#endif
                choice.pre=0;record[250]=0;record[263]=1.;
            }
            record[268]=chrono::duration<double,micro>(Clock::now()-start).count();
#else
            record[268]=chrono::duration<double,micro>(Clock::now()-start).count();
            record[269]=choice.pre;
#endif
            if(record[268]>joint4::opts[7]){choice.pre=0;record[250]=0;record[270]=1.;}
            pre=choice.pre;
        }
#else
        if(age==0){choice.begin(extra,r,it,watch);pre=choice.pre;}
#endif
        if(decision==it){
            auto start=Clock::now();

#ifdef MCP_R9
            r9::context(leg,next?1:0,t,omega,hold);
#endif
            choice.choose(m,d,p,r,extra,event,it,watch,normal,consumed>=0);
            joint4::trace[255]=chrono::duration<double,micro>(Clock::now()-start).count();
#ifdef MCP_Z5
            if(consumed>=0 && joint4::trace[255]>joint4::opts[7]){
                joint4::trace[271]=1.;
                choice.post=0;joint4::trace[254]=0.;
            }
#endif
        }
        int program=choice.action(it,consumed,decision);
#ifdef MCP_R9
        const int r9choice=program;
        if(r9::bind())program=0;
#endif
        if(decision==it && program>=4)due+=.022;  // one extra overlap, no gate bypass
        const double chosen_T=joint4::duration(program),chosen_O=joint4::overlap(program);
#endif
#ifdef MCP_TOOLKIT
        // New mechanical continuations can first act after legal commitment. Memory
        // of the incoming leg and slip signal is updated in all arms identically.
        flags=(consumed>=0 && it>=consumed && it<consumed+int(gain[8]))?int(gain[9]):0;
        e[61]=flags;
#endif
#ifdef MCP_JOINT
        auto elapsed=[&](){return chrono::duration<double,micro>(Clock::now()-begin).count();};
        if(age==0){
            if(event<9)return -1;
            pre=actor.request(extra,log,event,watch,false);
            actor.elapsed_first=elapsed();
            if(actor.elapsed_first>actor.cfg[5]){actor.missed_first=true;pre=0;}
            actor.initial=pre;
        }
        bool choose=(decision==it && consumed>=0);
        if(choose)post=actor.request(extra,log,event,watch,true);
        if(decision==it && !choose)actor.missed_second=true;
        // Reuse the same inverse-dynamics path. Only the last evaluation may send a command.
        auto solve=[&](int action,bool preview)->int{
        std::fill_n(qdd,18,0.);
        double ex=r[0]*cos(r[1]),ey=r[0]*sin(r[1]);
#else
        int action=(decision>=0 && consumed>=0 && it<decision+int(cfg[16]))?post:0;
#endif
#ifdef MCP_CHAIN
        const bool crouch=action==1;
        if(crouch)action=0;
#endif
        bool unload=(action==1||action==3);
        bool ease=(action==2||action==3);
        bool retain=(action==4||action==5);
        bool quiet=(action==5);
        int cand=next?1:0;
        bool ready=true;
        for(int f=0;f<4;f++) {
            streak[f]=contact[f]?streak[f]+1:0;
            auto &l=leg[f];
#ifdef MCP_Q8
            if(!it && q8::initial(f))l.weight=0.;
#else
            if(!it && (f==1||f==2)) l.weight=0;
#endif
            if(f!=cand && f!=3-cand && streak[f]<2)ready=false;
        }
        double bw=m->body_subtreemass[1]*9.81;
        int a=1-cand,bfoot=3-a;
#ifdef MCP_CORRECT
        double guard[4];
#ifdef MCP_CROSS
        const double*innovation=e+224;
#else
        const double*innovation=e+192;
#endif
        for(int j=0;j<4;j++){
            guard[j]=normal[j]+weights[9]*(min(innovation[4+j],normal[j])-normal[j]);
            if(innovation[10]<-weights[10])guard[j]=0.;
        }
#endif
        for(int f=0; f<4; ++f){
#ifdef MCP_INERTIAL
#ifdef MCP_CORRECT
            bearing[f]=(guard[f]>=(.10+weights[3])*bw)?bearing[f]+1:0;
#else
            bearing[f]=(normal[f]>=(.10+weights[3])*bw)?bearing[f]+1:0;
#endif
#else
            bearing[f]=(normal[f]>=.10*bw)?bearing[f]+1:0;
#endif
            out[122+f]=normal[f];
        }
        bool measured=bearing[a]>=3 && bearing[bfoot]>=3 && (normal[a]+normal[bfoot])>=.65*bw;
        bool planned=prevF[a]+prevF[bfoot]>=.80*bw && prevF[cand]+prevF[3-cand]<=.20*bw;
        out[126]=int(measured)+2*int(planned);
#ifdef MCP_INERTIAL
#ifdef MCP_CORRECT
        measured=measured && (guard[a]+guard[bfoot])>=(.65+weights[4])*bw;
#else
        measured=measured && (normal[a]+normal[bfoot])>=(.65+weights[4])*bw;
#endif
        out[126]=int(measured)+2*int(planned);
#endif
#ifdef MCP_HISTORY
        // Diagonals (0,3) or (1,2) remain in support. No simulated load enters the check.
        const bool permitted=SupportHistory().permit(weights,e,it,a);
        e[246]=double(permitted);e[247]=double(measured);e[248]=double(planned);
        e[249]=double(ready);e[250]=double(t>=due-1.e-8);
        measured=measured && permitted;
        out[126]=int(measured)+2*int(planned);
#endif
#ifdef MCP_RECOVER
        const int enabled=(consumed>=0 && it>=consumed && it<consumed+700)?int(cfg[19]):0;
        const bool overdue=t>=due-1.e-8;
        const bool extra_ready=(enabled&1) && overdue && t-due>=.01-1.e-8 && ready && planned
                && normal[a]>=.10*bw && normal[bfoot]>=.10*bw && normal[a]+normal[bfoot]>=.65*bw && e[244+a]>=.97;
        if(!measured && extra_ready){
            measured=true;e[61]=1.;
            // The real load and the original decision flags remain separately logged.
            out[126]=int(measured)+2*int(planned);
        }
        bool changed_weights=false;
#endif
        bool grant=measured && planned;
        bool lift=t>=due-1.e-8 && ready && grant;
        if(retain && age<wait+int(cfg[17]))lift=false;
#ifdef MCP_RECOVER
        changed_weights=(enabled&2) && overdue && !lift && ready
                && normal[a]>=.08*bw && normal[bfoot]>=.08*bw;
        e[62]=double(changed_weights);
        double goal=0.;
        if((enabled&4)&&overdue&&!lift){
            for(int f: {cand,3-cand}){
                const int k=3*f+2;
                double gap=m->jnt_range[2*(k+1)+1]-q[7+k]-.040*max(0.,v[6+k]);
                goal=max(goal,.024*clamp((.42-gap)/.30,0.,1.));
            }
        }
        lowering+=(goal>lowering?.095:.031)*(goal-lowering);
        if(lowering<1.e-8)lowering=0.;
        e[63]=lowering;
#endif
#ifdef MCP_CHAIN
        // The second irreversible choice is made on the next actual support handover.
        if(lift && swing_choice==-1 && event>=0){
            swing_choice=(consumed>=0 && it>consumed)?it:-2;
        }
        bool compress=swing_choice==it && cfg[18]==1.;
        e[251]=swing_choice;e[252]=double(compress);
        e[253]=crouch?1.:action;
#endif
#ifdef MCP_Q8
        q8::clock(m,d,leg,cand,omega,r,normal,t,due,it,hold,chosen_T,lift,measured,planned,ready,permitted);
#endif
        if(lift){
            if(watch>=0 && event>=0)closed=true;
            if(watch<0 && t>=cfg[15]){
#ifdef MCP_P8
                if(p8::skip>0)--p8::skip;
                else
#endif
#ifdef MCP_Q8
                if(q8::arm(it,t))
#endif
                {watch=cand;arm=it;}
            }
            next=1-next;due=t+period;
#ifdef MCP_J4
            if(program)due=t+(chosen_T+chosen_O);
            if(consumed>=0&&it>=decision&&choice.transfers<4){
                joint4::trace[264+choice.transfers]=it;
                choice.transfers++;
            }
#endif
#ifdef MCP_CHAIN
            if(compress)due-=.024;
#endif
        }
#ifdef MCP_J8
        // The previous four scheduled transfers have already completed.
        // Start the next contact history on a *later* lift, without resetting the plant.
        if(lift && j8::repeat && episode8+1<j8::cap && decision>=0 &&
           ((choice.transfers==4 && joint4::trace[267]<it) || consumed<0
#ifdef MCP_Q8
              || q8::revisit(it,decision,choice.transfers,episode8)
#ifdef MCP_T9
              || t9::renew(it,decision,choice.transfers,episode8)
#endif
#endif
            )){
            ++episode8;reset8();choice=joint4::Actor{};
            watch=cand;arm=it;event=decision=consumed=-1;closed=false;pre=0;
        }
#endif
        e[24]=watch;e[25]=arm;e[26]=event;e[27]=decision;e[28]=consumed;e[29]=closed;e[30]=action;
        e[31]=probing?pre:0;e[32]=due-t;e[33]=age;e[34]=it-hold;
        if(quiet){ex*=.88;ey*=.88;}

#ifdef MCP_M8
        double *delta8=m8::events+it*7;
        m8::compute(joint4::trace,v,r,it,decision,consumed,choice.transfers,delta8);
#endif
#ifdef MCP_O8
        o8::apply(m,q,v,normal,extra,it,decision,consumed,delta8);
        o8::stamp(it,2,chrono::duration<double,micro>(Clock::now()-begin).count());
#endif
        double kz=p[8];
        double xerr=clip(xref-q[0],.2),yerr=clip(yref-q[1],.2);
        qdd[0]=clip(p[7]*(ex-v[0])+p[12]*xerr,3.5);
        qdd[1]=clip(p[7]*(ey-v[1])+p[12]*yerr,3.5);
#ifdef MCP_M8
        qdd[0]=clip(qdd[0]+delta8[3],3.5);
        qdd[1]=clip(qdd[1]+delta8[4],3.5);
#endif
        qdd[2]=clip(kz*(p[2]-q[2])-1.6*sqrt(kz)*v[2],10.);
#ifdef MCP_O8
        o8::traction(qdd,it);
        qdd[2]=clip(qdd[2]-o8::down,10.);
#endif
#ifdef MCP_CHAIN
        if(crouch){
            // Bounded height reference with 40 ms rise, hold then 80 ms release.
            double a=clamp((it-consumed+1)/20.,0.,1.);
            double b=clamp((consumed+int(cfg[16])-it)/40.,0.,1.);
            double shift=.016*min(a*a*(3-2*a),b*b*(3-2*b));
            qdd[2]=clip(kz*(p[2]-shift-q[2])-1.6*sqrt(kz)*v[2],10.);
        }
#endif
#ifdef MCP_RECOVER
        if(lowering>0.)qdd[2]=clip(kz*(p[2]-lowering-q[2])-1.6*sqrt(kz)*v[2],10.);
#endif
        qdd[3]=clip(-p[13]*roll-1.55*sqrt(p[13])*v[3],105.);
        qdd[4]=clip(-p[13]*pitch-1.55*sqrt(p[13])*v[4],105.);
        qdd[5]=clip(15*(omega-v[5]),45.);
#ifdef MCP_R9
        r9::tick(it,m,d,r,normal,leg,cand,t,omega,lift,hold,r9choice,o8::opened,qdd);
#ifdef MCP_T9
        t9::predict_accel(it,hold,qdd);t9::body(it,omega,lift,qdd);
#endif
#endif
#ifdef MCP_ADAPT
        bool use_shear=(flags&4) && (weights[17]<=0. || t<=enabled_until);
        e[244]=double(use_shear);e[245]=enabled_until;
#endif
        double level=0;
        for(int f=0;f<4;f++){
            Leg& l=leg[f]; int g=feet[f],body=m->geom_bodyid[g];
            double *pos=feetpos[f];copy_n(d->geom_xpos+3*g,3,pos);
#ifdef MCP_Q8
            bool initial=!it&&q8::initial(f);
#else
            bool initial=!it&&(f==1||f==2);
#endif
            if(initial || (lift&&(f==cand||f==3-cand))){
                l.t0=t;l.T=initial?.097:T;l.air=true;l.hit=false;
#ifdef MCP_J4
                if(!initial&&program)l.T=chosen_T;
#ifdef MCP_Q8
                if(!initial)l.T=q8::swing(it,l.T,o8::opened);
#endif
#endif
#ifdef MCP_CHAIN
                if(!initial && compress)l.T-=.024;
#endif
#ifdef MCP_SUPPORT
                priorHit[f]=-1000;ramp[f]=0.;slip[f]=0.;
#endif
                copy_n(pos,3,l.start);
                double sv[6];mj_objectVelocity(m,d,mjOBJ_GEOM,g,sv,0);copy_n(sv+3,3,l.speed);
                double step=l.T+.5*(T+2*overlap);
#ifdef MCP_J4
                if(!initial&&program)step=l.T+.5*(chosen_T+2*chosen_O);
#endif
                double hx=(f<2?.1934:-.1934)+p[6],hy=(f%2?-1:1)*p[11];
                double h=yaw+omega*step;
                l.goal[0]=q[0]+cos(h)*hx-sin(h)*hy+step*((1-p[4])*ex+p[4]*v[0])+p[5]*(v[0]-ex);
                l.goal[1]=q[1]+sin(h)*hx+cos(h)*hy+step*((1-p[4])*ey+p[4]*v[1])+p[5]*(v[1]-ey);
#ifdef MCP_M8
                if(!initial){l.goal[0]+=delta8[5];l.goal[1]+=delta8[6];}
#endif
#ifdef MCP_P8
                if(!initial)p8::preview(it,f,l.goal,q,v,yaw,omega,l.T,chosen_T+2*chosen_O,
                              hx,hy,normal,o8::shear,o8::opened);
#endif
#ifdef MCP_Q8
                if(!initial)q8::set_goal(it,f,l.goal,q,v,yaw,omega,l.T,chosen_T+2*chosen_O,
                                      hx,hy,o8::opened);
#endif
                l.goal[2]=.021;
#ifdef MCP_R9
                if(!initial)r9::foot(it,f,l,d,omega);
#ifdef MCP_T9
                if(!initial)t9::swing(it,f,l,d,omega);
#endif
#endif
            }
            double s=l.T?(t-l.t0)/l.T:1.;
            if(l.air && s>.62 && contact[f])l.hit=true;
            if(l.air&&(s>=1.-1.e-8||l.hit)){l.air=false;}
            if(l.air)l.weight=0;
            else {
                l.weight=contact[f]?clamp(l.weight+.002/p[14],.0,1.):0.;
#ifdef MCP_SUPPORT
                // Remember prior confirmed contact, never assign a force to an airborne foot.
                if(contact[f]){
                    const int dticks=it-priorHit[f];
                    if((flags&2) && dticks>=2 && dticks<=7 && pos[2]<.0222){
                        const double retain=min(.70,ramp[f]*exp(-.16*(dticks-1)));
                        e[196+f]=max(0.,retain-l.weight);
                        l.weight=max(l.weight,retain);
                    }
                    priorHit[f]=it;ramp[f]=l.weight;
                }
#endif
                if(f==(next?1:0)||f==3-(next?1:0)){
                    if(due-t<p[14] && ready)l.weight*=clamp((due-t)/p[14],.08,1.);
                }
            }
            if(retain && age<wait+int(cfg[17]) && (f==cand||f==3-cand) && contact[f] && !l.air)
                l.weight=max(l.weight,.46);
            double pt[3];copy_n(pos,3,pt);if(!l.air)pt[2]-=.022;
            mj_jac(m,d,J[f],nullptr,pt,body);
            mj_jacDot(m,d,jd,nullptr,pt,body);
            mju_mulMatVec(V[f],J[f],v,3,18);
#ifdef MCP_SUPPORT
            // Slip estimate from relative leg kinematics and the current body-state channel.
            const double vs=hypot(V[f][0],V[f][1]);
            slip[f]*=.956;
            if(!l.air && contact[f] && normal[f]>.1*bw && streak[f]>=3)
                slip[f]=max(slip[f],clamp((vs-.075)/.32,.0,1.));
            e[200+f]=slip[f];e[204+f]=vs;
#ifdef MCP_ADAPT
            // Latch from past elapsed controller intervals only; the first new measurement
            // at this tick may affect stance damping and shear no earlier than the next tick.
            travel[f]*=exp(-.002/.04);
            if(l.air)travel[f]=0.;
            if(!l.air && contact[f] && normal[f]>.10*bw && streak[f]>=3)
                travel[f]+=.002*clamp(vs-.09,0.,.8);
            e[240+f]=travel[f];
#endif
#endif
            double rhs[3],hessian[9]{},right[3]{};
            for(int j=0;j<3;j++){
                e[88+3*f+j]=V[f][j]-v[j]; // local leg velocity incl. known angular motion
                e[100+3*f+j]=pos[j]-q[j];
            }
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
                    if(b==2&&!contact[f]){
                        double seek=max(-50.,-2400.*(pos[b]-.018));
#ifdef MCP_SUPPORT
                        // The former equilibrium is 4 mm below the nominal plane. Compare a
                        // bounded continuation only when an ungrounded toe has crossed that plane.
                        if(pos[b]<.022){
                            e[208+f]=seek;
                            if(flags&1){
                                int joint=3*f+2;
                                double slack=m->jnt_range[2*(joint+1)+1]-q[7+joint]-.012*max(v[6+joint],0.);
                                double extension=clamp((slack-.035)/.15,0.,1.);
                                double vdown=gain[10]*extension*clamp((pos[b]+.012)/.007,0.,1.);
                                double requested=-p[15]*vdown;
                                e[192+f]=requested-seek;
                                e[212+f]=extension;
                                seek=requested;
                            }
                        }
#endif
                        acc[f][b]+=seek;
                    }
#ifdef MCP_SUPPORT
#ifdef MCP_ADAPT
                    if(b<2 && use_shear && contact[f])acc[f][b]-=slip[f]*clip(gain[11]*V[f][b],24.);
#else
                    if(b<2 && (flags&4) && contact[f])acc[f][b]-=slip[f]*clip(gain[11]*V[f][b],24.);
#endif
#endif
                }
#ifdef MCP_T9
                if(b==0)t9::damp(it,f,!l.air && contact[f],V[f],acc[f]);
#endif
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
#ifdef MCP_ADAPT
        if((flags&4) && *max_element(travel,travel+4)>=weights[17])enabled_until=t+weights[18];
#endif
        mj_mulM(m,d,tau,qdd);
        for(int a=0;a<18;a++)tau[a]+=d->qfrc_bias[a]-d->qfrc_passive[a];
        double H[36]{},b[6],u[6],wgt[4];copy_n(tau,6,b);
        for(int f=0;f<4;f++)wgt[f]=leg[f].weight;
#ifdef MCP_G4
        if(!g4::logrec||sense!=3)return -1;
        g4::update(m,d,it,J,wgt,qdd,tau);
        copy_n(tau,6,b);
#endif
#ifdef MCP_RECOVER
        if(changed_weights){
            for(int f=0;f<4;f++){
                if((f==a || f==bfoot) && contact[f] && !leg[f].air)wgt[f]=max(wgt[f],.88);
                if(f==cand||f==3-cand)wgt[f]=min(wgt[f],.018);
            }
        }
#endif
#ifdef MCP_Q8
        q8::transfer(it,wgt,leg,cand,normal,lift,due-t,o8::opened);
#ifdef MCP_R9
        r9::load(it,cand,leg,normal,wgt);
#endif
#endif
        if(watch>=0){
            if(probing && pre==1)wgt[watch]=min(1.0,1.55*wgt[watch]);
            if(unload)wgt[watch]*=.38;
        }
        for(int f=0;f<4;f++){
            double w=wgt[f];
            for(int ax=0;ax<3;ax++){
                auto j=J[f]+18*ax;
                for(int a=0;a<6;a++)for(int z=0;z<6;z++)H[6*a+z]+=j[a]*j[z]*w;
            }
        }
        for(int a=0;a<6;a++)H[7*a]+=a<3?.0008:.00008;
        mju_cholFactor(H,6,1e-11);mju_cholSolve(u,H,b,6);
        for(int f=0;f<4;f++){
            for(int ax=0;ax<3;ax++)force[f][ax]=wgt[f]*mju_dot(u,J[f]+18*ax,6);
            double *fr=force[f];
            fr[2]=clamp(fr[2],0.,180.);
            if(f==watch && unload)fr[2]=min(fr[2],.29*bw);
            if(probing && pre==2 && (f==watch || f==3-watch) && wgt[f]>0.){
                const double test=(f==watch?1.:-1.)*.042*bw;
                fr[0]+=test*cos(yaw);fr[1]+=test*sin(yaw);
            }
            double lim=(ease && f==watch)?.072:p[16];
#ifdef MCP_J4
            lim=joint4::grip(program,lim);
#endif
#ifdef MCP_SUPPORT
            double norm=hypot(fr[0],fr[1]);
#ifdef MCP_ADAPT
            if(use_shear)lim=min(lim,p[16]-(p[16]-gain[12])*slip[f]);
#else
            if(flags&4)lim=min(lim,p[16]-(p[16]-gain[12])*slip[f]);
#endif
#ifdef MCP_T9
            lim=t9::cone(it,f,lim);
#endif
            e[216+f]=max(0.,norm-lim*fr[2]);
            e[220+f]=lim;
#endif
            double ratio=min(1.,lim*fr[2]/max(hypot(fr[0],fr[1]),1e-10));
            fr[0]*=ratio;fr[1]*=ratio;prevF[f]=fr[2];
            for(int ax=0;ax<3;ax++)for(int a=0;a<18;a++)tau[a]-=J[f][18*ax+a]*fr[ax];
        }
#ifdef MCP_CHAIN
        if(probing && pre && !closed
#ifdef MCP_J8
           && (!j8::short_pulse || age==0)
#endif
          ){
            double request[164]{};
#ifdef MCP_U5
            // The normal component is the same for active and normal-only trials.
            SupportProbe::inject(pre==7?3:pre,watch,bw,p,m,q,v,feetpos,J,contact,force,tau,request);
            if(pre==7 && request[163]>0. && watch>=0 && watch<2){
                int donor=2+watch;
                if(!c5::apply(m,d,p,it,wgt,watch,donor,.0288*bw,feetpos,J,e+220,force,tau))return -1;
            }
#else
            SupportProbe::inject(pre,watch,bw,p,m,q,v,feetpos,J,contact,force,tau,request);
#endif
            e[254]=request[161];e[255]=request[163];
        }
#endif
#ifdef MCP_U5
        if(program%2){
            int first=watch;
            if(closed){
                double d0=min(force[0][2],force[3][2]),d1=min(force[1][2],force[2][2]);
                first=d0>=d1?0:1;
            }
            if(first<0||first>1||!c5::apply(m,d,p,it,wgt,first,3-first,0.,feetpos,J,e+220,force,tau))return -1;
        }
#endif
#ifdef MCP_PROBE
        for(int i=0;i<4;i++)copy_n(force[i],3,e+136+3*i);
        if(probing)SupportProbe::inject(pre,watch,bw,p,m,q,v,feetpos,J,contact,force,tau,e);
#endif
#ifdef MCP_L4
#ifdef MCP_T9
        if(!latency4::audit||hold>2||sense!=3||(hold==2&&latency4::mode!=0))return -1;
#else
        if(!latency4::audit||hold>1||sense!=3)return -1;
#endif
        latency4::Compensation correction4;
        if(it)correction4.forecast(hold,it,m,d,e-256,queue[(it-1)%32],last,qdd);
#endif
#ifdef MCP_G4
        copy_n(tau,6,g4::logrec+it*32+24);
#endif
        int sat=0;
        for(int a=0;a<12;a++){
            double vel=v[6+a],pos=q[7+a],motor=p[10]*tanh(vel*5)*m->dof_frictionloss[6+a];
            double need=tau[6+a]+motor;
#ifdef MCP_L4
            latency4::audit[60*it+a]=need;
            need+=correction4.correction[a];
#endif
            double lo=max(m->actuator_forcerange[2*a],60*(m->actuator_ctrlrange[2*a]+1e-6-pos)-5*vel);
            double hi=min(m->actuator_forcerange[2*a+1],60*(m->actuator_ctrlrange[2*a+1]-1e-6-pos)-5*vel);
#ifdef MCP_JOINT
            if(!isfinite(need)||lo>hi)return 3;
#else
            if(!isfinite(need)||lo>hi){*reason=3;return it;}
#endif
            double use=clamp(need,lo,hi);
            sat+=abs(use-need)>1e-7;
            double input=pos+(use+5*vel)/60;
            if(!isfinite(input)||input<m->actuator_ctrlrange[2*a]||input>m->actuator_ctrlrange[2*a+1]){
#ifdef MCP_JOINT
                return 4;
#else
                *reason=4;return it;
#endif
            }
#ifdef MCP_JOINT
            if(preview){
                out[37+a]=input;out[49+a]=use;out[61+a]=need;
                continue;
            }
#endif
            queue[it%32][a]=input;
            world->ctrl[a]=it>=hold?queue[(it-hold)%32][a]:last[a];
#if defined(MCP_SURFACE_RATE) && !defined(MCP_TRANSPORT)
            // Open-loop diagnostic only. The recorded target sequence is supplied in full.
            if(cfg[20]==1.)world->ctrl[a]=cfg[21+12*it+a];
#endif
            last[a]=world->ctrl[a];
            e[60]=max(e[60],abs(input-last[a]));
            out[37+a]=last[a];out[49+a]=use;out[61+a]=need;
            cmdmargin=min(cmdmargin,min(input-m->actuator_ctrlrange[2*a],m->actuator_ctrlrange[2*a+1]-input));
        }
#ifdef MCP_JOINT
        if(preview){
            actor.feedback(action,m,q,v,leg,contact,J,force,tau,out,extra+256*(it-1),watch,bw);
            return 0;
        }
#endif
        d=world;
        out[73]=sat;out[74]=lift;out[75]=level;
        for(int f=0;f<4;f++){
            out[76+f]=leg[f].air;out[80+f]=contact[f];out[84+f]=leg[f].weight;
            for(int i=0;i<3;i++)out[88+3*f+i]=force[f][i];
            for(int i=0;i<3;i++)out[100+3*f+i]=feetpos[f][i];
        }
        out[112]=xerr;out[113]=yerr;out[114]=yawerr;out[115]=omega;
#ifdef MCP_JOINT
        return 0;
        };
        if(choose){
            if(int(actor.cfg[4])!=0){
                Leg saved[4];int a[4],b[4];double prev[4];
                copy_n(leg,4,saved);copy_n(streak,4,a);copy_n(bearing,4,b);copy_n(prevF,4,prev);
                const int last_next=next;const double plan_due=due;const bool locked=closed;
                for(int j=0;j<6;j++){
                    int invalid=solve(j,true);
                    if(invalid){actor.score[j]=1.e5;actor.metric[j][0]=1.e5;}
                    copy_n(saved,4,leg);copy_n(a,4,streak);copy_n(b,4,bearing);copy_n(prev,4,prevF);
                    next=last_next;due=plan_due;closed=locked;
                }
            }
            post=actor.rank();
            actor.elapsed_second=elapsed();
            if(actor.elapsed_second>actor.cfg[5]){
                actor.missed_second=true;post=0;consumed=-1;
            }
            actor.chosen=post;
        }
        int action=(decision>=0 && consumed>=0 && it<decision+int(cfg[16]))?post:0;
        const int failure=solve(action,false);
        if(failure){*reason=failure;return it;}
        actor.record(e);
#endif
        out[116]=chrono::duration<double,micro>(Clock::now()-begin).count();
#ifdef MCP_O8
        o8::stamp(it,3,out[116]);
#ifdef MCP_T9
        m=plantModel;
#endif
#endif
        xref+=.002*(r[0]*cos(r[1]));yref+=.002*(r[0]*sin(r[1]));
#ifdef MCP_R9
        if(r9_world::onset>=0&&event>=0&&it==event+r9_world::onset)r9_world::apply(patch,cfg,true);
#endif
        for(int sub=0;sub<10;sub++){
            patch.locate();
#ifdef MCP_INERTIAL
#ifdef MCP_RATE
            if(sub==10-bridge.width())bridge.encoder(d->qpos+7,d->qvel+6);
#else
#ifdef MCP_H4
            if(!h4::mode)
#endif
            if(sub==9)bridge.encoder(d->qpos+7,d->qvel+6);
#endif
#endif
            mj_step(m,d);
            patch.observe(e);
#ifdef MCP_INERTIAL
#ifdef MCP_H4
            if(!h4::mode)
#endif
            bridge.acceleration(d->sensordata+72,d->sensordata+81,d->sensordata+75,sub);
            // Truth is logged only for independent scoring. It never enters RobotSensors.
            for(int ci=0;ci<d->ncon;ci++){
                auto &cc=d->contact[ci];
                int g=max(cc.geom1,cc.geom2);
                if(min(cc.geom1,cc.geom2)!=0)continue;
                for(int f=0;f<4;f++)if(g==feet[f]){
                    double w[6];mj_contactForce(m,d,ci,w);
                    e[128+sub*4+f]+=w[0];
                }
            }
#endif
#ifdef MCP_D6
            if(!d6::sample(m,d,it))return -1;
#endif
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
#ifdef MCP_LATCH
                seen[f]=it;
#endif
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
#ifdef MCP_D4
            if(nonfoot||d->qpos[2]<.12||abs(atan2(rot[7],rot[8]))>1.2||abs(rot[6])>sin(1.2)||actmargin<0)
                d4::stop(m,d,rot,sub,feet,patch.id,patch.offset,patch.x0,patch.x1);
#endif
            if(nonfoot||d->qpos[2]<.12||abs(atan2(rot[7],rot[8]))>1.2||abs(rot[6])>sin(1.2)){*reason=1;return it+1;}
            if(actmargin<0){*reason=2;return it+1;}
            if(abs(d->time-tstart-(it*10+sub+1)*.0002)>1.e-7){*reason=5;return it+1;}
        }
    }
    return n;
}
