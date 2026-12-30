// Causal inertial/kinematic/force observer. No simulation contact or free translation enters it.
// Geometry, generalized inertia and bias are computed on a private, contact-disabled model.
#pragma once
#ifdef MCP_H5
#include "h5_split.hpp"
#endif
#ifdef MCP_K7
#include "k7_pair.hpp"
#endif
struct RobotSensors {
#ifdef MCP_H5
    h5::Split split;
#endif
    unique_ptr<mjModel,decltype(&mj_deleteModel)> model;
    unique_ptr<mjData,decltype(&mj_deleteData)> data;
    double velocity[3]{},height=.29,xy[2]{},dv[3]{},priorLever[3]{};
    double priorVel[18]{},priorJoint[12]{},previous[4]{};
    double buffer[32][12]{},qlast[12]{},vlast[12]{},wlast[3]{},rlast[3]{},lastdv[3]{};
    double smoothed[4]{};
    int stance[4]{},samples=0;
    const double *options;
#ifdef MCP_RATE
    int width() const{return options[7]>.5 ? int(options[17]):10;}
    void sample_tail(const double* gyro,const double*quat,const double*a,int sub){
        int n=int(options[5]),start=10-width();
        if(sub==start){
            copy_n(gyro,3,wlast);
            double r[3];mju_cross(r,gyro,model->site_pos);
            mju_rotVecQuat(rlast,r,quat);
            fill_n(lastdv,3,0.);
        }
        if(sub>=start && sub%n==0)for(int j=0;j<3;j++)
            lastdv[j]+=n*.0002*(a[j]+model->opt.gravity[j]);
    }
#endif
    RobotSensors(const mjModel*m,const double *p):
       model(mj_copyModel(nullptr,m),mj_deleteModel),data(mj_makeData(model.get()),mj_deleteData),options(p) {
        model->opt.disableflags|=mjDSBL_CONTACT;
    }
    void encoder(const double*q,const double*v){
        copy_n(q,12,qlast);copy_n(v,12,vlast);
    }
    void acceleration(const double *acc,const double*quat,const double *gyro,int sub){
        // Delta-v aggregation during one control interval. The model does not receive qacc.
        int n=int(options[5]);
        if(sub%n!=0 && sub!=9)return;
        double body[3],inertial[3];
        for(int j=0;j<3;j++){
            body[j]=acc[j]+options[6]*(j==2?.5:(j==0?1.:-1.));
        }
        mju_rotVecQuat(inertial,body,quat);
#ifdef MCP_RATE
        sample_tail(gyro,quat,inertial,sub);
#else
        if(sub==9){
            copy_n(gyro,3,wlast);
            double a[3];mju_cross(a,gyro,model->site_pos);
            mju_rotVecQuat(rlast,a,quat);
            for(int j=0;j<3;j++)lastdv[j]=.0002*(inertial[j]+model->opt.gravity[j]);
        }
#endif
        if(sub%n!=0)return;
        for(int j=0;j<3;j++)dv[j]+=n*.0002*(inertial[j]+model->opt.gravity[j]);
        samples+=n;
    }
    bool measure(int t,const double*joint,const double*speed,const double*quat,const double*gyro,
                 const double*previous_command,int lag,double*e){
        auto m=model.get();auto d=data.get();
        if(t && samples!=10)return false;
        const double dt=.002;
        double lever[3],tmp[3];
        mju_cross(tmp,gyro,m->site_pos);
        mju_rotVecQuat(lever,tmp,quat);
        double da[18]{};
        if(t){
            for(int j=0;j<3;j++){
                double delta=dv[j]-(lever[j]-priorLever[j]);
                velocity[j]+=delta;
                da[j]=delta/dt;
            }
            height+=dt*velocity[2];
        }
        for(int j=0;j<3;j++){
            priorLever[j]=lever[j];dv[j]=0;
        }
        samples=0;
        d->qpos[0]=d->qpos[1]=d->qpos[2]=0;
        copy_n(quat,4,d->qpos+3);copy_n(joint,12,d->qpos+7);
        fill_n(d->qvel,3,0.);copy_n(gyro,3,d->qvel+3);copy_n(speed,12,d->qvel+6);
        mj_fwdPosition(m,d);mj_fwdVelocity(m,d);
        if(t)for(int j=3;j<18;j++)da[j]=(d->qvel[j]-priorVel[j])/dt;
        const bool fast=options[7]>0.5;
        if(fast && t){
#ifdef MCP_RATE
            const double interval=.0002*width();
#else
            const double interval=.0002;
#endif
            for(int j=0;j<3;j++){
                da[j]=(lastdv[j]-(lever[j]-rlast[j]))/interval;
                da[3+j]=(gyro[j]-wlast[j])/interval;
            }
            for(int j=0;j<12;j++)da[6+j]=(speed[j]-vlast[j])/interval;
        }
        double inv[18];mj_mulM(m,d,inv,da);
#ifdef MCP_H4
        if(!h4::estimate(t,m,d,priorJoint,priorVel,previous_command,options,da,inv,velocity,height))return false;
#ifdef MCP_H5
        if(!split.update(t,m,d,da,inv,velocity,height))return false;
#endif
#endif
        double feetVel[4][3]{},height_from_leg[4],force[4]{},conf[4]{},ferr=0;
        const double bw=m->body_subtreemass[1]*9.81;
        for(int f=0;f<4;f++){
            const int g=feet[f];double pt[3],J[54],b[3],A[9]{},r[3]{},contact[3]{};
            copy_n(d->geom_xpos+3*g,3,pt);pt[2]-=.022;
            height_from_leg[f]=-pt[2];
            mj_jac(m,d,J,nullptr,pt,m->geom_bodyid[g]);
            mju_mulMatVec(feetVel[f],J,d->qvel,3,18);
            // Use the observed endpoint velocities and the last drive command only.
            for(int j=0;j<3;j++){
                int a=3*f+j,u=6+a;
                double q=fast?qlast[a]:.55*priorJoint[a]+.45*joint[a];
                double v=fast?vlast[a]:.55*priorVel[u]+.45*speed[a];
                double motor=clamp(60*(previous_command[a]-q)-5*v,m->actuator_forcerange[2*a],m->actuator_forcerange[2*a+1]);
                b[j]=inv[u]+d->qfrc_bias[u]-d->qfrc_passive[u]-motor+m->dof_frictionloss[u]*tanh(10*v);
            }
            // J_leg^T f = generalized residual. Ridge units are squared metres.
            for(int a=0;a<3;a++){
                for(int j=0;j<3;j++){
                    double v=J[18*a+6+3*f+j];
                    r[a]+=v*b[j];
                    for(int k=0;k<3;k++)A[3*a+k]+=v*J[18*k+6+3*f+j];
                }
                A[4*a]+=.00002;
            }
            mju_cholFactor(A,3,1.e-12);mju_cholSolve(contact,A,r,3);
            // Fixed phase of the handover is known: FR/RL start in swing.
#ifdef MCP_Q8
            bool supporting=!q8::initial(f);
#else
            bool supporting=(f==0||f==3);
#endif
            double raw=t?clamp(contact[2],0.,3.*bw):(supporting?.5*bw:0.);
            if(!t)smoothed[f]=raw;
            smoothed[f]+=(1.-options[8])*(raw-smoothed[f]);
            force[f]=max(0.,smoothed[f]+(t>2?options[2]:0.)*clamp(raw-previous[f],-60.,60.));
            previous[f]=raw;
            e[119+f]=raw;
            e[168+3*f]=contact[0];e[169+3*f]=contact[1];e[170+3*f]=contact[2];
            stance[f]=raw>.10*bw?stance[f]+1:0;
            const double speed_xy=hypot(velocity[0]+feetVel[f][0],velocity[1]+feetVel[f][1]);
            const double speed_z=abs(velocity[2]+feetVel[f][2]);
            conf[f]=!t?(supporting?1.:0.):(stance[f]>=3?
                min(raw/(.40*bw),1.)/(1+pow(speed_xy/.12,4)+pow(speed_z/.10,4)):0.);
            ferr+=raw;
        }
        double sum=0,target[3]{},z=0.;
        for(int f=0;f<4;f++){
            sum+=conf[f];z+=conf[f]*height_from_leg[f];
            for(int j=0;j<3;j++)target[j]-=conf[f]*feetVel[f][j];
        }
        const double availability=min(1.,sum/.90);
#ifdef MCP_K7
        double pre_correction[3];
        copy_n(velocity,3,pre_correction);
#endif
        if(sum>1.e-12){
            for(int j=0;j<3;j++){
                double prior=velocity[j],err=target[j]/sum-prior;
                velocity[j]+=t?options[0]*availability*clamp(err,-.14,.14):err;
            }
            double gap=z/sum-height;
            height+=t?options[1]*availability*clamp(gap,-.014,.014):gap;
        }
        if(t){
#ifdef MCP_K7
            if(!k7::correct(t,m,d,pre_correction,velocity,e+119,stance,feetVel,bw,
                            sum>1.e-12?availability:0.,options[0]))return false;
#endif
            xy[0]+=dt*velocity[0];xy[1]+=dt*velocity[1];
        }
        double *packet=buffer[t%32];
        copy_n(velocity,3,packet);packet[3]=height;copy_n(force,4,packet+4);
        packet[8]=xy[0];packet[9]=xy[1];
        copy_n(buffer[max(0,t-lag)%32],10,e);
        e[10]=max(0,t-lag);e[11]=availability;
        e[123]=ferr;e[124]=da[0];e[125]=da[1];e[126]=da[2];e[127]=sum;
        copy_n(d->qvel,18,priorVel);copy_n(joint,12,priorJoint);
        return true;
    }
};
