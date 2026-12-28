// Physical world extension for P14-O. Each evaluation owns one MuJoCo model
// and one serial simulation process. Material is never passed to the controller.
#pragma once
#include <array>
#include <memory>
#include <numeric>
#include <mutex>
#include <vector>
#include <stdexcept>
namespace support_world {
#ifdef MCP_T5
constexpr int cols=200, width=80;
#include "t5_grid.hpp"
#elif defined(MCP_EXTENT)
constexpr int cols=704, width=128;
#else
constexpr int cols=64, width=20;
#endif
struct Patch;
static thread_local Patch* active=nullptr;
static std::mutex run_lock;
static mjfCollision stock=nullptr;
#ifdef MCP_CALF
#include "d5_setup.hpp"
#endif
static int collide(const mjModel*,const mjData*,mjContact*,int,int,mjtNum);

#ifdef MCP_T4
static thread_local double*t4_trace=nullptr;
static thread_local double t4_origin=0.;
static thread_local int t4_mode=0;
extern "C" void t4_set(double*t,int mode){t4_trace=t;t4_mode=mode;}
#endif
struct Patch {
    mjModel*m;
    mjData*plant;
    double x0,x1,mu,capacity,maxsink,compliance,dy;
    int id[4]{-1,-1,-1,-1};
    double original_mu[4]{},offset[cols*width]{},maxerr=0,work=0,peak=0;
    int original_priority[4]{},visited=0;
    bool enabled;
#ifdef MCP_WALKWAY
    #include "w2_coating.hpp"
#endif
#ifdef MCP_SURFACE_RATE
    #ifdef MCP_POLISH
    #include "v5_boundary.hpp"
    #else
    #include "v2_boundary.hpp"
    #endif
#endif
#ifdef MCP_T4
    #include "t4_history.hpp"
#endif
    Patch(mjModel* model,mjData*d,const double*p):m(model),plant(d),x0(p[0]),x1(p[1]),
        mu(p[2]),capacity(p[3]),maxsink(p[4]),compliance(p[5]),dy(p[6]),enabled(x1>x0) {
#ifdef MCP_POLISH
#ifdef MCP_WALKWAY
        walkway(p+21);
#endif
        default_tolerance=m->opt.tolerance;default_ls_tolerance=m->opt.ls_tolerance;
#endif
        for(int f=0;f<4;f++){
            original_mu[f]=m->geom_friction[3*feet[f]];
            original_priority[f]=m->geom_priority[feet[f]];
        }
#ifdef MCP_T4
        t4_origin=d->time;
#endif
        if(enabled){
            active=this;
#ifdef MCP_CALF
            origin_time=d->time;
            box_stock=mjCOLLISIONFUNC[mjGEOM_PLANE][mjGEOM_BOX];
            mjCOLLISIONFUNC[mjGEOM_PLANE][mjGEOM_BOX]=deformed_box;
#endif
#ifdef MCP_SURFACE_RATE
#ifdef MCP_TRANSPORT
            variant=2;
#else
            variant=int(p[19]);
#endif
            if(variant){previous=mjcb_control;mjcb_control=relative;}
#endif
            stock=mjCOLLISIONFUNC[mjGEOM_PLANE][mjGEOM_SPHERE];
            mjCOLLISIONFUNC[mjGEOM_PLANE][mjGEOM_SPHERE]=collide;
        }
    }
    ~Patch(){
#ifdef MCP_POLISH
        restore_precision();
#endif
        for(int f=0;f<4;f++){
            m->geom_friction[3*feet[f]]=original_mu[f];
            m->geom_priority[feet[f]]=original_priority[f];
        }
        if(enabled){
            mjCOLLISIONFUNC[mjGEOM_PLANE][mjGEOM_SPHERE]=stock;
#ifdef MCP_SURFACE_RATE
            if(variant)mjcb_control=previous;
#endif
#ifdef MCP_CALF
            mjCOLLISIONFUNC[mjGEOM_PLANE][mjGEOM_BOX]=box_stock;
#endif
            active=nullptr;
        }
    }
    // A cell is identified at approach and held while the foot remains low.
    // No height impulses from changing cells during a slide. X/Y locations
    // are plant coordinates, not observations. Subsequent visits retain sink.
    void locate(){
#ifdef MCP_POLISH
        restore_precision();
#endif
        if(!enabled)return;
        for(int f=0;f<4;f++){
            int g=feet[f];
            const double *q=plant->geom_xpos+3*g;
#ifdef MCP_T4
            if(q[2]>.034&&id[f]>=0)release_foot(f);
#endif
            if(q[2]>.034)id[f]=-1;
            if(id[f]<0 && q[0]>=x0 && q[0]<x1 && q[2]<=.034 && q[2]>.022001 &&
                    (dy==0 || dy*q[1]>0)){
#ifdef MCP_T5
                int raw_i,raw_j;
                bin(q[0]-x0,q[1],raw_i,raw_j);
                d4::tag_cell(raw_i,raw_j-(width-20)/2,cols,width,f,plant->time);
                const int i=clamp(raw_i,0,cols-1),j=clamp(raw_j,0,width-1);
#else
                const int i=clamp(int((q[0]-x0)/.12),0,cols-1);
                const int j=clamp(int(floor((q[1]+1.2)/.12))+(width-20)/2,0,width-1);
#ifdef MCP_D4
                if(maxsink>0.)d4::tag_cell(int((q[0]-x0)/.12),int(floor((q[1]+1.2)/.12)),cols,width,f,plant->time);
#endif
#endif
                id[f]=i*width+j;
#ifdef MCP_T4
                if(t4_trace && maxsink>0.)book(f,q);
#endif
            }
#ifdef MCP_WALKWAY
            position_friction(f,q);
#else
            m->geom_priority[g]=id[f]>=0?1:original_priority[f];
            m->geom_friction[3*g]=id[f]>=0?mu:original_mu[f];
#endif
        }
    }
    double depth(int f)const{return id[f]<0?0:offset[id[f]];}
    void observe(double*e){
        if(!enabled)return;
        double F[4]{};
        for(int c=0;c<plant->ncon;c++){
            auto& con=plant->contact[c];
            if(con.geom1!=0 && con.geom2!=0)continue;
            int g=max(con.geom1,con.geom2);
            for(int f=0;f<4;f++)if(g==feet[f]&&(id[f]>=0
#ifdef MCP_J8
                || weight[f]>0.
#endif
                )){
                double v[6];mj_contactForce(m,plant,c,v);
                F[f]+=v[0]; visited++;
#ifdef MCP_WALKWAY
                const double cone_mu=effective[f];
                record_contact(f,v[0],hypot(v[1],v[2]));
#else
                const double cone_mu=mu;
#endif
                maxerr=max(maxerr,abs(con.friction[0]-cone_mu));
                e[40+f]+=m->opt.timestep*v[0];
                e[44+f]+=m->opt.timestep*hypot(v[1],v[2]);
                e[48+f]=max(e[48+f],v[0]);
                e[52+f]+=1;
#ifdef MCP_PROBE
                // ground is geom 0. Measure the force on the foot in world coordinates.
                for(int j=0;j<2;j++){
                    const double shear=con.frame[3+j]*v[1]+con.frame[6+j]*v[2];
                    e[128+2*f+j]+=m->opt.timestep*(con.geom1==0?1.:-1.)*shear;
                }
#endif
                e[56]=max(e[56],max(0.,hypot(v[1],v[2])-cone_mu*v[0]));
            }
        }
#ifdef MCP_WALKWAY
        drain_film(F);
#endif
#ifdef MCP_SURFACE_RATE
#ifdef MCP_TRANSPORT
        double*stats=e+210; // Online proposal and feedback telemetry occupies indices 128..203.
#else
        double*stats=e+180;
#endif
        for(int f=0;f<4;f++)if(id[f]>=0)stats[f]+=rate[f]*m->opt.timestep;
#endif
        for(int f=0;f<4;f++)if(id[f]>=0){
            double total=0;
            bool first=true;
            for(int j=0;j<4;j++) if(id[f]==id[j]){
                total+=F[j];
                if(j<f)first=false;
            }
            if(first){
                // Synthetic one-sided yielding, fixed backlash-free stop at maxsink.
                // Overload is permitted: capacity is a yield onset, not a hard force cap.
                double &h=offset[id[f]];
#ifdef MCP_WALKWAY
                const double onset=capacity+hardening*h;
#else
                const double onset=capacity;
#endif
                double dh=min(maxsink-h,m->opt.timestep*min(.36,max(0.,total-onset)*compliance));
#ifdef MCP_SURFACE_RATE
                if(variant==2){
                    double v=0.;
                    for(int j=0;j<4;j++)if(id[j]==id[f])v=max(v,rate[j]);
                    postError=max(postError,abs(v-dh/m->opt.timestep));
                    dh=min(maxsink-h,v*m->opt.timestep);
                }
                last[id[f]]=dh/m->opt.timestep;
#endif
#ifdef MCP_T4
                if(t4_trace && maxsink>0.)for(int z=0;z<4;z++)if(id[z]==id[f])history_load(z,F[z],dh,F);
#endif
                h+=dh;work+=dh*total;peak=max(peak,h);
            }
            e[36+f]=depth(f);
        }
#ifdef MCP_SURFACE_RATE
        stats[4]=worst;stats[5]=probes;stats[6]=invalid;stats[7]=scalePeak;
        stats[8]=postError;stats[9]=stepsWithRate;
#ifdef MCP_POLISH
        stats[10]=extra_sweeps;
#endif
#endif
        e[57]=peak;e[58]=work;e[59]=maxerr;
    }
};
static int collide(const mjModel*m,const mjData*d,mjContact*c,int a,int b,mjtNum margin){
    int n=stock(m,d,c,a,b,margin);
    if(!n||!active||active->plant!=d||a!=0)return n;
    for(int f=0;f<4;f++) if(b==feet[f]){
        double h=active->depth(f);
        if(h>0){
            if(c->dist+h>=margin)return 0;
            c->dist+=h;
            c->pos[2]-=.5*h;
        }
    }
    return n;
}
#ifdef MCP_CALF
#include "d5_contact.hpp"
#endif
} // namespace support_world

// Optional observer. No information about patch location, friction, capacity,
// base velocity, global translation or contact is accepted by this interface.
struct LearnedObserver{
    double features[9][42]{};
    double predicted[32][8]{};
    double xy[2]{};
    const double* params;
    LearnedObserver(const double* weights):params(weights){}
    void infer(int t,const double*joint,const double*speed,const double*quat,const double*gyro,
               const double*previous){
        auto x=features[t%9];
        copy_n(joint,12,x);copy_n(speed,12,x+12);copy_n(gyro,3,x+24);
        double R[9];mju_quat2Mat(R,quat);
        copy_n(R+6,3,x+27);copy_n(t?previous:joint,12,x+30);
        int n=int(params[0]),lag[4]={0,1,3,8};
        auto ix=params+1;auto center=ix+n;auto spread=center+n;
        auto mu=spread+n;auto scale=mu+8;auto w=scale+8;
        double z[168],h[96],b[64];
        for(int k=0;k<n;k++){
            int f=int(ix[k]);int a=max(0,t-lag[f/42]);
            z[k]=(features[a%9][f%42]-center[k])/spread[k];
        }
        auto layer=[&](const double*x,int d,double*y,int m,bool relu){
            const double *bias=w+d*m;
            for(int i=0;i<m;i++){
                double v=bias[i]+mju_dot(w+i*d,x,d);
                y[i]=relu?max(0.,v):v;
            }
            w=bias+m;
        };
        layer(z,n,h,96,true); layer(h,96,b,64,true);
        auto y=predicted[t%32];
        layer(b,64,y,8,false);
        for(int j=0;j<8;j++)y[j]=y[j]*scale[j]+mu[j];
    }
    void estimate(int t,int lag,double yaw,double*e){
        const double* y=predicted[max(0,t-lag)%32];
        e[0]=cos(yaw)*y[0]-sin(yaw)*y[1];
        e[1]=sin(yaw)*y[0]+cos(yaw)*y[1];
        e[2]=y[2];e[3]=y[3];
        for(int j=0;j<4;j++)e[4+j]=max(0.,149.17486248*y[4+j]);
        e[8]=xy[0];e[9]=xy[1];
        xy[0]+=.002*e[0];xy[1]+=.002*e[1];
    }
};
