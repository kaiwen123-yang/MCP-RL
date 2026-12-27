// Independent, read-only foot/plane work and distance audit after each plant substep.
// No access from control code or the state estimator.
#pragma once
namespace d6 {
constexpr int n=22;
static thread_local double* out=nullptr;
extern "C" void d6_set(double*y){out=y;}
static bool sample(mjModel*m,mjData*d,int it){
    if(!out)return false;
    bool seen[4]{};
    for(int i=0;i<d->ncon;i++){
        const auto&c=d->contact[i];
        if(c.geom1!=0 && c.geom2!=0)continue;
        const int g=max(c.geom1,c.geom2);
        int f=0;while(f<4&&feet[f]!=g)f++;
        if(f==4)continue;
        if(seen[f])return false;
        seen[f]=true;
        double r[3],speed[6],delta[3],force[6],F[3]{};
        mj_objectVelocity(m,d,mjOBJ_GEOM,g,speed,0);
        for(int j=0;j<3;j++)r[j]=c.pos[j]-d->geom_xpos[3*g+j];
        mju_cross(delta,speed,r);
        double vx=speed[3]+delta[0],vy=speed[4]+delta[1];
        const double v=hypot(vx,vy);
        const double approx=hypot(speed[3]-.022*speed[1],speed[4]+.022*speed[0]);
        mj_contactForce(m,d,i,force);
        for(int j=0;j<3;j++)for(int h=0;h<3;h++)
            F[j]+=c.frame[3*h+j]*force[h]*(c.geom1==0?1.:-1.);
        double shear=hypot(F[0],F[1]),N=F[2],power=vx*F[0]+vy*F[1];
        const double dt=m->opt.timestep,mu=c.friction[0];
        if(abs(N-force[0])>1.e-7||N< -1.e-7||abs(c.frame[0])+abs(c.frame[1])>1.e-7)return false;
        double*a=out+n*(4*it+f);
        a[0]+=dt;a[1]+=dt*N;a[2]+=dt*approx;a[3]+=dt*v;
        a[4]+=dt*hypot(speed[3],speed[4]);
        if(N>1.e-6)a[5]+=dt*v;
        if(N>=5.)a[6]+=dt*v;
        if(N>=15.)a[7]+=dt*v;
        if(N>=30.)a[8]+=dt*v;
        a[9]+=dt*F[0];a[10]+=dt*F[1];a[11]+=dt*shear;
        a[12]+=dt*max(0.,-power);a[13]+=dt*max(0.,power);
        a[14]+=dt*shear*v;
        if(N>=15.){
            if(shear>=.9*mu*N)a[15]+=dt;
            a[16]+=dt;a[19]+=dt*approx;
        }
        a[17]+=dt*mu*N;a[18]+=dt*N*v;
        a[20]=max(a[20],abs(approx-v));
        a[21]=max(a[21],shear-mu*N);
    }
    return true;
}
}
