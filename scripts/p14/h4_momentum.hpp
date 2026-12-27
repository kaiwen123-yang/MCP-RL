// H4: use a single pre-command inertial packet at each 2 ms endpoint.
// The momentum reconstruction operates only on the contact-disabled sensor model.
#pragma once
namespace h4 {
static thread_local int mode=0;
static thread_local double* trace=nullptr;
extern "C" void h4_set(int v,double*out){mode=v;trace=out;}

static bool feed(int t,const mjModel*m,const double*opt,const double*a,const double*q,double*dv,int&samples){
    if(!trace || mode<0 || mode>3 || opt[7]>.5 || opt[6]!=0.)return false;
    double*y=trace+32*t;
    y[29]=mode;
    y[28]=mode?1.:(t?10/int(opt[5]):0.);
    double r[3];mju_rotVecQuat(r,a,q);
    for(int j=0;j<3;j++)y[j]=r[j]+m->opt.gravity[j];
    if(!mode || !t)return true;
    if(samples!=0)return false;
    for(int j=0;j<3;j++)dv[j]=.002*y[j];
    samples=10;  // 10 physics intervals represented, one measured sample
    return true;
}

static bool estimate(int t,const mjModel*m,mjData*d,const double*prevQ,const double*prevV,
                     const double*ctrl,const double*opt,double*da,double*inv,double*v,double&height){
    if(!t)return true;
    double*log=trace+32*t;
    copy_n(da,3,log+3);copy_n(da,3,log+9);
    if(mode<2)return true;
    if(!(m->opt.disableflags & mjDSBL_CONTACT))return false;
    double mass[3][18]{},A[9]{},rhs[3]{};
    for(int i=0;i<3;i++){
        double unit[18]{};unit[i]=1.;mj_mulM(m,d,mass[i],unit);
        rhs[i]=-(inv[i]+d->qfrc_bias[i]-d->qfrc_passive[i]);
        for(int j=0;j<3;j++)A[3*j+i]=mass[i][j];
    }
    log[27]=A[0];
    for(int f=0;f<4;f++){
        int g=feet[f];
        double J[54],pt[3],G[9]{},b[3]{},L[3][3]{};
        copy_n(d->geom_xpos+3*g,3,pt);pt[2]-=.022;
        mj_jac(m,d,J,nullptr,pt,m->geom_bodyid[g]);
        for(int j=0;j<3;j++){
            const int a=3*f+j,u=6+a;
            const double position=.55*prevQ[a]+.45*d->qpos[7+a];
            const double speed=.55*prevV[u]+.45*d->qvel[u];
            const double motor=clamp(60.*(ctrl[a]-position)-5.*speed,
                        m->actuator_forcerange[2*a],m->actuator_forcerange[2*a+1]);
            const double joint=inv[u]+d->qfrc_bias[u]-d->qfrc_passive[u]-motor+
                               m->dof_frictionloss[u]*tanh(10.*speed);
            for(int row=0;row<3;row++){
                double x=J[18*row+u];
                b[row]+=x*joint;
                for(int h=0;h<3;h++){
                    G[3*row+h]+=x*J[18*h+u];
                    L[h][row]+=x*mass[h][u];
                }
            }
        }
        for(int j=0;j<3;j++)G[4*j]+=.00002;
        if(mju_cholFactor(G,3,1.e-12)!=3)return false;
        double val[3];mju_cholSolve(val,G,b,3);
        for(int i=0;i<3;i++)rhs[i]+=val[i];
        for(int j=0;j<3;j++){
            mju_cholSolve(val,G,L[j],3);
            for(int i=0;i<3;i++)A[3*i+j]-=val[i];
        }
    }
    copy_n(A,9,log+12);copy_n(rhs,3,log+21);
    // Solve for the change in interval-average base acceleration.
    double R[9]{},b[3]{},delta[3];
    for(int j=0;j<3;j++){
        for(int i=0;i<3;i++){
            b[j]+=A[3*i+j]*rhs[i];
            for(int h=0;h<3;h++)R[3*j+h]+=A[3*i+j]*A[3*i+h];
        }
        R[4*j]+=1.e-8;
    }
    if(mju_cholFactor(R,3,1.e-12)!=3)return false;
    mju_cholSolve(delta,R,b,3);
    double mag=mju_norm3(delta);
    // Endpoint around the momentum prediction, not a bound on robot accelerations.
    double fraction=mode==2?1.:max(0.,1.-opt[10]/max(mag,1.e-10));
    log[30]=fraction;log[31]=mag;
    for(int i=0;i<3;i++){
        log[6+i]=da[i]+delta[i];
        log[24+i]=mju_dot(A+3*i,delta,3)-rhs[i];
        double adjust=fraction*delta[i];
        da[i]+=adjust;
        log[9+i]=da[i];
        v[i]+=.002*adjust;
        if(i==2)height+=.000004*adjust;
    }
    mj_mulM(m,d,inv,da);
    return true;
}
}
