// Algebraic feasibility in a two-point support interval. No private contacts or base position.
#pragma once
namespace g4 {
static thread_local double mode=0.;
static thread_local double*logrec=nullptr;
extern "C" void g4_set(double value,double*trace){mode=value;logrec=trace;}
static void update(const mjModel*m,mjData*d,int it,const double J[4][54],const double*weight,
                   double*acc,double*tau){
    double*rec=logrec+32*it;
    int legs[4]{},count=0;
    for(int k=0;k<4;k++)if(weight[k]>1.e-8)legs[count++]=k;
    rec[0]=count;
    if(count!=2||legs[0]+legs[1]!=3)return;
    // Twist about the line through the two estimated point contacts.
    double r[3],omega[3],ell[6]{};
    for(int j=0;j<3;j++){
        double a=d->geom_xpos[3*feet[legs[0]]+j]-(j==2?.022:0.);
        double b=d->geom_xpos[3*feet[legs[1]]+j]-(j==2?.022:0.);
        r[j]=d->qpos[j]-a;omega[j]=b-a;
    }
    if(mju_normalize3(omega)<.01)return;
    mju_cross(ell,omega,r);
    mju_mulMatTVec3(ell+3,d->xmat+9,omega);
    rec[1]=1.;
    for(int k=0;k<2;k++)for(int j=0;j<3;j++)
        rec[2]=max(rec[2],abs(mju_dot(J[legs[k]]+18*j,ell,6)));
    double B[2][18]{},s[2]{};
    for(int h=0;h<2;h++){
        B[h][h]=1.;
        for(int f=0;f<4;f++){
            double Q[9]{},g[3]{};
            for(int i=0;i<3;i++){
                auto j=J[f]+18*i;
                for(int b=0;b<3;b++){
                    double a=j[6+3*f+b];
                    g[b]-=a*j[h];
                    for(int k=0;k<3;k++)Q[3*b+k]+=a*j[6+3*f+k];
                }
            }
            for(int k=0;k<3;k++)Q[4*k]+=.00004;
            mju_cholFactor(Q,3,1.e-12);
            mju_cholSolve(B[h]+6+3*f,Q,g,3);
        }
        double shift[18];mj_mulM(m,d,shift,B[h]);
        s[h]=mju_dot(shift,ell,6);
    }
    double initial=mju_dot(tau,ell,6);
    double lambda=-initial/(s[0]*s[0]+s[1]*s[1]+.0001);
    double da[2]={lambda*s[0],lambda*s[1]},change[18]{};
    double ratio=min(1.,3.5/max(1.e-10,hypot(da[0],da[1])));
    for(int i=0;i<18;i++){
        const double bound=i<2?3.5:600.;
        change[i]=B[0][i]*da[0]+B[1][i]*da[1];
        if(change[i]>1.e-9)ratio=min(ratio,(bound-acc[i])/change[i]);
        if(change[i]<-1.e-9)ratio=min(ratio,(-bound-acc[i])/change[i]);
    }
    ratio=clamp(ratio,0.,1.);
    double scale=mode*ratio;
    rec[3]=initial;rec[4]=s[0];rec[5]=s[1];rec[6]=ratio;
    rec[7]=da[0]*scale;rec[8]=da[1]*scale;
    if(scale>0.){
        for(int i=0;i<18;i++)acc[i]+=scale*change[i];
        mj_mulM(m,d,tau,acc);
        for(int i=0;i<18;i++)tau[i]+=d->qfrc_bias[i]-d->qfrc_passive[i];
    }
    rec[9]=mju_dot(tau,ell,6);
    rec[10]=initial+s[0]*rec[7]+s[1]*rec[8];
    for(int j=0;j<6;j++)rec[11+j]=ell[j];
    for(int j=0;j<6;j++)rec[17+j]=tau[j];
    for(int f=0;f<4;f++)for(int k=0;k<3;k++)
        rec[23]=max(rec[23],abs(scale*mju_dot(J[f]+18*k,change,18)));
}
}
