// Internal forces in a chosen two-foot subspace. All arguments are controller quantities.
#pragma once
namespace c5 {
static thread_local double* trace=nullptr;
extern "C" void c5_set(double*out){trace=out;}

struct Segment {
    double low=-1.e3,high=1.e3;
    void invalid(){low=1.;high=-1.;}
    bool valid()const{return low<=high;}
    void between(double value,double rate,double a,double b){
        if(a>b){invalid();return;}
        if(abs(rate)<1.e-13){
            if(value<a-1.e-10||value>b+1.e-10)invalid();
            return;
        }
        double p=(a-value)/rate,q=(b-value)/rate;
        low=max(low,min(p,q));high=min(high,max(p,q));
    }
    void cone(const double*f,const double*d,double m){
        // The pair's directions are restricted to slopes giving strictly positive curvature.
        double a=d[0]*d[0]+d[1]*d[1]-m*m*d[2]*d[2];
        double b=f[0]*d[0]+f[1]*d[1]-m*m*f[2]*d[2];
        double c=f[0]*f[0]+f[1]*f[1]-m*m*f[2]*f[2];
        double delta=b*b-a*c;
        if(a<=1.e-9 || delta< -1.e-10){invalid();return;}
        double shift=sqrt(max(delta,0.));
        low=max(low,(-b-shift)/a);high=min(high,(-b+shift)/a);
    }
};

struct Pair {
    Segment torque;
    double F[2][3]{},d[2][3]{},mu[2]{};
    bool geometry(const double*p,const double*q,const double*a,const double*b,double u,double v,
                  double ca=180.,double cb=180.){
        for(int j=0;j<3;j++)d[0][j]=p[j]-q[j];
        if(mju_normalize3(d[0])<.07||abs(d[0][2])>.70||min(u,v)<=0.||max(u,v)>.8)return false;
        copy_n(a,3,F[0]);copy_n(b,3,F[1]);mu[0]=u;mu[1]=v;
        for(int j=0;j<3;j++)d[1][j]=-d[0][j];
        // Preserve the loaded status of each planned contact at a nominal 0.10 BW boundary.
        for(int h=0;h<2;h++){
            if(F[h][2]<1.)return false;
            torque.between(F[h][2],d[h][2],min(F[h][2],14.917486248),h?cb:ca);
        }
        return true;
    }
    Segment solve(double rho)const{
        auto result=torque;
        for(int i=0;i<2;i++)result.cone(F[i],d[i],rho*mu[i]);
        return result;
    }
    double utilization(double s)const{
        double z=0.;
        for(int i=0;i<2;i++){
            double N=F[i][2]+s*d[i][2];
            if(N<=0.)return 1.e10;
            z=max(z,hypot(F[i][0]+s*d[i][0],F[i][1]+s*d[i][1])/(N*mu[i]));
        }
        return z;
    }
    double best()const{
        // Only move along a segment containing the unmodified, feasible demand.
        if(torque.low>1.e-8||torque.high< -1.e-8||utilization(0.)>1.+1.e-8)return 0.;
        double lo=0.,hi=1.;
        for(int it=0;it<18;it++){
            double mid=.5*(lo+hi);
            if(solve(mid).valid())hi=mid;else lo=mid;
        }
        Segment b=solve(hi);
        if(!b.valid())return 0.;
        double s=clamp(0.,b.low,b.high);
        if(utilization(s)+1.e-6>=utilization(0.))return 0.;
        return s;
    }
    double test(double bound)const{
        Segment a=solve(1.);
        if(!a.valid() || a.low>1.e-8 || a.high< -1.e-8)return 0.;
        return max(0.,min(bound,a.high));
    }
};

// Test the same computation independently of a particular simulator state.
extern "C" int c5_line(const double*x,double*y){
    Pair pair;
    if(!pair.geometry(x,x+3,x+6,x+9,x[12],x[13],x[14],x[15]))return 0;
    for(int k=0;k<6;k++)pair.torque.between(x[16+k],x[22+k],x[28+k],x[34+k]);
    auto s=pair.solve(1.);
    y[0]=s.low;y[1]=s.high;y[2]=pair.best();y[3]=pair.test(x[40]);
    y[4]=pair.utilization(0.);y[5]=pair.utilization(y[2]);
    return 1;
}

static bool apply(const mjModel*m,const mjData*obs,const double*p,int it,const double*weight,
        int first,int second,double maximum,const double pos[4][3],const double J[4][54],
        const double*caps,double force[4][3],double*tau){
    if(!trace)return false;
    double*row=trace+it*24;
    row[0]=maximum>0.?1.:2.;
    int legs[2]={first,second};
    row[1]=first;row[2]=second;
    if(min(weight[first],weight[second])<=1.e-8)return true;
    Pair pair;
    if(!pair.geometry(pos[first],pos[second],force[first],force[second],caps[first],caps[second]))return true;
    row[3]=1.;
    double dtau[12]{},base[6]{},motor[12],lower[12],upper[12];
    for(int h=0;h<2;h++){
        int leg=legs[h];
        for(int j=0;j<3;j++)for(int k=0;k<18;k++){
            double step=-J[leg][18*j+k]*pair.d[h][j];
            if(k<6)base[k]+=step;else dtau[k-6]+=step;
        }
    }
    for(int i=0;i<12;i++){
        double q=obs->qpos[7+i],v=obs->qvel[6+i];
        motor[i]=tau[6+i]+p[10]*tanh(v*5)*m->dof_frictionloss[6+i];
        lower[i]=max(m->actuator_forcerange[2*i],60*(m->actuator_ctrlrange[2*i]+1.e-6-q)-5*v);
        upper[i]=min(m->actuator_forcerange[2*i+1],60*(m->actuator_ctrlrange[2*i+1]-1.e-6-q)-5*v);
        if(i/3==first||i/3==second)pair.torque.between(motor[i],dtau[i],lower[i],upper[i]);
    }
    auto allowed=pair.solve(1.);
    row[4]=allowed.valid()&&allowed.low<=1.e-8&&allowed.high>=-1.e-8;
    row[5]=allowed.low;row[6]=allowed.high;
    const double lambda=maximum>0.?pair.test(maximum):pair.best();
    row[7]=lambda;row[8]=pair.utilization(0.);row[9]=pair.utilization(lambda);
    for(int j=0;j<3;j++)row[10+j]=lambda*pair.d[0][j];
    if(lambda==0.)return true;
    // Body Jacobian columns are evaluated at equal offsets below the two toe centers.
    for(int j=0;j<6;j++)row[13]=max(row[13],abs(lambda*base[j]));
    if(row[13]>1.e-7 || row[9]>1.+1.e-7)return false;
    for(int i=0;i<12;i++){
        const double change=dtau[i]*lambda;
        row[14]=max(row[14],abs(change));
        if(i/3==first||i/3==second)row[15]=max(row[15],max(lower[i]-motor[i]-change,motor[i]+change-upper[i]));
        tau[6+i]+=change;
    }
    if(row[15]>1.e-7)return false;
    for(int h=0;h<2;h++){
        int f=legs[h];
        for(int j=0;j<3;j++)force[f][j]+=lambda*pair.d[h][j];
        copy_n(force[f],3,row+16+3*h);
    }
    return true;
}
}
