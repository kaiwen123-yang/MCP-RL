// Solve two small projected wrench problems on the *estimated* kinematics.
// These scores quantify risk. They are neither a viability certificate nor a second simulator.
#pragma once
namespace joint4 {
inline double duration(int action){return action<2?.200:action<4?.164:.176;}
inline double overlap(int action){return action<4?.050:.072;}
#ifdef MCP_U5
inline double grip(int,double regular){return regular;}
#else
inline double grip(int action,double regular){return (action%2)?min(regular,.110):regular;}
#endif

struct Return {
    double A[6][12]{}, joint[12][3]{}, lower[12]{}, upper[12]{}, need[12]{}, goal[6]{};
    double trust[4]{}, cone[4]{}, reach[3]{}, weight=0.;
    int landing=-1;
#ifdef MCP_U5
    double point[4][3]{};
#endif
    Return(const mjModel*m,mjData*d,const double*p,const double*r,const double*prev,
           const double*now,const double*normal,int foot) {
        const double *q=d->qpos,*v=d->qvel;
        landing=foot;
        weight=m->body_subtreemass[1]*9.81;
        const double tilt[2]={atan2(d->xmat[16],d->xmat[17]),asin(clamp(-d->xmat[15],-1.,1.))};
        double a[18]{},tau[18];
        a[0]=clip(p[7]*(r[0]*cos(r[1])-v[0]),3.5);
        a[1]=clip(p[7]*(r[0]*sin(r[1])-v[1]),3.5);
        a[2]=clip(p[8]*(p[2]-q[2])-1.6*sqrt(p[8])*v[2],10.);
        for(int i=0;i<2;i++)a[3+i]=clip(-p[13]*tilt[i]-1.55*sqrt(p[13])*v[3+i],105.);
        a[5]=clip(15*(r[2]-v[5]),45.);
        // Use a reference of zero leg acceleration at settled support, not current simulated qacc.
        mj_mulM(m,d,tau,a);
        for(int j=0;j<18;j++)tau[j]+=d->qfrc_bias[j]-d->qfrc_passive[j];
        for(int j=0;j<6;j++)goal[j]=tau[j]/(j<3?1.:.23);
        for(int f=0;f<4;f++){
            int g=feet[f];
            double pt[3],J[54];copy_n(d->geom_xpos+3*g,3,pt);pt[2]-=.022;
#ifdef MCP_U5
            copy_n(pt,3,point[f]);
#endif
            mj_jac(m,d,J,nullptr,pt,m->geom_bodyid[g]);
            for(int b=0;b<3;b++){
                for(int j=0;j<6;j++)A[j][3*f+b]=J[b*18+j]/(j<3?1.:.23);
                for(int k=0;k<3;k++)joint[3*f+k][b]=J[b*18+6+3*f+k];
            }
            for(int i=3*f;i<3*f+3;i++){
                double pos=q[7+i],vel=v[6+i];
                lower[i]=max(m->actuator_forcerange[2*i],60*(m->actuator_ctrlrange[2*i]+1e-6-pos)-5*vel);
                upper[i]=min(m->actuator_forcerange[2*i+1],60*(m->actuator_ctrlrange[2*i+1]-1e-6-pos)-5*vel);
                need[i]=tau[6+i]+p[10]*tanh(5.*vel)*m->dof_frictionloss[6+i];
            }
            double loading=min(normal[f],now[224+f]);
            trust[f]=normal[f]>7.?clamp(loading+.46*weight,.34*weight,1.10*weight):0.;
            double sx=prev[88+3*f]+prev[0],sy=prev[89+3*f]+prev[1];
            cone[f]=p[16]-(p[16]-.09)*clamp((hypot(sx,sy)-.06)/.19,0.,1.);
        }
        // Constant-velocity forecast to re-lift of the incoming diagonal.
        // Go2 body-to-foot distance uses the abduction anchor, 95.5 mm hip offset
        // and two 213 mm links plus the 2 mm terminal offset in the frozen model.
        for(int h=0;h<3;h++){
            const double remain=duration(2*h)+overlap(2*h)+(h==2?.022:0.);
            reach[h]=10.;
            for(int f:{foot,3-foot}){
                double end[3];
                for(int j=0;j<3;j++)end[j]=d->geom_xpos[3*feet[f]+j]-d->xanchor[3*(1+3*f)+j]-remain*v[j];
                const double knee=m->jnt_range[2*(3+3*f)+1];
                double limit=sqrt(.0955*.0955+2*.213*.213*(1.+cos(knee))+.002*.002-2*.213*.002*sin(knee));
                reach[h]=min(reach[h],limit-mju_norm3(end));
            }
        }
    }
    // Return a wrench residual, normalized actuator violation and a support penalty.
    // Project the four friction cones separately, and include the 12 demand intervals
    // in the gradient. The second solve tests a retained-support emergency action.
    void solve(int action,bool reserve,double*out)const{
        double F[12]{},r[6]{},g[12]{};
        for(int f=0;f<4;f++){
            const bool diag=f==landing||f==3-landing;
            if(trust[f]>0. && (reserve?f!=landing:diag))F[3*f+2]=min(trust[f],weight/(reserve?3.:2.));
        }
        for(int it=0;it<=28;it++){
            for(int j=0;j<6;j++)r[j]=mju_dot(A[j],F,12)-goal[j];
            for(int i=0;i<12;i++){
                g[i]=0.;
                for(int j=0;j<6;j++)g[i]+=A[j][i]*r[j];
            }
            double peak=0.;
            for(int j=0;j<12;j++){
                int l=3*(j/3);
                double tau=need[j]-mju_dot(joint[j],F+l,3);
                double diff=lower[j]>upper[j]?lower[j]-upper[j]:tau-clamp(tau,lower[j],upper[j]);
                peak=max(peak,abs(diff));
                for(int b=0;b<3;b++)g[l+b]-=18.*diff*joint[j][b];
            }
            if(it==28){
#ifdef MCP_U5
                // Examine the incoming diagonal without changing its attainable six-axis wrench.
                out[3]=1.;
                if(!reserve){
                    const int other=3-landing;
                    c5::Pair pair;
                    if(pair.geometry(point[landing],point[other],F+3*landing,F+3*other,
                                      cone[landing],cone[other],trust[landing],trust[other])){
                        for(int h=0;h<2;h++){
                            int l=h?other:landing;
                            for(int j=3*l;j<3*l+3;j++){
                                double z=need[j]-mju_dot(joint[j],F+3*l,3);
                                pair.torque.between(z,-mju_dot(joint[j],pair.d[h],3),lower[j],upper[j]);
                            }
                        }
                        const double move=action%2?pair.best():0.;
                        out[3]=clamp(pair.utilization(move),0.,1.);
                        for(int j=0;j<3;j++){
                            F[3*landing+j]+=move*pair.d[0][j];F[3*other+j]+=move*pair.d[1][j];
                        }
                    }
                }
#endif
                out[0]=sqrt(mju_dot(r,r,6))/weight;
                out[1]=peak;
                out[2]=min(F[3*landing+2],F[3*(3-landing)+2])/weight;
                break;
            }
            for(int f=0;f<4;f++){
                double* x=F+3*f;
                const bool diag=f==landing||f==3-landing;
                if(!(trust[f]>0.) || !(reserve?f!=landing:diag)){
                    fill_n(x,3,0.);continue;
                }
                for(int j=0;j<3;j++)x[j]-=.055*g[3*f+j];
                const double mu=grip(action,cone[f]);
                double s=hypot(x[0],x[1]),z=x[2];
                // Euclidean projection on a truncated second-order cone.
                if(s>mu*z)z=(z+mu*s)/(1.+mu*mu);
                x[2]=clamp(z,0.,trust[f]);
                double k=min(1.,mu*x[2]/max(s,1.e-12));x[0]*=k;x[1]*=k;
            }
        }
    }
    void calculate(double*out)const{
        for(int odd=0;odd<2;odd++){
#ifdef MCP_U5
            double a[4],b[4];
#else
            double a[3],b[3];
#endif
            solve(odd,false,a);solve(odd,true,b);
            for(int h=0;h<3;h++){
                double*z=out+(2*h+odd)*8;
                z[0]=a[0];z[1]=a[1];z[2]=a[2];z[3]=b[0];z[4]=b[1];z[5]=reach[h];
                const bool now=a[0]<=.22&&a[1]<=.25&&a[2]>=.10;
                const bool wait=h==2&&b[0]<=.22&&b[1]<=.25;
                z[6]=(now||wait)&&reach[h]>=-.005;
                double alpha=(h==2?.40:1.);
                z[7]=alpha*a[0]+(1.20-alpha)*b[0]+.04*min(2.,a[1]+.2*b[1])
                    +.10*clamp((.018-reach[h])/.025,0.,2.)+.16*alpha*clamp((.18-a[2])/.18,0.,1.);
#ifdef MCP_U5
                z[7]+=.18*a[3]*a[3];
#endif
            }
        }
    }
};
}
