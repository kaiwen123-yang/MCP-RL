// K7. Recover velocity authority from the agreement of two loaded feet.
// Only the contact-disabled model, actual sensor history and estimated force enter.
#pragma once
namespace k7 {
static thread_local double* trace=nullptr;
static thread_local int mode=0;
extern "C" void k7_set(int rule,double*record){mode=rule;trace=record;}

static void select(const double *w,const double *feet,int kind,double *r){
    double best=0.,total=0.;
    int a=-1,b=-1;
    fill_n(r,6,0.);
    for(int i=0;i<4;i++)total+=w[i];
    if(kind==1||kind==2||kind==5){
        if(total>0.)for(int i=0;i<4;i++)for(int j=0;j<3;j++)r[j]+=w[i]*feet[3*i+j]/total;
        best=min(1.,total/.9);
    }else if(kind!=0){
        for(int i=0;i<4;i++)for(int f=i+1;f<4;f++){
            if(min(w[f],w[i])<=0.)continue;
            double dif[3];mju_sub3(dif,feet+3*i,feet+3*f);
            double h=hypot(dif[0],dif[1])/.12,v=dif[2]/.10;
            double value=min(1.,2.*min(w[f],w[i])/.9)/(1.+h*h*h*h+v*v*v*v);
            if(value>best){
                a=i;b=f;best=value;
                for(int j=0;j<3;j++)r[j]=.5*(feet[3*i+j]+feet[3*f+j]);
            }
        }
    }
    r[3]=best;r[4]=a;r[5]=b;
}
extern "C" void k7_select(const double*w,const double*feet,int kind,double*r){select(w,feet,kind,r);}

static bool correct(int t,const mjModel*m,mjData*d,const double*prior,double*velocity,const double*normal,
        const int*stance,const double relative[4][3],double bw,double availability,double gain){
    if(mode==0 && !trace)return true;
    if(mode<0||mode>6||!trace||!(m->opt.disableflags & mjDSBL_CONTACT)||gain!=.045)return false;
    double *r=trace+t*24,candidate[12]{},w[4]{},z[6]{};
    copy_n(prior,3,r);
    copy_n(velocity,3,r+3);
    for(int i=0;i<4;i++){
        w[i]=stance[i]>=3?min(1.,normal[i]/(.4*bw)):0.;
        if(mode==4||mode==5){
            double J[54];const int g=feet[i];
            mj_jac(m,d,J,nullptr,d->geom_xpos+3*g,m->geom_bodyid[g]);
            for(int j=0;j<3;j++)candidate[3*i+j]=-mju_dot(J+18*j,d->qvel,18);
        }else for(int j=0;j<3;j++)candidate[3*i+j]=-relative[i][j];
    }
    select(w,candidate,mode,z);
    const bool replace=(mode==1||mode==5||mode==6);
    double boost=replace?z[3]:max(0.,z[3]-availability);
    for(int j=0;j<3;j++){
        if(replace)velocity[j]=prior[j];
        velocity[j]+=gain*boost*clamp(z[j]-prior[j],-.14,.14);
        r[6+j]=z[j];
        r[9+j]=velocity[j]-prior[j];
        if(abs(r[9+j])>gain*.14+1.e-10)return false;
    }
    r[12]=availability;r[13]=z[3];r[14]=boost;r[15]=boost+(replace?0.:availability);
    copy_n(w,4,r+16);
    r[20]=z[4];r[21]=z[5];r[22]=mode;
    return true;
}
}
