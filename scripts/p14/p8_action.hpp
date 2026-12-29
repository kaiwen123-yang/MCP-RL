// P8 simulation. Only closed observations enter the availability gate.
// Reflection is across the sagittal plane; side-relative action codes do not change.
#pragma once
namespace p8 {
enum { ALIGN=1, GATE=2, EARLY=4, TURN=8 };
static thread_local int mask=0,skip=0;
static thread_local const double *weights=nullptr;
static thread_local double *events=nullptr,*steps=nullptr;
extern "C" void p8_set(int mode,int delay,const double*model,double*record,double*trace){
    mask=mode;skip=delay;weights=model;events=record;steps=trace;
}
static void reflect(double*x,bool full){
    if(x[99]!=0.)return;
    for(int i:{0,48,100,148}){
        if(i>=100 && !full)break;
        double *v=x+i;
        for(int off:{4,15,19,35,39}){
            swap(v[off],v[off+1]);swap(v[off+2],v[off+3]);
        }
        for(int a:{23,29})for(int b=0;b<3;b++)swap(v[a+b],v[a+3+b]);
        // Linear y, axial x/z, quaternion x/z, contact force y, acceleration residual y.
        for(int j:{1,8,10,12,14,24,27,30,33,44})v[j]=-v[j];
        swap(v[46],v[47]);
    }
    x[97]=-x[97];x[98]=-x[98];x[99]=1.;
}
extern "C" void p8_reflect(double*x){reflect(x,true);}
static bool permit(const double *input,int index,int proposed){
    double *row=events+index*8;
    double u[100];copy_n(input,100,u);reflect(u,false);
    row[0]=proposed;row[1]=input[99];
    for(int j=0;j<3;j++){
        auto coef=weights+200+101*j;
        double v=coef[100];
        for(int k=0;k<100;k++)
            v+=coef[k]*clamp((u[k]-weights[k])/weights[k+100],-5.,5.);
        row[2+j]=1./(1.+exp(-clamp(v,-30.,30.)));
    }
    int j=proposed==3?1:proposed==7?2:0;
    row[5]=row[2+j];
    row[6]=double((mask&GATE)&&j&&row[5]<.55);
    return !row[6];
}
// Plan at swing onset, before touchdown. Shorten the worst predicted horizontal
// reach over the following stance, without changing commanded speed or load permission.
static void preview(int it,int f,double *goal,const double*q,const double*v,double yaw,
                    double omega,double swing,double span,double hx,double hy,
                    const double *normal,double shear,bool activated){
    if(!(mask&EARLY)||!activated||normal[1-(f<2?f:3-f)]+normal[2+(f<2?f:3-f)]<60.)return;
    double *row=steps+it*20+5*f;
    const double h0=swing,h1=swing+span;
    double x[2],y[2],d[2];
    for(int j=0;j<2;j++){
        double t=j?h1:h0,theta=yaw+((mask&TURN)?omega*t:0.);
        x[j]=q[0]+v[0]*t+cos(theta)*hx-sin(theta)*hy;
        y[j]=q[1]+v[1]*t+sin(theta)*hx+cos(theta)*hy;
        d[j]=hypot(x[j]-goal[0],y[j]-goal[1]);
    }
    const int k=d[1]>d[0]?1:0;
    row[0]=d[k];row[1]=d[k];row[4]=1.;
    const double trigger=.144-.020*clamp(shear,0.,1.);
    if(d[k]<=trigger)return;
    // Project nominal placement toward the midpoint of the two predicted hip positions.
    double dx=.5*(x[0]+x[1])-goal[0],dy=.5*(y[0]+y[1])-goal[1];
    double amp=min(.018,.6*(d[k]-trigger));
    double scale=min(.85,amp/max(1.e-10,hypot(dx,dy)));
    dx*=scale;dy*=scale;
    double peak=0.;
    for(int j=0;j<2;j++)peak=max(peak,hypot(x[j]-goal[0]-dx,y[j]-goal[1]-dy));
    if(peak+.001<d[k]){
        row[1]=peak;row[2]=dx;row[3]=dy;
        goal[0]+=dx;goal[1]+=dy;
    }
}
}
