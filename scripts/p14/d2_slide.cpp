// Isolated unilateral vertical contact, with no policy or hidden calls into the robot.
#include <algorithm>
#include <cmath>
using namespace std;
extern "C" void slide(int N,const double* depth,const double* velocity,const double* timer,int n,
          const double* options,double mass,int moving,double step,double*out){
    const double K=1./(.999*.999*.002*.002),B=2./(.999*.002);
    for(int k=0;k<N;k++){
        const double onset=options[k*4],mob=options[k*4+1],resistance=options[k*4+2],H=options[k*4+3];
        double h=0.,clock=0.;
        for(int i=0;i<n;i++){
            double sample=0.;
            while(clock<timer[i+1]-1.e-12){
                const double dt=min(step,timer[i+1]-clock);
                double ratio=(clock-timer[i])/(timer[i+1]-timer[i]);
                double pos=depth[i]+ratio*(depth[i+1]-depth[i]);
                double v=velocity[i]+ratio*(velocity[i+1]-velocity[i]);
                double gap=pos-h,load=0.;
                if(gap>0.){
                    double u=clamp(gap/.001,0.,1.);
                    double d=.99+.009*(u<.5?2*u*u:1.-2*(1.-u)*(1.-u));
                    double desired=mass*d*(K*d*gap+B*v);
                    double slope=moving?mass*d*B:0.;
                    double yield=onset+resistance*h;
                    double rate=clamp(mob*(desired-yield)/(1.+slope*mob),0.,min(.36,max(0.,(H-h)/dt)));
                    load=max(0.,desired-slope*rate);h+=rate*dt;
                }
                sample+=load*dt;clock+=dt;
            }
            out[k*n+i]=sample/(timer[i+1]-timer[i]);
        }
    }
}
