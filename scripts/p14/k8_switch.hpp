// Public sensor stream only. Trigger using the previous posterior. No future measurement.
// The two velocity resets are offline diagnostics and are never enabled in the controller.
#pragma once
namespace k8 {
static thread_local int method=0,lag=0;
static thread_local double* evidence=nullptr;
extern "C" void k8_setup(int kind,int delay,double*record){
    method=kind;lag=delay;evidence=record;
}
struct FirstPassage {
    int crossed=-1;
    bool before(int t,RobotSensors&sensor,const double*raw,const double*signals){
        if(!evidence||!k7::trace||lag<0||!(method==0||method==1||method==3||method==7||method==8))return false;
        if(!t){k7::mode=0;evidence[0]=evidence[1]=-1.;return true;}
        if(crossed<0 && abs(sensor.velocity[2])>1.){
            crossed=t-1;evidence[0]=crossed;
        }
        if(crossed<0||t!=crossed+1+lag)return true;
        evidence[1]=t;
        copy_n(sensor.velocity,3,evidence+2);
        if(method==1||method==3)k7::mode=method;
        if(method==7)fill_n(sensor.velocity,3,0.);
        if(method==8){
            const double*x=raw+46*(t-1),*leg=signals+48*(t-1)+23;
            for(int j=0;j<3;j++){
                double sum=0.,v=0.,a[4];
                for(int f=0;f<4;f++){
                    double w=max(0.,x[26+3*f]-2.);
                    a[f]=leg[3*f+j];sum+=w;v+=w*a[f];
                }
                sort(a,a+4);
                sensor.velocity[j]=sum>1.e-8?v/sum:.5*(a[1]+a[2]);
            }
        }
        copy_n(sensor.velocity,3,evidence+5);
        return true;
    }
};
}
