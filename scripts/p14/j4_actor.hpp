// One event per development interval. All inputs are available before the request.
// No simulated contact, true base translation, patch coordinate or future command enters.
#pragma once
#include "j4_return.hpp"
#ifdef MCP_C6
#include "c6_reserve.hpp"
#endif
namespace joint4 {
static thread_local const double* opts=nullptr;
static thread_local double* trace=nullptr;
constexpr int Old=100, Full=199, H=48, K=6;
constexpr int size(int d,int k){return 2*d+(d+1)*H+(H+1)*k;}

#ifdef MCP_Z5
#include "z5_policy.hpp"
#endif
#ifdef MCP_J8
#include "j8_return.hpp"
#endif
struct Actor {
    int pre=0,post=0,transfers=0;
    bool valid=false;
    double feature[Full]{};
    void packet(const double*e,double*x){
        int k=0;
        auto take=[&](int p,int d){copy_n(e+p,d,x+k);k+=d;};
        take(0,8);take(112,7);
        for(int j=0;j<4;j++)x[k++]=e[66+3*j];
        for(int j=0;j<4;j++)x[k++]=e[78+3*j];
        take(168,12);take(200,8);take(232,3);take(244,2);
        // Stored data use the same precision as the learner.
        for(int j=0;j<48;j++){volatile float rounded=float(x[j]);x[j]=rounded;}
    }
    void forward(const double*x,const double*w,int n,double*y)const{
        double h[H];fill_n(y,K,0.);
        for(int j=0;j<n;j++){
            auto center=w+j*size(Full,K),scale=center+Full,W=scale+Full,b=W+H*Full,V=b+H,c=V+H*K;
            copy_n(b,H,h);
            for(int i=0;i<Full;i++){
                double z=clamp((x[i]-center[i])/scale[i],-5.,5.);
                for(int a=0;a<H;a++)h[a]+=W[H*i+a]*z;
            }
            for(auto&v:h)v=tanh(v);
            for(int k=0;k<K;k++)y[k]+=(mju_dot(V+k*H,h,H)+c[k])/n;
        }
    }
    void begin(const double*E,const double*r,int tick,int f){
        // E(t-1) is closed, E(t) has only been partly populated.
        if(tick<8)return;
        packet(E+(tick-8)*256,feature);
        packet(E+(tick-1)*256,feature+48);
        for(int j=0;j<3;j++){volatile float rounded=float(r[j]);feature[96+j]=rounded;}
        feature[99]=f;
        pre=int(opts[0]);valid=true;
#ifdef MCP_Z5
#ifdef MCP_P8
        double aligned[Old];copy_n(feature,Old,aligned);
        if(p8::mask&p8::ALIGN)p8::reflect(aligned,false);
        if(pre<0)pre=choose_pre(aligned,opts+8+int(opts[4])*size(Full,K),int(opts[4]));
#else
        if(pre<0)pre=choose_pre(feature,opts+8+int(opts[4])*size(Full,K),int(opts[4]));
#endif
#endif
        copy_n(feature,Old,trace);
        trace[248]=tick;trace[249]=f;trace[250]=pre;
    }
    void choose(const mjModel*m,mjData*d,const double*p,const double*r,const double*E,
                int event,int it,int f,const double*normal,bool legal){
        if(!valid || it!=event+4)return;
        #ifdef MCP_J8
        packet(E+(event+(j8::late_packet?2:1))*256,feature+100);
#else
        packet(E+(event+1)*256,feature+100);
#endif
        packet(E+(event+3)*256,feature+148);
        feature[196+(pre==3?1:pre==7?2:0)]=1.;
        copy_n(feature,Full,trace);trace[251]=it;trace[252]=double(legal);
        if(!legal)return;
        // All menu comparisons have the same packet and same return calculation.
        Return feedback(m,d,p,r,E+(it-1)*256,E+it*256,normal,f);
        feedback.calculate(trace+200);
#ifdef MCP_C6
        c6::adjust(trace+200);
#ifdef MCP_J8
        effort_return(feedback,d,trace+200);
#ifdef MCP_R9
#ifdef MCP_T9
        if(t9::flag(t9::MENU)){
            t9::menu(it,m,d,r,normal,r9::cand9,r9::legs9,r9::time9,r9::omega9,r9::hold9,trace+200);
            t9::project(feedback,m,d,it,trace+200);
        }else
#endif
        if(r9::bind())r9::screen(it,m,d,r,normal,r9::legs9,r9::cand9,r9::time9,r9::omega9,r9::hold9,trace+200);
#endif
#endif
#endif
        double x[Full],values[K]{};copy_n(feature,Full,x);
#ifdef MCP_P8
        if(p8::mask&p8::ALIGN)p8::reflect(x,true);
#endif
        if(opts[2]>.5)fill_n(x+100,96,0.);
        const int n=int(opts[4]);
#ifdef MCP_Z5
        if(opts[6]==1.)simple(x,opts[2]>.5,f,values);
        else if(opts[6]==2.)neighbors(x,opts+8,values);
        else
#endif
        if(n)forward(x,opts+8,n,values);
        else for(int h=0;h<K;h++)values[h]=opts[8+h];
        copy_n(values,K,trace+256);
        int choice=opts[1]>=0?int(opts[1]):int(max_element(values,values+K)-values);
        trace[253]=choice;
        int mode=int(opts[3]);
        if(mode){
            int winner=0;double best=-1.e20;
            for(int j=0;j<K;j++){
                double* z=trace+200+8*j;
                if(!z[6])continue;
                const double v=values[j]-(mode==2?opts[5]*z[7]:0.);
                if(v>best){winner=j;best=v;}
            }
            // The menu and constraint screen are identical. The ranking alone changes.
            choice=winner;
            trace[262]=(best<-1.e19);
        }
#ifdef MCP_T9
        if(t9::flag(t9::SAMPLE))choice=t9::explore(it,j8::index,trace+200,choice);
#endif
        post=choice;
        trace[254]=post;
    }
    int action(int it,int consumed,int decision)const{
        return decision>=0 && consumed>=0 && it>=decision && transfers<4?post:0;
    }
};
}
extern "C" void j4_set(const double*cfg,double*log){
    joint4::opts=cfg;joint4::trace=log;
}
