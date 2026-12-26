// Online actor for the first incoming support event. Inputs and normalization
// reproduce p.observe and q_models.inputs. No motion truth or terrain labels here.
#pragma once
struct EventActor {
    const double* cfg;
    const double* networks;
    int n;
    double first[3]{},second[6]{};
    int initial=0,proposed=0,chosen=0;
    double elapsed_first=0,elapsed_second=0;
    bool missed_first=false,missed_second=false,unsafe=false;
    double score[6]{},metric[6][8]{};
    double output[6][12]{};
    static constexpr int L0=104,L1=218,H=32;
    static constexpr int row(int x,int y){return 2*x+x*H+H+H*y+y;}
    static constexpr int block=(L0+L1)*(H+2)+2*H+9*(H+1);
    EventActor(const double*c):cfg(c),networks(c+8),n(int(c[0])){}
    static void packet(const double*E,const double*L,int tick,int f,double*x){
        const double *e=E+256*tick,*u=L+(tick-1)*128+37;
        int ix[4]={f,3-f,1-f,2+f},k=0;
        auto add=[&](double v){x[k++]=float(nearbyint(v*1.e6)/1.e6);};
        for(int j=0;j<4;j++)add(e[j]);
        for(int j=0;j<4;j++)add(e[4+ix[j]]/149.17486248);
        for(int j=112;j<119;j++)add(e[j]);
        for(int b=0;b<3;b++)for(int j=0;j<2;j++)for(int h=0;h<3;h++){
            int a=3*ix[j]+h;
            add(b==2?u[a]-e[64+a]:e[64+12*b+a]);
        }
        for(int j=0;j<4;j++)for(int h=0;h<3;h++)add(e[88+3*ix[j]+h]);
        for(int j=0;j<2;j++)for(int h=0;h<3;h++)add(e[100+3*ix[j]+h]);
        add(f);
    }
    static void feature(double*x,const double*E,const double*L,int event,int f,int probe,bool blind){
        double a[52],old[52],fresh[52];
        packet(E,L,event-1,f,a);
        packet(E,L,event-8,f,old);
        for(int j=0;j<52;j++){x[j]=a[j];x[52+j]=float(a[j]-old[j]);}
        if(probe<0)return;
        int k=104;
        for(int delay:{0,1,3}){
            if(!blind)packet(E,L,event+delay,f,fresh);
            for(int j=0;j<52;j++)if(j<=10 || (j>=21 && j<45)||j==47||j==50)
                x[k++]=blind?0.:float(fresh[j]-a[j]);
        }
        for(int j=0;j<3;j++)x[k++]=int(j==probe);
    }
    void forward(const double*x,bool post,double*y)const{
        int d=post?L1:L0,m=post?6:3;
        fill_n(y,m,0.);
        for(int a=0;a<n;a++){
            const double*mu=networks+block*a+(post?row(L0,3):0);
            auto sd=mu+d;auto W=sd+d;auto b=W+d*H;auto V=b+H;auto c=V+H*m;
            double h[H];
            copy_n(b,H,h);
            for(int i=0;i<d;i++){
                double z=clamp((x[i]-mu[i])/sd[i],-4.,4.);
                for(int j=0;j<H;j++)h[j]+=W[i*H+j]*z;
            }
            for(int j=0;j<H;j++)h[j]=tanh(h[j]);
            for(int k=0;k<m;k++){
                double r=c[k];
                for(int j=0;j<H;j++)r+=h[j]*V[j*m+k];
                y[k]+=r/n;
            }
        }
    }
    int request(const double*E,const double*L,int event,int f,bool post){
        double x[L1]{};
        feature(x,E,L,event,f,post?initial:-1,cfg[3]>.5);
        double* y=post?second:first;forward(x,post,y);
        int fix=int(cfg[post?2:1]);int picked=fix>=0?fix:int(max_element(y,y+(post?6:3))-y);
        if(post)proposed=picked;
        return picked;
    }
    // Whole-body return computed from the projected precommit command. No candidate
    // executes a physics step. Available backup is an optimistic vertical bound.
    void feedback(int id,const mjModel*m,const double*q,const double*v,const Leg*leg,const bool*contact,
            const double J[][54],const double F[][3],const double*tau,const double*out,const double*packet,int watch,double bw){
        double projection=0.,backup=0.,gap=10.;
        for(int k=0;k<12;k++){
            double cap=m->actuator_forcerange[2*k+1];
            projection=max(projection,abs(out[61+k]-out[49+k])/cap);
            double future=q[7+k]+.012*v[6+k];
            gap=min(gap,min(future-m->jnt_range[2*(k+1)],m->jnt_range[2*(k+1)+1]-future));
            output[id][k]=out[37+k];
        }
        for(int f=0;f<4;f++)if(f!=watch && !leg[f].air&&contact[f]){
            double lo=0.,hi=180.;
            for(int j=0;j<3;j++){
                int k=3*f+j;
                double pos=q[7+k],speed=v[6+k];
                double lower=max(m->actuator_forcerange[2*k],60*(m->actuator_ctrlrange[2*k]+1e-6-pos)-5*speed);
                double upper=min(m->actuator_forcerange[2*k+1],60*(m->actuator_ctrlrange[2*k+1]-1e-6-pos)-5*speed);
                double slope=-J[f][36+6+k],intercept=out[61+k]-slope*F[f][2];
                if(abs(slope)<1e-9){
                    if(intercept<lower||intercept>upper)hi=-1.;
                    continue;
                }
                double a=(lower-intercept)/slope,b=(upper-intercept)/slope;
                lo=max(lo,min(a,b));hi=min(hi,max(a,b));
            }
            if(hi>=lo)backup+=hi;
        }
        const double *f=F[watch];
        double vx=packet[88+3*watch]+packet[0],vy=packet[89+3*watch]+packet[1];
        double traction=.42-.33*clamp((hypot(vx,vy)-.04)/.26,0.,1.);
        double fn=clamp(packet[4+watch]+.10*bw,.16*bw,.65*bw);
        double normal=max(0.,f[2]-fn)/bw;
        double shear=max(0.,hypot(f[0],f[1])-traction*f[2])/bw;
        double force=mju_norm3(tau)/bw, moment=mju_norm3(tau+3)/(.23*bw);
        double unmet=max(0.,.95-backup/bw);
        double reach=clamp((.075-gap)/.075,0.,2.);
        double total=projection+.55*force+.35*moment+.60*unmet+1.4*normal+2.3*shear+.45*reach;
        double values[8]={total,projection,force,moment,backup/bw,normal,shear,gap};
        copy_n(values,8,metric[id]);score[id]=total;
    }
    int rank(){
        if(int(cfg[4])==0)return proposed;
        unsafe=score[proposed]>cfg[6];
        if(!unsafe)return proposed;
        if(int(cfg[4])==1)return 0;
        const double top=*max_element(second,second+6);
        double best=1.e20;int id=0;
        for(int j=0;j<6;j++){
            double value=score[j]+cfg[7]*(1-exp(second[j]-top));
            if(value<best){best=value;id=j;}
        }
        // Match screening when no alternative reduces predicted risk.
        if(score[id]+.012>=score[proposed])return 0;
        return id;
    }
    void record(double*e)const{
        e[128]=initial;e[129]=proposed;e[130]=chosen;e[131]=missed_first;e[132]=missed_second;
        e[133]=elapsed_first;e[134]=elapsed_second;e[135]=unsafe;
        copy_n(first,3,e+136);copy_n(second,6,e+139);
        for(int j=0;j<6;j++){
            copy_n(metric[j],8,e+150+8*j);
            for(int i=0;i<12;i++)e[198+j]=max(e[198+j],abs(output[j][i]-output[0][i]));
        }
    }
};
