// Auxiliary three-sample support check. Inference reads only the inertial observer.
// e[0:12] and e[224:240] are written before command generation by S and S2.
#pragma once
struct SupportHistory {
    static constexpr int K=48;
    static double sigmoid(double z){return 1./(1.+exp(-clamp(z,-50.,50.)));}
    bool permit(const double*cfg,double*e,int tick,int diagonal)const{
        const int mode=int(cfg[17]); const double threshold=cfg[18];
        e[240]=mode;e[241]=threshold;e[242]=diagonal;
        if(!mode)return true;
        if(tick<2)return false;
        double x[K],largest=0;
        for(int j=0;j<3;j++){
            const double*r=e-j*256;
            double*p=x+j*16;
            copy_n(r+4,4,p);
            copy_n(r+224,4,p+4);
            copy_n(r+232,6,p+8);
            copy_n(r+2,2,p+14);
            largest=max(largest,r[238]);
        }
        e[243]=largest;
        if(mode==1)return largest<=threshold;
        double scores[2]{};
        const double*p=cfg+20;
        for(int b=0;b<int(cfg[19]);b++){
            double norm[K],hidden[K]{};
            for(int k=0;k<K;k++)norm[k]=clamp((x[k]-p[k])/p[K+k],-6.,6.);
            p+=2*K;
            if(mode==2)copy_n(norm,K,hidden);
            else{
                for(int h=0;h<K;h++){hidden[h]=mju_dot(p,norm,K);p+=K;}
                for(int h=0;h<K;h++)hidden[h]=tanh(hidden[h]+*p++);
            }
            for(int k=0;k<2;k++){scores[k]+=mju_dot(p,hidden,K);p+=K;}
            for(int k=0;k<2;k++)scores[k]+=*p++;
        }
        for(int k=0;k<2;k++)e[244+k]=sigmoid(scores[k]/cfg[19]);
        return e[244+diagonal]>=threshold;
    }
};
