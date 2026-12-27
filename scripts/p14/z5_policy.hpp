// Runtime of the frozen event actor. Nearest-neighbor comparison uses only logged
// training labels with nonzero inclusion and exactly the same feature stack.
static int choose_pre(const double*x,const double*model,int n){
    double score[3]{};
    for(int j=0;j<n;j++){
        auto center=model+j*size(Old,3),scale=center+Old,W=scale+Old,b=W+H*Old,V=b+H,c=V+H*3;
        double h[H];copy_n(b,H,h);
        for(int i=0;i<Old;i++){
            double u=clamp((x[i]-center[i])/scale[i],-5.,5.);
            for(int a=0;a<H;a++)h[a]+=W[i*H+a]*u;
        }
        for(auto&v:h)v=tanh(v);
        for(int k=0;k<3;k++)score[k]+=(mju_dot(V+k*H,h,H)+c[k])/n;
    }
    const int alternatives[3]={0,3,7};
    return alternatives[max_element(score,score+3)-score];
}
static void simple(const double*feature,bool masked,int foot,double*y){
    // Conservative cap only when the incoming toe velocity and load suggest slip.
    // Before loading, the previous support foot supplies the corresponding clue.
    bool risk=false;
    for(int off:{masked?0:100,masked?48:148}){
        const double*x=feature+off;
        if(masked){
            for(int j=0;j<4;j++)risk|=(x[4+j]>15. && x[39+j]>.12);
        }else risk|=(x[4+foot]>15. && x[39+foot]>.12);
    }
    for(int j=0;j<K;j++)y[j]=(int(j%2)==int(risk)?.06:0.)-(j>=2?.012:0.)-(j>=4?.006:0.);
}
static void neighbors(const double*x,const double*table,double*y){
    const int count=int(table[0]), seeds=int(table[1]);
    const double*mu=table+2,*sd=mu+Full,*rows=sd+Full;
    double z[Full];
    for(int k=0;k<Full;k++)z[k]=clamp((x[k]-mu[k])/sd[k],-5.,5.);
    vector<pair<double,int>> order(count);
    const int width=Full+seeds*K;
    for(int i=0;i<count;i++){
        const double*r=rows+width*i;
        double d=0.;
        for(int k=0;k<Full;k++){double e=z[k]-r[k];d+=e*e;}
        order[i]={d,i};
    }
    sort(order.begin(),order.end());
    int sampled[16][K]{};
    for(const auto&u:order){
        const double*r=rows+width*u.second+Full;
        bool done=true;
        for(int i=0;i<seeds;i++)for(int j=0;j<K;j++){
            double value=r[i*K+j];
            if(value>=0&&sampled[i][j]<7){y[j]+=value/(7*seeds);sampled[i][j]++;}
            done&=(sampled[i][j]==7);
        }
        if(done)break;
    }
}
