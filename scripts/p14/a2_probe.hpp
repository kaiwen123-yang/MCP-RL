// Active-load research in simulation only. Use geometry, nominal contact, demand
// and actuator bounds. No plant friction, true material depth or future state.
#pragma once
struct SupportProbe {
    static void inject(int mode,int watch,double bw,const double*config,const mjModel*m,const double*q,const double*v,
             const double pos[4][3],const double J[4][54],const bool contact[4],
             double force[4][3],double*tau,double*e){
        const int f=watch,g=3-f;
        double d[4][3]{},corr[12]{};
        e[160]=mode;
#ifdef MCP_CHAIN
        if((mode!=3 && mode!=7)||!contact[f])return;
#else
        if(mode<3 || mode>6 || !contact[f])return;
#endif
        double scale=1.;const double mu=config[16];
#ifdef MCP_CHAIN
        if(mode==7){
            // Fore-aft trial from the measured IMU attitude, bounded within the planned cone.
            double yaw=atan2(2*(q[3]*q[6]+q[4]*q[5]),1.-2*(q[5]*q[5]+q[6]*q[6]));
            d[f][2]=.08*bw;
            d[f][0]=.36*d[f][2]*cos(yaw);d[f][1]=.36*d[f][2]*sin(yaw);
        }else
#endif
        if(mode==3){
            // Positive bounded test. Net incremental vertical impulse is intentional.
            d[f][2]=.08*bw;
        }else if(mode==4){
            // Null vector of the three-row [1,x,y] matrix by signed minors.
            double z[4];
            for(int i=0;i<4;i++){
                int set[3],k=0;
                for(int j=0;j<4;j++)if(i!=j)set[k++]=j;
                auto a=pos[set[0]],b=pos[set[1]],c=pos[set[2]];
                z[i]=(i%2?-1.:1.)*((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]));
            }
            if(abs(z[f])<1.e-6)return;
            for(int i=0;i<4;i++){
                if(!contact[i])return;
                d[i][2]=.08*bw*z[i]/z[f];
                scale=min(scale,.08*bw/max(1.e-12,abs(d[i][2])));
            }
        }else{
            if(!contact[g])return;
            double dx=pos[f][0]-pos[g][0],dy=pos[f][1]-pos[g][1],length=hypot(dx,dy);
            if(length<.05)return;
            double direction=(mode==5?1.:-1.);
            d[f][0]=.055*bw*dx/length*direction;d[f][1]=.055*bw*dy/length*direction;
            d[g][0]=-d[f][0];d[g][1]=-d[f][1];
        }
        e[161]=1.;
        for(int i=0;i<4;i++){
            auto b=force[i],s=d[i];
            double h=hypot(b[0],b[1]);
            if(s[2]>0.)scale=min(scale,(180.-b[2])/s[2]);
            if(s[2]<0.)scale=min(scale,(b[2]-h/mu)/(-s[2]));
            double a=s[0]*s[0]+s[1]*s[1];
#ifdef MCP_CHAIN
            // A vector inside the same convex cone preserves membership under addition.
            if(a>1.e-14 && sqrt(a)<=mu*s[2])a=0.;
#endif
            if(a>1.e-14){
                // Intersect the line segment with the planned friction disk.
                double l=b[0]*s[0]+b[1]*s[1],c=max(0.,mu*mu*b[2]*b[2]-h*h);
                scale=min(scale,(-l+sqrt(l*l+a*c))/a);
            }
            for(int k=0;k<12;k++)for(int ax=0;ax<3;ax++)
                corr[k]-=J[i][18*ax+6+k]*s[ax];
        }
        e[162]=clamp(scale,0.,1.);
        for(int k=0;k<12;k++){
            double speed=v[6+k],angle=q[7+k];
            double motor=config[10]*tanh(speed*5)*m->dof_frictionloss[6+k];
            double prior=tau[6+k]+motor;
            double low=max(m->actuator_forcerange[2*k],60*(m->actuator_ctrlrange[2*k]+1e-6-angle)-5*speed);
            double high=min(m->actuator_forcerange[2*k+1],60*(m->actuator_ctrlrange[2*k+1]-1e-6-angle)-5*speed);
            if(corr[k]>1.e-12)scale=min(scale,(high-prior)/corr[k]);
            if(corr[k]<-1.e-12)scale=min(scale,(prior-low)/(-corr[k]));
        }
        scale=clamp(scale,0.,1.);e[163]=scale;
        for(int i=0;i<4;i++)for(int ax=0;ax<3;ax++){
            force[i][ax]+=scale*d[i][ax];
            e[148+3*i+ax]=scale*d[i][ax];
        }
        for(int k=0;k<12;k++)tau[6+k]+=scale*corr[k];
    }
};
