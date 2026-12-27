// Included inside Patch only for T4. The actor cannot read these counters.
int contributor[cols*width]{}, booking[4]{}, multiplicity[cols*width]{};
double at[cols*width]{}, exit_at[cols*width]{}, dab_x[cols*width]{}, dab_y[cols*width]{};
int count=0;
double since()const{return plant->time-t4_origin;}
void release_foot(int f){
    if(id[f]>=0)exit_at[id[f]]=since();
    booking[f]=0;
}
void book(int f,const double*x){
    int cell=id[f],last_leg=contributor[cell]-1;
    bool busy=false;for(int g=0;g<4;g++)busy|=(g!=f&&id[g]==cell);
    double original=offset[cell];
    double delay=max(0.,since()-exit_at[cell]);
    double radius=hypot(x[0]-dab_x[cell],x[1]-dab_y[cell]);
    if(!busy && original>0. && last_leg>=0){
        if((t4_mode==1&&last_leg!=f)||(t4_mode==2&&radius>=.044))offset[cell]=0.;
        if(t4_mode==3)offset[cell]*=exp(-delay/.5);
        if(offset[cell]!=original)last[cell]=0.;
    }
    if(count>=511){t4_trace[1]=1.;return;}
    booking[f]=++count;t4_trace[0]=count;
    auto u=t4_trace+24*count;
    u[0]=round(since()/m->opt.timestep);u[1]=f;u[2]=cell;u[3]=last_leg;u[4]=original;
    u[5]=offset[cell];u[6]=busy;u[7]=delay;u[8]=since()-at[cell];u[9]=radius;
    u[10]=x[0];u[11]=x[1];u[12]=dab_x[cell];u[13]=dab_y[cell];
    u[14]=-1.;u[19]=exit_at[cell];u[21]=multiplicity[cell];
}
void history_load(int f,double load,double growth,const double*all_load){
    int cell=id[f];
    if(cell<0||booking[f]==0)return;
    auto u=t4_trace+24*booking[f];
    const double*x=plant->geom_xpos+3*feet[f];
    if(load>=15. && u[14]<0.){
        u[14]=round(since()/m->opt.timestep)-1.;
        u[15]=x[0];u[16]=x[1];u[17]=hypot(x[0]-u[12],x[1]-u[13]);
    }
    u[18]=max(u[18],load);
    u[20]+=load*m->opt.timestep;
    if(growth>0. && load>0.){
        multiplicity[cell]=0;
        for(int j=0;j<4;j++)multiplicity[cell]+=int(id[j]==cell && all_load[j]>0.);
        contributor[cell]=f+1;at[cell]=since();
        dab_x[cell]=x[0];dab_y[cell]=x[1];
    }
}
