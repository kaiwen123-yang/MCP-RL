static int deformed_box(const mjModel*m,const mjData*d,mjContact*c,int a,int b,mjtNum margin) {
    int count=box_stock(m,d,c,a,b,margin);
    if(!count||!active||active->plant!=d||a!=0||!relief_mode||active->maxsink<=0.)return count;
    int leg=0;
    while(leg<4 && m->geom_bodyid[b]!=m->body_parentid[m->geom_bodyid[feet[leg]]])leg++;
    if(leg==4)return count;
    const double*toe=d->geom_xpos+3*feet[leg];
    int n=0;
    for(int k=0;k<count;k++){
        mjContact trial=c[k];
        const double*x=trial.pos;
        int i=int(floor((x[0]-active->x0)/.12)),j=int(floor((x[1]+1.2)/.12))+(width-20)/2;
        bool inside=i>=0&&i<cols&&j>=0&&j<width&&x[0]<active->x1;
        double h=inside?active->offset[i*width+j]:0.;
        if(relief_mode==1 && (hypot(x[0]-toe[0],x[1]-toe[1])>.022 || i*width+j!=active->id[leg]))h=0.;
        if(h>0.){
            auto& q=d4::logval;
            if(!q[25]){q[26]=round((d->time-origin_time)/m->opt.timestep);q[27]=h;q[28]=trial.dist;q[29]=b;}
            ++q[25];q[30]=max(q[30],h);
            if(trial.dist+h>=margin){++q[31];continue;}
            trial.dist+=h;
            trial.pos[2]-=.5*h;
        }
        c[n++]=trial;
    }
    return n;
}
