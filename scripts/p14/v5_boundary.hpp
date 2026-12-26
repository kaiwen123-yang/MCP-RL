// Included inside Patch in the conditional V5 precision check. The original plant is unchanged.
// The only affected constraints are vertical plane/sphere elliptic-contact normals.
int variant=0;
double last[cols*width]{},rate[4]{},worst=0.,scalePeak=0.,postError=0.;
int probes=0,stepsWithRate=0,invalid=0;
mjfGeneric previous=nullptr;
#ifdef MCP_POLISH
int extra_sweeps=0;
double default_tolerance=0.,default_ls_tolerance=0.;
void restore_precision(){
    m->opt.tolerance=default_tolerance;
    m->opt.ls_tolerance=default_ls_tolerance;
}
#endif
static void relative(const mjModel*model,mjData*d){
    if(active && active->previous)active->previous(model,d);
    if(!active||active->plant!=d||active->m!=model)return;
    active->evaluate(d);
}
void evaluate(mjData*d){
    fill_n(rate,4,0.);if(!variant||maxsink<=0.||compliance<=0.)return;
    // Coalesce force for each physical cell. The controller has no access to this scope.
    int member[4]{},cell[4]{},adr[4]{},group[4]{},n=0,groups=0;
    double old[4]{},vel[4]{},damping[4]{},bound[4]{},speed[4]{};
    for(int j=0;j<d->ncon;j++){
        const auto&c=d->contact[j];
        if(min(c.geom1,c.geom2)!=0||c.efc_address<0)continue;
        int geom=max(c.geom1,c.geom2),f=0;
        while(f<4 && feet[f]!=geom)f++;
        if(f==4||id[f]<0||offset[id[f]]>=maxsink)continue;
        if(n==4||c.dim!=3||abs(c.frame[2])<.999999||c.geom1!=0||
             d->efc_type[c.efc_address]!=mjCNSTR_CONTACT_ELLIPTIC){invalid=1;continue;}
        int k=0;while(k<groups&&cell[k]!=id[f])k++;
        if(k==groups){cell[groups++]=id[f];bound[k]=min(.36,(maxsink-offset[id[f]])/m->opt.timestep);}
        int row=c.efc_address;
        member[n]=f;adr[n]=row;group[n]=k;old[n]=d->efc_aref[row];vel[n]=d->efc_vel[row];
        damping[n]=d->efc_KBIP[4*row+1];
        if(!(damping[n]>0.))invalid=2;
        n++;
    }
    if(n==0||invalid)return;
    auto apply=[&](){
        for(int j=0;j<n;j++){
            int row=adr[j];double v=speed[group[j]];
            d->efc_vel[row]=vel[j]+v;
            d->efc_aref[row]=old[j]-damping[j]*v;
        }
    };
    if(variant==1){
        for(int k=0;k<groups;k++)speed[k]=min(bound[k],last[cell[k]]);
    }else{
        if(m->nv!=18||m->na!=0){invalid=3;return;}
        double warm[18],accel[18];copy_n(d->qacc_warmstart,18,warm);copy_n(d->qacc,18,accel);
        mj_fwdActuation(m,d);mj_fwdAcceleration(m,d);
        auto solve=[&](){
            apply();copy_n(warm,18,d->qacc_warmstart);copy_n(accel,18,d->qacc);
            mj_fwdConstraint(m,d);probes++;
        };
        auto target=[&](int k){
            double load=0.;
            for(int j=0;j<n;j++)if(group[j]==k)load+=d->efc_force[adr[j]];
#ifdef MCP_WALKWAY
            double onset=capacity+hardening*offset[cell[k]];
#else
            double onset=capacity;
#endif
            return clamp(compliance*(load-onset),0.,bound[k]);
        };
        solve();
        // variant 3 does the same preview with v=0. No changed state or predictor.
        if(variant==2){
            double error=0.;
            for(int k=0;k<groups;k++)error=max(error,abs(speed[k]-target(k)));
#ifdef MCP_POLISH
            bool difficult=false;
            for(int sweep=0;error>2.e-6 && sweep<60;sweep++){
                if(sweep==10){
                    if(error<=1.e-5)break; // bit-for-bit original stopping decision below the registered cutoff
                    // Tighten only the current constrained solve, including its final evaluation.
                    m->opt.tolerance=min(m->opt.tolerance,1.e-12);
                    m->opt.ls_tolerance=min(m->opt.ls_tolerance,1.e-5);
                    difficult=true;
                    solve();
                    error=0.;
                    for(int k=0;k<groups;k++)error=max(error,abs(speed[k]-target(k)));
                    if(error<=2.e-6){extra_sweeps++;break;}
                }
                if(difficult)extra_sweeps++;
#else
            for(int sweep=0;error>2.e-6 && sweep<10;sweep++){
#endif
                for(int k=0;k<groups;k++){
                    if(abs(speed[k]-target(k))<=1.e-6)continue;
                    double low=0.,high=bound[k];
                    speed[k]=0.;solve();
                    if(target(k)<=1.e-7)continue;
                    speed[k]=high;solve();
                    if(high-target(k)<=1.e-7)continue;
                    for(int pass=0;pass<25;pass++){
                        speed[k]=.5*(low+high);solve();
                        double residual=speed[k]-target(k);
                        if(abs(residual)<=1.e-7)break;
                        if(residual>0)high=speed[k];else low=speed[k];
                    }
                }
                error=0.;
                for(int k=0;k<groups;k++)error=max(error,abs(speed[k]-target(k)));
            }
            worst=max(worst,error);
        }
        copy_n(warm,18,d->qacc_warmstart);copy_n(accel,18,d->qacc);
    }
    apply();
    for(int j=0;j<n;j++){
        double v=speed[group[j]];
        rate[member[j]]=v;
        scalePeak=max(scalePeak,damping[j]*v);
        if(v>0.)stepsWithRate++;
    }
}
