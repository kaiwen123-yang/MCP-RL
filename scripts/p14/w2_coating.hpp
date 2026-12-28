// Only for MCP_WALKWAY, inside support_world::Patch. No access from RobotSensors.
// (spatial, delta_mu, speed_scale, carry_tau, hardening_N_per_m)
// A horizontal patch uses continuous overlap, whereas a yielding cell retains
// its site while the foot is low (same geometry protocol as P14-V5).
bool spatial=false;
double delta_mu=0.,speed_scale=.1,carry_tau=0.,hardening=0.;
double cover[4]{},film[4]{},effective[4]{},lag_speed[4]{},weight[4]{};
double*record=nullptr;
void walkway(const double*cfg){
    spatial=cfg[0]==1.;
    delta_mu=cfg[1];speed_scale=cfg[2];carry_tau=cfg[3];hardening=cfg[4];
}
// Fraction of a radius 22 mm disk to the right of an infinite edge.
// This is a boundary interpolation, not a contact-patch area estimate.
static double cap(double t){
    t=clamp(t/.022,-1.,1.);
    return .5+(asin(t)+t*sqrt(max(0.,1.-t*t)))/M_PI;
}
void position_friction(int f,const double*x){
    if(spatial){
        cover[f]=clamp(cap(x[0]-x0)-cap(x[0]-x1),0.,1.);
        weight[f]=max(cover[f],film[f]);
        id[f]=weight[f]>0.?0:-1;
    }else{
        cover[f]=weight[f]=id[f]>=0?1.:0.;
    }
    double vel[6];
    mj_objectVelocity(m,plant,mjOBJ_GEOM,feet[f],vel,0);
    lag_speed[f]=hypot(vel[3]-.022*vel[1],vel[4]+.022*vel[0]);
    const double r=lag_speed[f]/speed_scale;
    // Only previously computed kinematics enter friction. No solver look-ahead.
    double target=mu+delta_mu*(r*r/(1.+r*r));
#ifdef MCP_J8
    // Independent second low-traction strip after a hard gap. Plant side only.
    if(j8_ground::left<j8_ground::right && id[f]<0){
        const double h=clamp(cap(x[0]-j8_ground::left)-cap(x[0]-j8_ground::right),0.,1.);
        if(h>0.){cover[f]=weight[f]=h;target=j8_ground::friction;}
    }
#endif
    effective[f]=weight[f]>=1.?target:original_mu[f]+weight[f]*(target-original_mu[f]);
    m->geom_friction[3*feet[f]]=effective[f];
    m->geom_priority[feet[f]]=(id[f]>=0
#ifdef MCP_J8
        || weight[f]>0.
#endif
        )?1:original_priority[f];
}
void record_contact(int f,double F,double shear){
    const double h=m->opt.timestep;
    if(!record)return;
    record[f]    +=h*F*cover[f];
    record[4+f]  +=h*F*weight[f];
    record[8+f]  +=h*F*effective[f];
    record[12+f] +=h*shear*lag_speed[f];
    record[16+f] +=h*(F>15.&&cover[f]>.01);
    record[20+f] +=h*(F>15.&&weight[f]>cover[f]+.01);
    record[24+f] +=h*F;
    record[28+f] +=h*F*abs(effective[f]-original_mu[f]);
}
void drain_film(const double*forces){
    if(!spatial||carry_tau<=0.)return;
    for(int f=0;f<4;f++){
        // Wet a sole under load only; remember loading across swing.
        film[f]*=exp(-m->opt.timestep/carry_tau);
        if(forces[f]>0.)film[f]=max(film[f],cover[f]);
        if(film[f]<1.e-5)film[f]=0.;
    }
}
