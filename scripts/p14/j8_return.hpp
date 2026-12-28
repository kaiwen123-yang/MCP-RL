// One common feasible set. Predict moment arms at the midpoint of the next
// support interval under constant estimated translation and fixed local foot sites.
// Keep existing C6 permission, original low-level rechecks and torque limits.
static void effort_return(const Return& initial,const mjData*d,double* values){
    const double* R=d->xmat+9;
    double *log=j8::costs+j8::index*6*6;
    for(int j=0;j<6;j++){
        Return next=initial;
        const double dt=.5*(duration(j)+overlap(j))+(j>=4?.022:0.);
        const double delta[3]={dt*d->qvel[0],dt*d->qvel[1],0.};
        for(int axis=0;axis<3;axis++){
            double e[3]={R[axis],R[3+axis],R[6+axis]},shift[3];
            mju_cross(shift,e,delta);
            for(int k=0;k<12;k++)next.A[3+axis][k]-=shift[k%3]/.23;
        }
        double after[4],backup[4];
        next.solve(j,false,after);next.solve(j,true,backup);
        double *z=values+j*8,*row=log+6*j;
        // Penalize increased task residual, not rating dispersion itself.
        // A later release also needs a feasible retained-support interval.
        const double stance=max(0.,after[0]-z[0]);
        const double retained=max(0.,backup[0]-z[3]);
        const double support=max(0.,.10-after[2]);
        const double shortfall=stance+support+(j>=4?retained:0.);
        row[0]=z[7];row[1]=after[0];row[2]=backup[0];row[3]=after[2];
        row[4]=shortfall;row[5]=dt;
        if(j8::projected)z[7]+=shortfall;
    }
}
