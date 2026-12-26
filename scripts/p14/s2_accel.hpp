// Update the contact gate with the pre-command accelerometer innovation.
// A prior force profile plus three measured components does not identify every foot.
#pragma once
struct AccelCorrection {
    double last[16]{};
    void correct(RobotSensors& obs,const double* previous,const double*acc,const double*quat,
                 const double* options,int t,double*e){
        auto m=obs.model.get();auto d=obs.data.get();
        // Same joint configuration, gyro and body orientation, previous actuator target,
        // but no terrain contact. This forward pass has no runtime hidden state input.
        copy_n(previous,12,d->ctrl);
        mj_forward(m,d);
        double y[3],delta[3],Jimu[54],inv[54],G[3][12]{},prior[12]{},weight[12]{};
        mj_jacSite(m,d,Jimu,nullptr,0);
        mj_solveM(m,d,inv,Jimu,3);
        for(int k=0;k<3;k++)delta[k]=acc[k]-d->sensordata[72+k]+options[6]*(k==2?.5:(k==0?1.:-1.));
        mju_rotVecQuat(y,delta,quat);
        for(int f=0;f<4;f++){
            const int geom=feet[f];
            double xyz[3],J[54];copy_n(d->geom_xpos+3*geom,3,xyz);
            xyz[2]-=.022;
            mj_jac(m,d,J,nullptr,xyz,m->geom_bodyid[geom]);
            double n=e[4+f];
            for(int j=0;j<3;j++){
                int col=f*3+j;
                prior[col]=j==2?n:clamp(e[168+col],-.55*n,.55*n);
                weight[col]=(.024+clamp(n/28.,0.,1.))*(j==2?1.:.16);
                for(int k=0;k<3;k++)G[k][col]=mju_dot(inv+18*k,J+18*j,18);
            }
        }
        double B[9]{},u[3],rhs[3];
        for(int k=0;k<3;k++){
            rhs[k]=y[k]-mju_dot(G[k],prior,12);
            for(int j=0;j<3;j++)for(int c=0;c<12;c++)B[3*k+j]+=G[k][c]*weight[c]*G[j][c];
            B[4*k]+=options[11]*options[11];
        }
        mju_cholFactor(B,3,1.e-12);mju_cholSolve(u,B,rhs,3);
        double temp[16]{};
        for(int f=0;f<4;f++){
            const int z=f*3+2;
            double v=0.;
            for(int j=0;j<3;j++)v+=weight[z]*G[j][z]*u[j];
            temp[f]=max(0.,prior[z]+v);
            // Only the gate can be vetoed. No load is created for a previously unloaded foot.
            temp[4+f]=min(prior[z],temp[f]);
        }
        copy_n(rhs,3,temp+8);copy_n(y,3,temp+11);
        temp[14]=mju_norm3(rhs);temp[15]=t;
#ifdef MCP_CROSS
        copy_n(options[12]>.5 && t?last:temp,16,e+224);
#else
        copy_n(options[12]>.5 && t?last:temp,16,e+192);
#endif
        copy_n(temp,16,last);
    }
};
