// Recompute kinematics and whole-robot momentum from logs. No mj_step or mj_forward.
#include <mujoco/mujoco.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int project(const char *xml, int n, const float *q, const float *v, float *out) {
    char msg[1024] = {0};
    mjModel *m = mj_loadXML(xml, NULL, msg, sizeof msg);
    if (!m) { fprintf(stderr, "%s\n", msg); return 1; }
    int base = mj_name2id(m, mjOBJ_BODY, "trunk");
    const char *names[] = {"FL_foot","FR_foot","RL_foot","RR_foot"};
    int feet[4];
    for (int j=0; j<4; ++j) {
        feet[j] = mj_name2id(m, mjOBJ_BODY, names[j]);
        if (feet[j]<1) { mj_deleteModel(m); return 2; }
    }
    if (m->nq!=19 || m->nv!=18 || base!=1 || fabs(m->body_subtreemass[base]-15.206408)>1.e-6) {
        mj_deleteModel(m); return 3;
    }
    mjData *d = mj_makeData(m);
    if (!d) { mj_deleteModel(m); return 4; }
    for (int t=0; t<n; ++t) {
        for (int j=0; j<19; ++j) d->qpos[j]=q[t*19+j];
        for (int j=0; j<18; ++j) d->qvel[j]=v[t*18+j];
        mj_normalizeQuat(m,d->qpos);
        mj_kinematics(m,d);
        mj_comPos(m,d);
        mj_comVel(m,d);
        mj_subtreeVel(m,d);
        float *o=out+24*t;
        for (int j=0; j<3; ++j) {
            o[j]=d->subtree_com[3*base+j];
            o[3+j]=d->subtree_linvel[3*base+j];
            o[6+j]=d->subtree_angmom[3*base+j];
            o[9+j]=d->xipos[3*base+j];
            for (int k=0; k<4; ++k) o[12+3*k+j]=d->xpos[3*feet[k]+j];
        }
    }
    mj_deleteData(d); mj_deleteModel(m);
    return 0;
}
