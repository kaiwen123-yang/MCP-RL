// Batched W57 M1 packet propagation. Keep original W59 centered Newton code.
// Columns across environments are concatenated, never reduced into one world.
#include "../../s1_w59_m1_gpu.cu"

extern "C" int w63_step_bytes() { return sizeof(Step); }

__global__ void reduce_worlds(int n, int ticks, const int* split, Inputs in,
                             Outputs out, const Step* steps, const int* failures,
                             int* counts) {
    const int w = blockIdx.x;
    const int start = split[w], stop = split[w+1];
    __shared__ int bad;
    if (threadIdx.x==0) {
        int first=INT_MAX;
        for (int i=start;i<stop;i++) first=min(first, failures[i]);
        bad=first;
        out.bad[w]=(first==INT_MAX) ? -1 : first;
        counts[w]=stop-start;
    }
    __syncthreads();
    if (bad!=INT_MAX) return;
    for (int k=threadIdx.x; k<ticks; k+=blockDim.x) {
        double f[4]={}, peak[4]={};
        for (int i=start; i<stop; ++i) {
            const int j=k*n+i;
            const Step& s=steps[j];
            if (s.loaded) f[in.owner[j]]-=s.state[4]*1e6*.025*in.area[j];
            peak[0]=fmax(peak[0],fmax(fabs(s.state[0]),fabs(s.state[1])));
            peak[1]=fmax(peak[1],fmax(fabs(s.state[4]),fabs(s.state[5])));
            peak[2]=fmax(peak[2],s.rate);
            peak[3]=fmax(peak[3],s.err);
        }
        for (int j=0;j<4;j++) {
            out.force[(w*ticks+k)*4+j]=f[j];
            out.stats[(w*ticks+k)*4+j]=peak[j];
        }
    }
    for (int i=start+threadIdx.x; i<stop; i+=blockDim.x) {
        const Step& end=steps[(ticks-1)*n+i];
        const Step& prior=steps[(ticks-2)*n+i];
        for (int j=0;j<6;j++) {
            out.state[6*i+j]=end.state[j];
            out.before_last[6*i+j]=prior.state[j];
        }
        out.loaded[i]=end.loaded;
        out.settled[i]=end.settled;
        out.before_loaded[i]=prior.loaded;
        for (int k=0;k<ticks;k++) out.trace[k*n+i]=steps[k*n+i].loaded;
    }
}

extern "C" int w63_many(cudaStream_t stream, int worlds, int n, const Model* model,
        const int* split, double* dt, double* normal, double* area, int32_t* owner,
        double* state, uint8_t* settled, uint8_t* loaded, void* storage, int* failures,
        double* before, double* force, double* stats, int* bad, uint8_t* was_loaded,
        uint8_t* trace, int* counts) {
    auto* steps=static_cast<Step*>(storage);
    Inputs in{dt,normal,area,state,owner,settled,loaded};
    Outputs out{state,before,force,stats,bad,settled,loaded,was_loaded,trace};
    constexpr int threads=64;
    propagate_columns<<<(8*n+threads-1)/threads,threads,0,stream>>>(model,n,10,in,steps,failures);
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    reduce_worlds<<<worlds,32,0,stream>>>(n,10,split,in,out,steps,failures,counts);
    return cudaGetLastError();
}
