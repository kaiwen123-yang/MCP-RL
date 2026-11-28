// A world column has no contact with another column inside the ten recorded
// substeps. Reconstruct the original row-ordered force reductions afterwards.
#include <omp.h>
#include <optional>
struct ColumnHistory { double x[6],err; bool loaded,settled,bad; };
static thread_local int history_workers=1;
extern "C" void w61_column_workers(int n){history_workers=std::clamp(n,1,3);}
extern "C" int w60_step(const Model* m,int n,const double* prev,const double* normal,double dt,const uint8_t* fixed,double* out){
    w61_exact::Scope scope;
    return original_step(m,n,prev,normal,dt,fixed,out);
}

static void simulate_history(const Model* model,int n,int ticks,const double* dt,const double* normal,
        const double* state,const uint8_t* settled,ColumnHistory* paths,int workers){
    #pragma omp parallel num_threads(workers)
    {
        std::optional<w61_exact::Scope> private_cache;
        if(omp_get_thread_num()!=0)private_cache.emplace();
        const int group=omp_get_thread_num(),groups=omp_get_num_threads();
        const int begin=n*group/groups,end=n*(group+1)/groups;
        for(int k=0;k<ticks;++k){
            for(int i=begin;i<end;++i){
                int j=k*n+i;auto& r=paths[j];
                if(k && paths[j-n].bad){r.bad=true;continue;}
                const double* x=k?paths[j-n].x:state+6*i;
                bool was_settled=k?paths[j-n].settled:bool(settled[i]);
                r.err=0.;r.loaded=false;r.bad=false;
                std::copy_n(x,6,r.x);
                if(!was_settled){
                    r.err=mixed(*model,x,0.,dt[k],false,r.x,r.x+4);
                    if(!accepted(r.err,r.x,r.x+4)){r.bad=true;continue;}
                }
                if(normal[j]<=r.x[0]){
                    double trial[6];
                    double err=mixed(*model,x,normal[j],dt[k],true,trial,trial+4);
                    if(!accepted(err,trial,trial+4)){r.err=err;r.bad=true;continue;}
                    r.err=std::max(r.err,err);r.loaded=trial[4]<0.;
                    if(r.loaded)std::copy_n(trial,6,r.x);
                }
                r.settled=!r.loaded && std::equal(x,x+4,r.x);
            }
        }
    }
}

extern "C" int w57_packet(const Model* model,int n,int ticks,const double* dt,const double* normal,const double* areas,
        const int32_t* owners,double gamma,double* state,uint8_t* settled,uint8_t* loaded,double* forces,double* stats,
        uint8_t* active_trace,int correct,const double* measured,double* diagnostics){
    if(history_workers==1 || n<48 || ticks<2)
        return original_packet(model,n,ticks,dt,normal,areas,owners,gamma,state,settled,loaded,forces,stats,active_trace,correct,measured,diagnostics);
    w61_exact::Scope scope;
    const double packet_dt=std::accumulate(dt,dt+ticks,0.);
    static thread_local std::vector<ColumnHistory> paths;
    paths.resize(size_t(n)*ticks);
    simulate_history(model,n,ticks,dt,normal,state,settled,paths.data(),history_workers);
    for(int k=0;k<ticks;++k){
        const double* boundary=normal+k*n;const double* area=areas+k*n;const auto* owner=owners+k*n;
        double* f=forces+4*k;const bool assimilate=correct && k==ticks-1;
        std::vector<double> before;std::vector<uint8_t> was_loaded;
        if(assimilate){before.assign(state,state+6*n);was_loaded.assign(loaded,loaded+n);}
        double* diag=stats+4*k;
        for(int i=0;i<n;++i){
            const int j=k*n+i;const auto& r=paths[j];double* x=state+6*i;
            if(r.bad){diag[3]=r.err;return j;}
            settled[i]=r.settled;loaded[i]=r.loaded;
            if(r.loaded)f[owner[i]]-=r.x[4]*1e6*gamma*area[i];
            diag[0]=std::max({diag[0],std::abs(r.x[0]),std::abs(r.x[1])});
            diag[1]=std::max({diag[1],std::abs(r.x[4]),std::abs(r.x[5])});
            diag[2]=std::max({diag[2],std::abs(r.x[0]-x[0])/dt[k],std::abs(r.x[1]-x[1])/dt[k]});
            diag[3]=std::max(diag[3],r.err);std::copy_n(r.x,6,x);
        }
        // The original final measured-load correction and ledger copy follow verbatim.
#include "ordered_correction.inc"
