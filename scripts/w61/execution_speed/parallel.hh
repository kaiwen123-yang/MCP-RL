// Parallelize independent world columns within one collector and physics tick.
// Apply every accepted force, diagnostic maximum and first failure in the original order.
#include <omp.h>
#include <vector>
static thread_local int column_workers=1;
static thread_local uint64_t parallel_ticks=0;
extern "C" void w61_column_workers(int count){column_workers=std::clamp(count,1,3);}
extern "C" uint64_t w61_parallel_ticks(){return parallel_ticks;}
struct ColumnResult {double x[6],err;bool active,failed;};

extern "C" int w60_step(const Model* m,int n,const double* prev,const double* normal,double dt,const uint8_t* fixed,double* out){
    w61_exact::Scope scope;
    return serial_w60_step(m,n,prev,normal,dt,fixed,out);
}

extern "C" int w60_packet(const Model* m,int n,int ticks,const double* dt,const double* normal,const double* area,
                          const int32_t* owner,double gamma,double* row,uint8_t* settled,uint8_t* loaded,
                          double* foot_force,double* diagnostics){
    if(column_workers==1 || n<16)
        return serial_w60_packet(m,n,ticks,dt,normal,area,owner,gamma,row,settled,loaded,foot_force,diagnostics);
    const auto* caller=&w61_exact::cache;
    const uint64_t epoch=caller->generation;
    const bool use_cache=caller->active;
    static thread_local std::vector<ColumnResult> temp;
    temp.resize(n);
    auto* output=temp.data();
    for(int k=0;k<ticks;k++){
        ++parallel_ticks;
        #pragma omp parallel num_threads(column_workers)
        {
            const bool helper=omp_get_thread_num()!=0;
            if(helper){
                static thread_local const void* last_caller=nullptr;
                static thread_local uint64_t last_epoch=0;
                if(last_caller!=caller || last_epoch!=epoch){
                    ++w61_exact::cache.generation; last_caller=caller;last_epoch=epoch;
                }
                w61_exact::cache.active=use_cache;
            }
            #pragma omp for schedule(static)
            for(int i=0;i<n;++i){
                const int j=k*n+i;
                const double* x=row+6*i;
                auto& r=output[i];
                std::copy_n(x,6,r.x);r.err=0.;r.active=false;r.failed=false;
                if(!settled[i]){
                    r.err=mixed(*m,x,0.,dt[k],false,r.x,r.x+4);
                    if(!accepted(r.err,r.x,r.x+4)){r.failed=true;continue;}
                }
                if(normal[j]<=r.x[0]){
                    double choice[6];
                    double err=mixed(*m,x,normal[j],dt[k],true,choice,choice+4);
                    if(!accepted(err,choice,choice+4)){r.err=err;r.failed=true;continue;}
                    r.err=std::max(r.err,err);r.active=choice[4]<0;
                    if(r.active)std::copy_n(choice,6,r.x);
                }
            }
            if(helper)w61_exact::cache.active=false;
        }
        double* stats=diagnostics+4*k;
        for(int i=0;i<n;++i){
            const int j=k*n+i;double* x=row+6*i;auto& z=output[i];
            if(z.failed){stats[3]=z.err;return j;}
            settled[i]=!z.active && std::equal(x,x+4,z.x);
            loaded[i]=z.active;
            if(z.active)foot_force[4*k+owner[j]]-=z.x[4]*1e6*gamma*area[j];
            stats[0]=std::max({stats[0],std::abs(z.x[0]),std::abs(z.x[1])});
            stats[1]=std::max({stats[1],std::abs(z.x[4]),std::abs(z.x[5])});
            stats[2]=std::max({stats[2],std::abs(z.x[0]-x[0])/dt[k],std::abs(z.x[1]-x[1])/dt[k]});
            stats[3]=std::max(stats[3],z.err);std::copy_n(z.x,6,x);
        }
    }
    return -1;
}
