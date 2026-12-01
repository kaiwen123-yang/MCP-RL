// Cache only outputs of the frozen, deterministic FP64 pure function.
// Cache identity includes the complete model bytes, four prior state values,
// prescribed normal boundary, dt and boundary kind. No force/ledger reduction changes.
#include <array>
#include <cstdint>
#include <cstring>

namespace w62_memo {
constexpr unsigned kSets = 8192;
struct Entry {
    uint64_t generation{};
    std::array<uint64_t,7> key{};
    double state[4]{}, stress[2]{}, residual{};
};
struct Table {
    Entry entries[kSets][2]{};
    uint8_t victim[kSets]{};
    Model model{};
    unsigned depth{};
    uint64_t generation{}, hits{}, misses{}, calls{};
};
static thread_local Table table;
struct Scope {
    explicit Scope(const Model& m) {
        auto& c=table;
        if (c.depth++==0 && (c.generation==0 || std::memcmp(&m,&c.model,sizeof(Model))!=0)) {
            std::memcpy(&c.model,&m,sizeof(Model)); ++c.generation;
        }
    }
    ~Scope(){--table.depth;}
};
static inline unsigned set_index(const std::array<uint64_t,7>& key) {
    uint64_t h=0x9e3779b97f4a7c15ULL;
    for(auto v:key){h^=v;h=(h<<19 | h>>45)*0x9ddfea08eb382d69ULL;}
    return static_cast<unsigned>((h^(h>>32))&(kSets-1));
}
}

static inline double mixed(const Model& m,const double* prev,double normal,double dt,
                           bool fixed,double* next,double* stress) {
    using namespace w62_memo;
    auto& c=table;
    if (!c.depth) return original_mixed(m,prev,normal,dt,fixed,next,stress);
    ++c.calls;
    std::array<uint64_t,7> key;
    std::memcpy(key.data(),prev,4*sizeof(double));
    std::memcpy(&key[4],&normal,sizeof(double));std::memcpy(&key[5],&dt,sizeof(double));
    key[6]=fixed;
    const unsigned i=set_index(key);
    for(unsigned j=0;j<2;++j){
        const auto& e=c.entries[i][j];
        if (e.generation==c.generation && e.key==key) {
            std::memcpy(next,e.state,sizeof(e.state));std::memcpy(stress,e.stress,sizeof(e.stress));
            ++c.hits;c.victim[i]=1-j;return e.residual;
        }
    }
    ++c.misses;
    const double error=original_mixed(m,prev,normal,dt,fixed,next,stress);
    if (std::isfinite(error) && error<=1.e-7 &&
        std::all_of(next,next+4,[](double v){return std::isfinite(v);}) &&
        std::all_of(stress,stress+2,[](double v){return std::isfinite(v);})) {
        unsigned j=c.victim[i];
        if (c.entries[i][0].generation!=c.generation)j=0;
        else if(c.entries[i][1].generation!=c.generation)j=1;
        auto& e=c.entries[i][j];e.key=key;e.generation=c.generation;e.residual=error;
        std::memcpy(e.state,next,sizeof(e.state));std::memcpy(e.stress,stress,sizeof(e.stress));
        c.victim[i]=1-j;
    }
    return error;
}

extern "C" void w62_cache_totals(uint64_t* out){
    out[0]=w62_memo::table.calls;out[1]=w62_memo::table.hits;out[2]=w62_memo::table.misses;
    out[3]=w62_memo::table.generation;out[4]=sizeof(w62_memo::Table);
}
