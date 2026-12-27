// Inside support_world; diagnostics for the ambiguity of non-foot contact in a depression.
// Keep a non-foot collision terminal whenever the surface intersects the lower leg.
static thread_local int relief_mode=0;
static thread_local double origin_time=0.;
static mjfCollision box_stock=nullptr;
extern "C" void set_relief(int m) {relief_mode=m;}
static int deformed_box(const mjModel*,const mjData*,mjContact*,int,int,mjtNum);
