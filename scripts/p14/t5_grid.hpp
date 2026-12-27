// T5 changes the hidden cell lookup only. Never pass a grid index to the actor.
static thread_local int t5_pitch=120,t5_x=0,t5_y=0;
extern "C" void t5_set(int pitch,int x,int y){t5_pitch=pitch;t5_x=x;t5_y=y;}
static void bin(double dx,double y,int&ix,int&iy){
    double step=t5_pitch==120?.12:.06;
    ix=int(floor(dx/step+.5*t5_x));
    // Keep world y=0 on a boundary for phase zero, as in the original 120 mm grid.
    iy=int(floor((y+1.2)/step+.5*t5_y))+width/2-(t5_pitch==120?10:20);
}
extern "C" void t5_bin(double dx,double y,int*ix,int*iy){bin(dx,y,*ix,*iy);}
