"""CPU-only orthographic replay of stored project Go2 mesh transforms."""
from pathlib import Path
import os
import hashlib
import mujoco as mj
from numba import njit
import numpy as np
import cv2

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
WIDTH,HEIGHT=676,362
SS=2
SCALE=595*SS
XML_SHA='31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a'


@njit(cache=False)
def shade(pic,depth,pts,tri,transform,offset,albedo):
    """Vertex projection, two-sided Z buffer and face lighting. No integration."""
    p=np.empty_like(pts)
    for i in range(len(p)):
        for j in range(3):
            p[i,j]=pts[i,0]*transform[j,0]+pts[i,1]*transform[j,1]+pts[i,2]*transform[j,2]+offset[j]
    for face in tri:
        a,b,c=face[0],face[1],face[2]
        x,y,z=p[a,0],p[a,1],p[a,2]
        u,v,w=p[b,0],p[b,1],p[b,2]
        l,m,n=p[c,0],p[c,1],p[c,2]
        dx,dy,dz=u-x,v-y,w-z
        ex,ey,ez=l-x,m-y,n-z
        proj=dx*ey-dy*ex
        if abs(proj)<.002:
            continue
        x0,x1=max(0,int(np.ceil(min(x,u,l)))),min(pic.shape[1]-1,int(np.floor(max(x,u,l))))
        y0,y1=max(0,int(np.ceil(min(y,v,m)))),min(pic.shape[0]-1,int(np.floor(max(y,v,m))))
        if x0>x1 or y0>y1:
            continue
        nx,ny,nz=dy*ez-dz*ey,dz*ex-dx*ez,proj
        length=np.sqrt(nx*nx+ny*ny+nz*nz)
        scale=(1. if nz>0 else -1.)/length
        nx*=scale;ny*=scale;nz*=scale
        key=max(0.,-.33*nx-.82*ny+.46*nz)
        fill=max(0.,.8*nx-.1*ny+.59*nz)
        highlight=max(0.,-.20*nx-.48*ny+.854*nz)**14
        lum=.53+.47*key+.10*fill-.09*ny
        spec=30*highlight+12*(1-nz)**4
        r=min(255.,lum*albedo[0]+spec)
        g=min(255.,lum*albedo[1]+spec)
        b0=min(255.,lum*albedo[2]+spec)
        inv=1./proj
        for iy in range(y0,y1+1):
            for ix in range(x0,x1+1):
                s=((ix-x)*ey-(iy-y)*ex)*inv
                if s<0 or s>1:
                    continue
                t=(dx*(iy-y)-dy*(ix-x))*inv
                if t<0 or s+t>1:
                    continue
                zz=z+s*dz+t*ez
                if zz>depth[iy,ix]:
                    depth[iy,ix]=zz
                    pic[iy,ix,0]=r
                    pic[iy,ix,1]=g
                    pic[iy,ix,2]=b0


class Replay:
    def __init__(self, project):
        project=Path(project).resolve()
        xml=(project/'G1-project-go2.xml').read_bytes()
        assert hashlib.sha256(xml).hexdigest()==XML_SHA
        xml=xml.decode().replace('/root/autodl-tmp/MCP-RL/work/assets/go2/assets/','assets/')
        assets={'assets/'+fn.name:fn.read_bytes() for fn in (project/'assets').glob('*.obj')}
        self.model=M=mj.MjModel.from_xml_string(xml,assets=assets)
        assert M.nq==19 and M.nv==18
        self.data=mj.MjData(M)
        # Display palette only, no collision proxy geometry.
        colors={'metal':[164,181,191],'black':[38,47,59],'white':[223,232,239],'gray':[123,144,165]}
        self.parts=[]
        for g in range(M.ngeom):
            if M.geom_type[g]!=mj.mjtGeom.mjGEOM_MESH:continue
            K=M.geom_dataid[g]
            R=np.empty(9)
            mj.mju_quat2Mat(R,M.geom_quat[g])
            j=M.mesh_vertadr[K]; k=M.mesh_faceadr[K]
            points=M.mesh_vert[j:j+M.mesh_vertnum[K]]
            triangles=M.mesh_face[k:k+M.mesh_facenum[K]]
            basepoints=(points@R.reshape(3,3).T+M.geom_pos[g]).astype(np.float32)
            name=M.material(M.geom_matid[g]).name
            self.parts.append((M.geom_bodyid[g],np.ascontiguousarray(basepoints),triangles,np.asarray(colors[name]),K==15))
        assert len(self.parts)==33
        self.depth=np.empty((HEIGHT*SS,WIDTH*SS),np.float32)
        shade(np.zeros((3,3,3),np.uint8),self.depth,self.parts[0][1],self.parts[0][2],
              np.eye(3),np.zeros(3),self.parts[0][3])

    def view(self, heading_deg):
        yaw=np.deg2rad(heading_deg)
        el=np.deg2rad(15.)
        R=np.array([np.cos(yaw),np.sin(yaw),0])
        V=np.array([np.sin(yaw),-np.cos(yaw),0])
        Z=np.array([0,0,1])
        self.proj=np.stack((R,V*np.sin(el)-Z*np.cos(el),V*np.cos(el)+Z*np.sin(el)))*SCALE
        self.origin=np.array([WIDTH*.5,HEIGHT*.827,0])*SS
        self.bg=np.zeros((HEIGHT*SS,WIDTH*SS,3),np.uint8)
        self.bg[:]=np.linspace([215,225,232],[241,245,248],HEIGHT*SS)[:,None,:]

    def draw(self,pose):
        d=self.data
        d.qpos[:]=pose[:19]
        mj.mj_kinematics(self.model,d)
        origin=self.origin-self.proj[:,:2]@pose[:2]
        frame=self.bg.copy()
        for axis in (0,1):
            center=round(pose[axis]*5)
            for j in range(center-10,center+11):
                pp=origin[:2]+self.proj[:2,axis]*(j/5.)
                line=self.proj[:2,1-axis]*7
                cv2.line(frame,tuple(np.rint(pp-line).astype(int)),tuple(np.rint(pp+line).astype(int)),
                         (192,204,214) if j%5==0 else (205,216,225),SS,cv2.LINE_AA)
        # Soft contact shadows projected from the logged trunk and foot mesh positions.
        xy=(WIDTH*SS//2,int(self.origin[1]))
        cv2.ellipse(frame,xy,(int(SCALE*.25),int(SCALE*.046)),0,0,360,(188,199,211),-1,cv2.LINE_AA)
        for body,verts,tri,rgb,foot in self.parts:
            if not foot:continue
            pos=d.xmat[body].reshape((3,3))@verts[0]+d.xpos[body]
            uv=origin[:2]+self.proj[:2,:2]@pos[:2]
            cv2.ellipse(frame,tuple(np.rint(uv).astype(int)),(int(SCALE*.036),int(SCALE*.011)),0,0,360,(153,174,192),-1,cv2.LINE_AA)
        self.depth.fill(-1e8)
        for body,verts,tri,rgb,foot in self.parts:
            transform=self.proj@d.xmat[body].reshape((3,3))
            offset=np.ascontiguousarray(origin+self.proj@d.xpos[body])
            shade(frame,self.depth,verts,tri,transform,offset,rgb)
        return cv2.resize(frame,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
