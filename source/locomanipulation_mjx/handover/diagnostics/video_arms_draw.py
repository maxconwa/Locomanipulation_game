"""video_arms_draw.py OUT.mp4 "title|clip.npz" ... : clips of video_arms.py in one picture (2 tiles side by side, 3-4 in two rows), with
the wrist goals. Real time, nothing cut. Wrist error from the drawn poses: the wrist yaw links against the goals in the stance frame."""
import os,sys; sys.path.insert(0,os.getcwd()); os.environ.setdefault("MUJOCO_GL","egl")
import math,numpy as np,mujoco,imageio
from PIL import Image,ImageDraw,ImageFont
from evals.mujoco.sim import mjcf_path
STANCE=float(os.environ.get("STANCE_HEIGHT","0.9798")); out,*args=sys.argv[1:]; W,H,EV=800,600,4
m=mujoco.MjModel.from_xml_path(str(mjcf_path())); m.vis.global_.offwidth,m.vis.global_.offheight=W,H; d=mujoco.MjData(m); R=mujoco.Renderer(m,H,W)
F="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; big,small=(ImageFont.truetype(F,s) if os.path.exists(F) else ImageFont.load_default(s) for s in (22,17)); wrists=[m.body(f"{s}_wrist_yaw_link").id for s in ("left","right")]
C=[]
for a in args:
    title,f=a.split("|"); z=np.load(f); adr=[m.jnt_qposadr[m.joint(str(n)).id] for n in z["names"]]; q=z["qpos"]; w,x,y,s=q[:,3:7].T; yaw=np.arctan2(2*(w*s+x*y),1-2*(y*y+s*s)); v=z["qvel"]; c,n=np.cos(yaw),np.sin(yaw)
    raw=np.c_[c*v[:,0]+n*v[:,1],-n*v[:,0]+c*v[:,1],np.gradient(np.unwrap(yaw))*100]; k=np.ones(50); one=np.convolve(np.ones(len(raw)),k,"same"); vel=np.array([np.convolve(raw[:,i],k,"same")/one for i in range(3)]).T
    G=z["goal_v"][:,:,:3]; goal=np.stack([np.stack([q[:,0]+c*G[:,i,0]-n*G[:,i,1],q[:,1]+n*G[:,i,0]+c*G[:,i,1],STANCE+G[:,i,2]],1) for i in range(2)],1)
    at=np.zeros((len(q),2,3))
    for t in range(len(q)): d.qpos[:]=m.qpos0; d.qpos[:7]=q[t,:7]; d.qpos[adr]=q[t,7:]; mujoco.mj_kinematics(m,d); at[t]=d.xpos[wrists]
    C.append(dict(title=title,z=z,adr=adr,yaw=yaw,v=vel,goal=goal,err=1e3*np.linalg.norm(at-goal,axis=-1)))
def add(scn,kind,size,pos,col,to=None):
    if scn.ngeom>=scn.maxgeom: return
    g=scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g,kind,np.array(size,float),np.array(pos,float),np.eye(3).ravel(),np.array(col,np.float32))
    if to is not None: mujoco.mjv_connector(g,kind,size[0],pos,to)
    scn.ngeom+=1
wr=imageio.get_writer(out,fps=100//EV,codec="libx264",quality=8,macro_block_size=1); T=len(C[0]["yaw"]); keep={int(a)//EV*EV for a in np.linspace(300,T-60,6)}; still=[]
for t in range(0,T,EV):
    tiles=[]
    for c in C:
        z=c["z"]; d.qpos[:]=m.qpos0; d.qpos[:7]=z["qpos"][t,:7]; d.qpos[c["adr"]]=z["qpos"][t,7:]; mujoco.mj_forward(m,d); cam=mujoco.MjvCamera(); cam.lookat[:]=[*d.qpos[:2],.85]; cam.distance,cam.azimuth,cam.elevation=3.0,145,-12
        R.update_scene(d,cam); s=R.scene; u=z["cmd"][t]; a,b=math.cos(c["yaw"][t]),math.sin(c["yaw"][t]); p=np.r_[d.qpos[:2],.03]
        for vec,col,dz in ((u,(.1,.8,.1,1),0),(c["v"][t],(1,.5,0,1),.03)):
            e=np.array([a*vec[0]-b*vec[1],b*vec[0]+a*vec[1],0]); 
            if np.linalg.norm(e)>.03: add(s,mujoco.mjtGeom.mjGEOM_ARROW,(.02,.02,.02),p+[0,0,dz],col,p+[0,0,dz]+1.5*e)
        for g in c["goal"][t]: add(s,mujoco.mjtGeom.mjGEOM_SPHERE,(.035,)*3,g,(.1,.8,.1,.6))
        im=Image.fromarray(R.render()); g=ImageDraw.Draw(im); y=8; v=c["v"][t]
        for text,f in ((c["title"],big),(f"t {t/100:4.1f} s   {z['seg'][t]}",small),(f"commanded  fwd {u[0]:+.2f}  left {u[1]:+.2f} m/s  turn {u[2]:+.2f} rad/s",small),(f"actual          fwd {v[0]:+.2f}  left {v[1]:+.2f} m/s  turn {v[2]:+.2f} rad/s",small),(f"wrist error  left {c['err'][t,0]:.0f}  right {c['err'][t,1]:.0f} mm    falls {int(z['fell'][:t+1].sum())}",small)):
            g.text((12,y),text,font=f,fill="white",stroke_width=2,stroke_fill="black"); y+=26
        g.text((12,H-28),"green: commanded velocity, wrist goals   orange: actual velocity (0.5 s mean)",font=small,fill="white",stroke_width=2,stroke_fill="black"); tiles.append(np.asarray(im))
    if len(tiles)>2: tiles+=[np.zeros_like(tiles[0])]*(len(tiles)%2); fr=np.concatenate([np.concatenate(tiles[i:i+2],1) for i in range(0,len(tiles),2)],0)
    else: fr=np.concatenate(tiles,1)
    wr.append_data(fr)
    if t in keep: still.append(Image.fromarray(fr).resize((fr.shape[1]//2,fr.shape[0]//2)))
wr.close(); w,h=still[0].size; sh=Image.new("RGB",(2*w,3*h)); [sh.paste(s,((i%2)*w,(i//2)*h)) for i,s in enumerate(still)]; sh.save(out[:-4]+"_frames.png")
seg=C[0]["z"]["seg"]; cut=np.flatnonzero(np.r_[True,seg[1:]!=seg[:-1],True])
for a,b in zip(cut,cut[1:]): print("%-26s"%seg[a],*(str(c["v"][a+150:b-25].mean(0).round(2).tolist()) for c in C),sep="  ")
last=[t for t in range(T) if t%400>=300]; print("wrist error, last second of each goal, mm: mean",*(c["err"][last].mean().round(1) for c in C)," median",*(np.median(c["err"][last]).round(1) for c in C)); print(os.path.getsize(out)/1e6,"MB")
