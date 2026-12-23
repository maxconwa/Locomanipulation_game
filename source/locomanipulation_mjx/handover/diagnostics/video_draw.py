"""video_draw.py OUT.mp4 "policy label" port.npz c.npz : recorded qpos drawn with MuJoCo's renderer, the port left, C MuJoCo right."""
import os,sys; sys.path.insert(0,os.getcwd()); os.environ.setdefault("MUJOCO_GL","egl")
import numpy as np,mujoco,imageio,math
from PIL import Image,ImageDraw,ImageFont
from evals.mujoco.sim import mjcf_path
out,label,*fs=sys.argv[1:]; W,H,EV=800,720,4; m=mujoco.MjModel.from_xml_path(str(mjcf_path())); m.vis.global_.offwidth,m.vis.global_.offheight=W,H
import glob; font=[p for p in glob.glob("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]; big,small=(ImageFont.truetype(font[0],s) if font else ImageFont.load_default(s) for s in (22,18))
R=mujoco.Renderer(m,H,W); D=[]
for f in fs:
    z=np.load(f); adr=[m.jnt_qposadr[m.joint(str(n)).id] for n in z["names"]]; q=z["qpos"]; w,x,y,s=q[:,3:7].T; yaw=np.arctan2(2*(w*s+x*y),1-2*(y*y+s*s)); v=z["qvel"]; c,n=np.cos(yaw),np.sin(yaw)
    raw=np.c_[c*v[:,0]+n*v[:,1],-n*v[:,0]+c*v[:,1],np.gradient(np.unwrap(yaw))*100]; k=np.ones(50); one=np.convolve(np.ones(len(raw)),k,"same"); D.append((z,adr,yaw,np.c_[[np.convolve(raw[:,i],k,"same")/one for i in range(3)]].T))
def arrow(scn,p,vec,col):
    L=np.linalg.norm(vec)
    if L<.03 or scn.ngeom>=scn.maxgeom: return
    g=scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.zeros(9),np.array(col,np.float32)); mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.02,p,p+1.5*np.r_[vec,0]); scn.ngeom+=1
wr=imageio.get_writer(out,fps=100//EV,codec="libx264",quality=8,macro_block_size=1); d=mujoco.MjData(m); T=len(D[0][0]["qpos"]); keep={int(a) for a in np.linspace(150,T-60,6)//EV*EV}; still=[]
for t in range(0,T,EV):
    tiles=[]
    for name,(z,adr,yaw,v) in zip(("the JAX port's simulator (MuJoCo Warp), fixed","C MuJoCo (evals/mujoco, isaac plant)"),D):
        d.qpos[:]=m.qpos0; d.qpos[:7]=z["qpos"][t,:7]; d.qpos[adr]=z["qpos"][t,7:]; mujoco.mj_forward(m,d); cam=mujoco.MjvCamera(); cam.lookat[:]=[*d.qpos[:2],.85]; cam.distance,cam.azimuth,cam.elevation=3.4,135,-12
        R.update_scene(d,cam); c=z["cmd"][t]; a,b=math.cos(yaw[t]),math.sin(yaw[t]); rot=lambda u:np.array([a*u[0]-b*u[1],b*u[0]+a*u[1]]); p=np.r_[d.qpos[:2],.03]; arrow(R.scene,p,rot(c),(.1,.8,.1,1)); arrow(R.scene,p+[0,0,.03],rot(v[t]),(1,.5,0,1))
        im=Image.fromarray(R.render()); g=ImageDraw.Draw(im); L=[(name,big),(f"{label}, legs policy only, arms held at 0",small),(f"t {t/100:4.1f} s   {z['seg'][t]}",small),(f"commanded  fwd {c[0]:+.2f}  left {c[1]:+.2f} m/s  turn {c[2]:+.2f} rad/s",small),(f"actual       fwd {v[t,0]:+.2f}  left {v[t,1]:+.2f} m/s  turn {v[t,2]:+.2f} rad/s",small),(f"falls {int(z['fell'][:t+1].sum())}",small)]
        y=10
        for s,f in L: g.text((12,y),s,font=f,fill="white",stroke_width=2,stroke_fill="black"); y+=27
        g.text((12,H-30),"green: commanded, orange: actual (0.5 s mean)",font=small,fill="white",stroke_width=2,stroke_fill="black"); tiles.append(np.asarray(im))
    fr=np.concatenate(tiles,1); wr.append_data(fr)
    if t in keep: still.append(Image.fromarray(fr).resize((800,360)))
wr.close(); sh=Image.new("RGB",(1600,360*3)); [sh.paste(s,((i%2)*800,(i//2)*360)) for i,s in enumerate(still)]; sh.save(out[:-4]+"_frames.png")
i=0
for n,k in (("stand",300),("fwd",400),("stop",200),("left",400),("stop",200),("turn",400),("stop",200)): print(n,[v[i+150:i+k-25].mean(0).round(2).tolist() for *_,v in D]); i+=k
print(os.path.getsize(out)/1e6,"MB")
