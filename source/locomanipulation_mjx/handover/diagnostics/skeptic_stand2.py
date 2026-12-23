# The skeptic's standing test: plain C MuJoCo with Warp's vertex rule copied in numpy. Its memory grew to 3 GB, not diagnosed.
import sys
"""One robot standing under the initial policy's noise, plain MuJoCo; the foot's contact points replaced by a chosen set."""
import numpy as np, mujoco, time
from locomanipulation_mjx import config, model, actuation
cfg=config.load(100); 
def build(arm=True):
  m=model.training_spec(cfg,'isaac').compile()
  m.opt.cone=1; m.opt.impratio=20; m.opt.iterations=20; m.opt.ls_iterations=30
  m.dof_armature[:6]=0.1 if arm else 0; m.dof_damping[:6]=0; m.dof_frictionloss[:6]=0
  for j,n in enumerate([m.joint(i).name for i in range(1,m.njnt)]):
    p=cfg['events']['joint_friction']['params']; m.dof_frictionloss[6+j]=p['coulomb_nm'][n]; m.dof_damping[6+j]=p['viscous_nms'].get(n,0.)
  m.geom_friction[1:,0]=0.8
  return m
f32=np.float32
def neigh(m,g):
  me=m.geom_dataid[g]; a=m.mesh_graphadr[me]; gr=m.mesh_graph[a:]; nv=gr[0]; ea=gr[2:2+nv]; gid=gr[2+nv:2+2*nv]; loc=gr[2+2*nv:]
  out=[]
  for v in range(nv):
    i=ea[v]; l=[]
    while loc[i]>=0: l.append(int(loc[i])); i+=1
    out.append(l)
  return np.array(gid),out
def warp_sel(V,n,p,gid,nb):
  """plane_convex's graph branch, float32. V verts (geom frame), n normal, p plane pos in it."""
  s=((p-V)@n).astype(f32)[gid]; X=V[gid].astype(f32); H=f32(-1e6)
  def climb(i,score,best=H):
    while True:
      prev=i
      for k in nb[prev]:
        v=score(k)
        if v>best: best=v; i=k
      if i==prev: return i
  # first loop scans support
  i=climb(0,lambda k:s[k]); mx=s[i]; th=max(f32(0),mx-f32(1e-3))
  mask=lambda k:f32(0) if s[k]>th else H
  a=climb(i,lambda k:s[k] if s[k]>th else H)
  b=climb(a,lambda k:f32(((X[a]-X[k])**2).sum())+mask(k))
  ab=np.cross(n,X[a]-X[b]).astype(f32); c=climb(b,lambda k:f32(abs((X[a]-X[k])@ab))+mask(k))
  ac=np.cross(n,X[a]-X[c]).astype(f32); bc=np.cross(n,X[b]-X[c]).astype(f32)
  d=climb(c,lambda k:f32(f32(abs((X[a]-X[k])@ac))+mask(k))+f32(f32(abs((X[b]-X[k])@bc))+mask(k)))
  idx=[a,b,c,d]; r=[]
  for q in (3,2,1,0):
    if idx[:q+1].count(idx[q])==1: r.append(idx[q])
  return [(int(gid[k]),-float(s[k])) for k in r]
class Sim:
  def __init__(s,m,mode):
    s.m,s.d,s.mode=m,mujoco.MjData(m),mode
    s.feet=[m.geom(f'col_{x}_ankle_roll_link').id for x in('left','right')]; s.info={g:neigh(m,g) for g in s.feet}
    s.V={g:m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]].copy() for g in s.feet}
  def contacts(s):
    m,d=s.m,s.d
    if s.mode=='c': return
    keep=[ ]; 
    floor=m.geom('floor').id
    tmpl={}
    for i in range(d.ncon):
      c=d.contact[i]; o=[g for g in c.geom if g in s.feet]
      if o and floor in c.geom: tmpl.setdefault(o[0],i)
    if not tmpl: return
    # the contacts are rewritten in place: a foot's own slots, then spare ones
    slots=[i for i in range(d.ncon) if floor in d.contact[i].geom and any(g in s.feet for g in d.contact[i].geom)]
    want=[]
    for g in s.feet:
      if g not in tmpl: continue
      R=d.geom_xmat[g].reshape(3,3); n=R.T@np.array([0,0,1.]); p=R.T@(-d.geom_xpos[g]); V=s.V[g]
      if s.mode=='warp': sel=warp_sel(V,n.astype(f32),p.astype(f32),*s.info[g])
      else:
        z=-((p-V)@n); k=np.flatnonzero(z<0); 
        if s.mode=='x' and len(k)>4:  # the patch's extreme penetrating vertices, whatever their depth
          w=(R@V[k].T).T[:,:2]; h=R[:2,0]/np.linalg.norm(R[:2,0]); l=np.array([-h[1],h[0]]); u,v=w@h,w@l
          k=k[list({int(np.argmax(e)) for e in (u+2*v,u-2*v,-u+2*v,-u-2*v)})]
        sel=[(int(a),float(z[a])) for a in k]
      want+=[(g,a,dist) for a,dist in sel if dist<0]
    for i,(g,a,dist) in enumerate(want):
      if i<len(slots): c=d.contact[slots[i]]
      else:
        c=mujoco.MjContact(); t=d.contact[tmpl[g]]
        for f in ('includemargin','dim','mu','friction','solref','solreffriction','solimp'):
          v=getattr(t,f); 
          if hasattr(v,'shape'): getattr(c,f)[:]=v
          else: setattr(c,f,v)
        c.efc_address=-1; c.exclude=0; c.elem[:]=-1; c.flex[:]=-1; c.vert[:]=-1
      w=d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@s.V[g][a]; c.pos[:]=w-np.array([0,0,.5*dist]); c.dist=dist
      c.geom1,c.geom2=floor,g; c.geom[:]=[floor,g]; c.frame[:]=[0,0,1,0,1,0,-1,0,0.]
      if i>=len(slots): s.short=getattr(s,'short',0)+int(mujoco.mj_addContact(m,d,c))
    for i in slots[len(want):]: d.contact[i].dist=1.; d.contact[i].exclude=1
    s.count=getattr(s,'count',[]); s.count.append(len(want)/max(1,len(tmpl)))
  def step(s):
    m,d=s.m,s.d
    mujoco.mj_fwdKinematics(m,d) if hasattr(mujoco,'mj_fwdKinematics') else (mujoco.mj_kinematics(m,d),mujoco.mj_comPos(m,d),mujoco.mj_camlight(m,d),mujoco.mj_flex(m,d),mujoco.mj_tendon(m,d))
    mujoco.mj_makeM(m,d) if hasattr(mujoco,'mj_makeM') else mujoco.mj_crb(m,d)
    mujoco.mj_factorM(m,d); mujoco.mj_collision(m,d); s.contacts(); mujoco.mj_makeConstraint(m,d); mujoco.mj_transmission(m,d)
    mujoco.mj_projectConstraint(m,d); mujoco.mj_fwdVelocity(m,d); mujoco.mj_fwdActuation(m,d); mujoco.mj_fwdAcceleration(m,d); mujoco.mj_fwdConstraint(m,d); mujoco.mj_implicit(m,d)
def run(mode,inner=1,noise=0.6,seed=0,T=1.0,arm=True,m=None,tau_each=False,tilt=0.):
  m=m or build(arm); m.opt.timestep=.01/inner; s=Sim(m,mode); d=s.d
  names=[m.joint(i).name for i in range(1,m.njnt)]; no=actuation.nominal(cfg,names); import re
  q0=np.array([next(v for p,v in cfg['scene']['robot']['init_state']['joint_pos'].items() if re.fullmatch(p,j)) for j in names])
  a=cfg['actions']['joint_pos']; li=[names.index(x) for x in a['joint_names']]; sc=np.array([next(v for p,v in a['scale'].items() if re.fullmatch(p,x)) for x in a['joint_names']])
  d.qpos[3]=1; d.qpos[7:]=q0; mujoco.mj_kinematics(m,d); zz=min((d.geom_xpos[g]+s.V[g]@d.geom_xmat[g].reshape(3,3).T)[:,2].min() for g in s.feet); d.qpos[2]-=zz+.002
  r=np.random.default_rng(seed); ap=[names.index(x+'_ankle_pitch_joint') for x in('left','right')]; ar=[names.index(x+'_ankle_roll_joint') for x in('left','right')]
  V=[];W=[];A=[]; F=[]
  for k in range(int(T*100)):
    tgt=q0.copy(); tgt[li]+=sc*noise*r.standard_normal(12)
    q,dq=d.qpos[7:].copy(),d.qvel[6:].copy()
    lo=q+(no['kd']*dq-no['effort'])/no['kp']; hi=q+(no['kd']*dq+no['effort'])/no['kp']
    tau=np.clip(no['kp']*(tgt-q)-no['kd']*dq,-no['effort'],no['effort'])
    for _ in range(inner):
      if tau_each: q,dq=d.qpos[7:],d.qvel[6:]; tau=np.clip(no['kp']*(tgt-q)-no['kd']*dq,-no['effort'],no['effort'])
      d.ctrl[:]=np.where(no['implicit'],tgt,tau); s.step()
    if not np.isfinite(d.qpos).all(): break
    w,x,y,z=d.qpos[3:7]; up=1-2*(x*x+y*y)
    if up<.85: break
    V.append(d.qvel[6:][ap].copy()); W.append(d.qvel[6:][ar].copy()); A.append(d.qvel[3:6].copy()); F.append(d.ncon)
  return np.array(V),np.array(W),np.array(A),s,len(V),sc
if __name__=='__main__':
  t=time.time()
  for mode,inner,te,kw in (('c',1,0,{}),('warp',1,0,{}),('all',1,0,{}),('x',1,0,{}),('warp',4,0,{}),('all',4,0,{}),('warp',1,0,{'arm':False}),('warp',1,0,{'noise':.3}),('all',1,0,{'noise':.3})):
    R=[run(mode,inner,seed=i,tau_each=te,**kw) for i in range(10)]
    c=lambda j:np.sqrt(np.mean(np.concatenate([x[j].ravel()[20:]**2 for x in R])))
    print(mode,'inner',inner,kw,'ankle pitch rms %.2f (runs %s) roll %.2f pelvis w %.2f contacts/foot %.1f fail %s'%(c(0),np.round([np.sqrt((x[0]**2).mean()) for x in R],2),c(1),c(2),np.mean([np.mean(getattr(x[3],'count',[0])) for x in R]),sum(getattr(x[3],'short',0) for x in R)),flush=True)
