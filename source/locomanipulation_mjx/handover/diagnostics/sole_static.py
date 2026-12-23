# the ankle torque a tilted sole needs: MuJoCo Warp's own contacts, one foot pressed at 667 N, mesh against points
import jax,jax.numpy as jp,mujoco,numpy as np,warp
from mujoco import mjx
from locomanipulation_mjx import config,model
for soles in ('mesh','points'):
    s=model.training_spec(config.load(100),soles=soles); m=s.compile(); foot=m.body('left_ankle_roll_link').id
    x=mujoco.MjSpec(); x.option.timestep=.01; x.option.cone=mujoco.mjtCone.mjCONE_ELLIPTIC; x.option.impratio=20; x.option.iterations=50
    x.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE,size=[0,0,.05],contype=7,conaffinity=7)
    b=x.worldbody.add_body(name='foot'); b.add_joint(name='z',type=mujoco.mjtJoint.mjJNT_SLIDE,axis=[0,0,1]); mf=1/float(m.body_invweight0[foot][0]); b.mass=mf; x.option.gravity=[0,0,-667/mf]; b.inertia=[1,1,1]; b.explicitinertial=1
    for g in range(m.ngeom):
        n=m.geom(g).name
        if m.geom_bodyid[g]!=foot or not m.geom_contype[g] or (soles=='points')!=n.startswith('sole_'): continue
        if soles=='mesh':
            c=model.isaac_colliders()['colliders']['left_ankle_roll_link'][0]; x.add_mesh(name='f',uservert=np.asarray(c['vertices']).ravel()); b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH,meshname='f',contype=1,conaffinity=1,mass=0)
        else: b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[m.geom_size[g][0],0,0],pos=m.geom_pos[g],contype=4,conaffinity=0,mass=0)
    deg=np.array([0,.1,.2,.25,.3,.35,.4,.5,.75,1.,1.5,2.]); deg=np.concatenate([-deg[:0:-1],deg]); out=[]
    k=x.compile(); print('foot effective mass kg',round(mf,3),'its rotation',1/m.body_invweight0[foot][1]); mx=mjx.put_model(k,impl='warp',graph_mode=warp.JaxCallableGraphMode.NONE); N=len(deg); base=mjx.make_data(k,impl='warp',naconmax=16*N,naccdmax=16*N,njmax=64)
    bq=np.tile(np.array(k.body_quat),(N,1,1)); bq[:,1]=np.stack([np.cos(np.radians(deg)/2),0*deg,np.sin(np.radians(deg)/2),0*deg],1)
    ax=jax.tree.map(lambda _:None,mx).tree_replace({'body_quat':0}); M=mx.tree_replace({'body_quat':jp.asarray(bq,jp.float32)})
    step=jax.jit(jax.vmap(mjx.step,in_axes=(ax,0))); d=jax.vmap(lambda z:base.replace(qpos=z[None]))(jp.full(N,.05))
    for _ in range(300): d=step(M,d)
    c=d._impl; nc=int(np.asarray(c.nacon).ravel()[0]); w=np.asarray(c.contact__worldid)[:nc]; p=np.asarray(c.contact__pos)[:nc]; e=np.asarray(c.contact__efc_address)[:nc,0]; f=np.asarray(c.efc__force)
    for i in range(N):
        sel=(w==i)&(e>=0); fz=f[i,e[sel]]; out.append((deg[i],sel.sum(),fz.sum(),(fz*p[sel,0]).sum()/max(fz.sum(),1e-9)))
    print('sink mm at 0 deg',round(-1000*float(np.asarray(c.contact__dist)[:nc][(w==N//2)].min()),2)); print(soles,'pitch deg: contacts, N, centre of pressure cm'); print('  '.join(f'{a:+.2f}: {n} {F:.0f} {100*x:+.1f}' for a,n,F,x in out))
