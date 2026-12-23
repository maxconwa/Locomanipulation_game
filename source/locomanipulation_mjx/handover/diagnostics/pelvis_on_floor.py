import jax,jax.numpy as jp,mujoco,numpy as np,warp
from mujoco import mjx
from locomanipulation_mjx import config,contacts,model
from locomanipulation_mjx.env import FEET
cfg=config.load(100); m=model.training_spec(cfg).compile(); m.opt.cone,m.opt.impratio=mujoco.mjtCone.mjCONE_ELLIPTIC,20.
links=[model.mjcf_name(x) for x in cfg["rewards"]["legs"]["self_collision"]["params"]["filter_link_names"]]
read=contacts.Contacts(m,links,[(a,b) for i,a in enumerate(links) for b in links[i+1:]],FEET); N=6; r=np.random.default_rng(0); q=np.zeros((N,m.nq))
geom=[g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name=='pelvis' and m.geom_contype[g]][0]; k=m.geom_dataid[geom]; V=m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]; e=mujoco.MjData(m)
for g in range(m.ngeom):
    if g!=geom and m.geom_bodyid[g]!=0: m.geom_contype[g]=m.geom_conaffinity[g]=0  # test only: nothing else holds the robot up
for i in range(N):  # any orientation, the pelvis 5 mm into the floor
    u=r.normal(size=4); q[i,3:7]=u/np.linalg.norm(u); e.qpos[:]=q[i]; mujoco.mj_kinematics(m,e)
    q[i,2]=-(V@e.geom_xmat[geom].reshape(3,3).T+e.geom_xpos[geom])[:,2].min()-.005
want=[]; d=mujoco.MjData(m); f=np.zeros(6)
for i in range(N):
    mujoco.mj_resetData(m,d); d.qpos[:]=q[i]; mujoco.mj_step(m,d); w=np.zeros(3)
    for k in range(d.ncon):
        c=d.contact[k]; nm=[m.body(m.geom_bodyid[g]).name for g in c.geom]
        if set(nm)=={'world','pelvis'}: mujoco.mj_contactForce(m,d,k,f); w+=c.frame.reshape(3,3).T@f[:3]*(1 if nm[1]=='pelvis' else -1)
    want.append(w)
mx=mjx.put_model(m,impl='warp',graph_mode=warp.JaxCallableGraphMode.NONE); b=mjx.make_data(m,impl='warp',naconmax=100*N,naccdmax=100*N,njmax=1000)
D=jax.vmap(lambda q:b.replace(qpos=q))(jp.asarray(q,jp.float32)); D=jax.vmap(mjx.step,in_axes=(None,0))(mx,D)
print('pelvis on the floor, N: C MuJoCo',np.round(np.linalg.norm(want,axis=1)),'port reads',np.round(np.linalg.norm(np.asarray(read(D,N)[1]),axis=1)))
