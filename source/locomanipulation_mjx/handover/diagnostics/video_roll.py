"""One robot through Max's moves, legs policy only, arms held at 0. From the repo root:
video_roll.py port CHECKPOINT OUT.npz | video_roll.py c CHECKPOINT OUT.npz EXPORT_DIR. The port side has the corrected physics; that line was added after the last clip and not run."""
import os,sys; sys.path.insert(0,os.getcwd()); which,ck,out=sys.argv[1:4]
import numpy as np
SEG=[("stand",3,(0,0,0)),("forward 0.35 m/s",4,(.35,0,0)),("stop",2,(0,0,0)),("side step left 0.30 m/s",4,(0,.3,0)),("stop",2,(0,0,0)),("turn left 0.6 rad/s",4,(0,0,.6)),("stop",2,(0,0,0))]
cmd=np.concatenate([np.tile(np.array(c,np.float32),(int(s*100),1)) for _,s,c in SEG]); T=len(cmd); Q,V,F=[],[],[]
if which=="port":
    import jax,jax.numpy as jp,torch
    from pathlib import Path
    from locomanipulation_mjx import config,ppo
    from locomanipulation_mjx.env import Env
    src=open("source/locomanipulation_mjx/scripts/probe_policy.py").read(); i=src.index("one = lambda name"); j=src.index("run, at = a.checkpoint"); cfg=config.load(100); e=cfg["events"]
    PARTS=("friction","mass","payload","joint_friction","gains","encoder","imu","obs_noise","prepose","pushes","drive","sampling"); off=set(PARTS); exec(src[i:j])
    N=8; env=Env(torch.load("paper_results/100hz_baseline_124800/arm_goal_pool.pt",map_location="cpu",weights_only=False),N,seed=0,cfg=cfg,slots=8,inner=4,soles="points",speed_cap=True,grippers="isaac",friction="stickslip")
    real=env.arm
    class Held:  # the arms' targets 0 rad, as evals/mujoco's hold_zero
        def __getattr__(self,k): return getattr(real,k)
        def __call__(self,*x): st,t=real(*x); return st,jp.zeros_like(t)
    env.arm=Held(); S,o=env.init(jax.random.PRNGKey(0),over=True); obs=o["obs"]
    L=ppo.Learner(cfg,{k:v.shape[1] for k,v in obs.items()},{"legs":12,"arms":15},N); m=torch.load(ck,map_location="cpu",weights_only=False); s=jax.tree.map(lambda x:x.astype(jp.float32),ppo.from_torch(L.init(jax.random.PRNGKey(0)),m)); mem=L.memory()
    rest=jp.asarray(np.asarray(env.goals.rest),jp.float32) if hasattr(env.goals,"rest") else None
    def step(S,mem,obs,c):
        v=S["velocity"]["env"]; g=S["goals"]["env"]; still=jp.full(N,(c==0).all())
        S={**S,"velocity":{**S["velocity"],"env":{**v,"raw":jp.broadcast_to(c,(N,3)),"stand":still,"left":jp.full_like(v["left"],1e6)}},"goals":{**S["goals"],"env":{**g,"left":jp.full_like(g["left"],1e6),"arm_mode":jp.zeros_like(g["arm_mode"]),**({"goal":jp.broadcast_to(rest,g["goal"].shape)} if rest is not None else {})}}}
        act,new=L.act(s,obs,mem,None); a=act["mean"].at[:,12:].set(0.); S,o=env._step(S,a,a); over=o["terminated"]|o["timeout"]
        return S,jax.tree.map(lambda x:x*~over[:,None],new),o["obs"],(S["data"].qpos[0],S["data"].qvel[0],o["terminated"][0])
    f=env.jit(step)
    for k in range(T):
        S,mem,obs,(q,v,t)=f(S,mem,obs,jp.asarray(cmd[k])); Q.append(np.asarray(q)); V.append(np.asarray(v)); F.append(bool(t))
        if k%300==0: print(which,k,flush=True)
    names=list(env.L.joints)
else:
    from pathlib import Path; import torch
    from evals.mujoco import runner as R; from evals.mujoco.policy import combined_settings,export_for; from evals.mujoco.sim import ALL_NAMES
    torch.set_num_threads(1); exp=export_for(Path(ck).resolve(),Path(sys.argv[4]).resolve()); st=combined_settings(exp,None); sim=R.make_sim(st,exp,None,"isaac",hold_zero=True); sim.NOISE={k:0. for k in sim.NOISE}; sim.JVEL_FLOOR=sim.JVEL_PER_SPEED=0.; sim.imu_bias_deg={k:0. for k in sim.imu_bias_deg}
    sim.reset(np.random.default_rng(0)); R.reset_actors(sim); obs=sim.observations(); fell=False
    for k in range(T):
        sim.vel_cmd=cmd[k].astype(float); obs=sim.step(obs); Q.append(np.r_[sim.d.qpos[:7],sim.d.qpos[sim.qadr]]); V.append(np.r_[sim.d.qvel[:6],sim.d.qvel[sim.vadr]]); now=R.fell(sim); F.append(now and not fell); fell=now
    names=list(ALL_NAMES)
np.savez(out,qpos=np.array(Q),qvel=np.array(V),fell=np.array(F),cmd=cmd,names=names,seg=np.concatenate([[n]*int(s*100) for n,s,_ in SEG])); print(which,"done, falls",sum(F),"arm joints max |angle|",np.abs(np.array(Q)[:,7+13:]).max().round(3))
