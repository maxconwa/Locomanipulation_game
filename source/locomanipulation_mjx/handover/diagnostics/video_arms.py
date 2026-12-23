"""Legs and arms policies together: one robot through the same moves and the same wrist goals in the port and in C MuJoCo, no noise,
the same nominal plant options as video_roll.py. From the repo root:
video_arms.py c CHECKPOINT OUT.npz EXPORT_DIR   (first: it draws the goals from the pool and saves them in GOALS)
video_arms.py port CHECKPOINT OUT.npz           (reads GOALS)
GOALS (env, a .npz): shared by every clip of one video. A robot that falls goes on from a fresh start in both."""
import os,sys; sys.path.insert(0,os.getcwd()); which,ck,out=sys.argv[1:4]; GOALS=os.environ["GOALS"]
import numpy as np
SEG=[("stand",4,(0,0,0)),("forward 0.35 m/s",5,(.35,0,0)),("stop",3,(0,0,0)),("side step left 0.30 m/s",5,(0,.3,0)),("stop",3,(0,0,0)),("turn left 0.6 rad/s",5,(0,0,.6)),("stop",3,(0,0,0))]
EVERY=400  # policy steps between new wrist goals (4 s)
cmd=np.concatenate([np.tile(np.array(c,np.float32),(int(s*100),1)) for _,s,c in SEG]); T=len(cmd); Q,V,F,G=[],[],[],[]
if which=="port":
    import jax,jax.numpy as jp,torch
    from locomanipulation_mjx import config,ppo
    from locomanipulation_mjx.env import Env
    src=open("source/locomanipulation_mjx/scripts/probe_policy.py").read(); i=src.index("one = lambda name"); j=src.index("run, at = a.checkpoint"); cfg=config.load(100); e=cfg["events"]
    PARTS=("friction","mass","payload","joint_friction","gains","encoder","imu","obs_noise","prepose","pushes","drive","sampling"); off=set(PARTS); exec(src[i:j])
    N=8; env=Env(torch.load("paper_results/100hz_mjx_corrected/arm_goal_pool.pt",map_location="cpu",weights_only=False),N,seed=0,cfg=cfg,slots=8,inner=4,soles="points",speed_cap=True,grippers="isaac",friction="stickslip")
    S,o=env.init(jax.random.PRNGKey(0),over=True); obs=o["obs"]
    L=ppo.Learner(cfg,{k:v.shape[1] for k,v in obs.items()},{"legs":12,"arms":15},N); m=torch.load(ck,map_location="cpu",weights_only=False); s=jax.tree.map(lambda x:x.astype(jp.float32),ppo.from_torch(L.init(jax.random.PRNGKey(0)),m)); mem=L.memory()
    g=np.load(GOALS)
    def step(S,mem,obs,c,new,goal_v,seed,drop):
        v,e=S["velocity"]["env"],S["goals"]["env"]; still=jp.full(N,(c==0).all()); yes=jp.ones(N,bool)
        # the solution starts from the drawn one when the goal is new, then goes on by itself, as in training
        e={**e,"goal_v":jp.broadcast_to(goal_v,e["goal_v"].shape).astype(e["goal_v"].dtype),"seed":jp.where(new,jp.broadcast_to(seed,e["seed"].shape).astype(e["seed"].dtype),e["seed"]),"z_offset":jp.full_like(e["z_offset"],-drop),
           "arm_mode":yes,"rest":~yes,"held":~yes,"waiting":~yes,"left":jp.full_like(e["left"],1e6)}
        S={**S,"velocity":{**S["velocity"],"env":{**v,"raw":jp.broadcast_to(c,(N,3)),"stand":still,"left":jp.full_like(v["left"],1e6)}},"goals":{**S["goals"],"env":e}}
        act,nm=L.act(s,obs,mem,None); S,o=env._step(S,act["mean"],act["mean"]); over=o["terminated"]|o["timeout"]
        return S,jax.tree.map(lambda x:x*~over[:,None],nm),o["obs"],(S["data"].qpos[0],S["data"].qvel[0],over[0])
    f=env.jit(step); redo=True
    for k in range(T):
        i=k//EVERY; new=k%EVERY==0 or redo
        S,mem,obs,(q,v,t)=f(S,mem,obs,jp.asarray(cmd[k]),jp.asarray(new),jp.asarray(g["goal_v"][i],jp.float32),jp.asarray(g["seed"][i],jp.float32),jp.asarray(g["drop"][i],jp.float32))
        redo=bool(t); Q.append(np.asarray(q)); V.append(np.asarray(v)); F.append(bool(t)); G.append(g["goal_v"][i])
        if k%400==0: print(which,k,flush=True)
    names=list(env.L.joints)
else:
    from pathlib import Path; import torch
    from evals.mujoco import runner as R; from evals.mujoco.policy import combined_settings,export_for; from evals.mujoco.sim import ALL_NAMES
    torch.set_num_threads(1); d=Path(sys.argv[4]).resolve(); exp=d if (d/"export.yaml").exists() else export_for(Path(ck).resolve(),d); st=combined_settings(exp,exp); sim=R.make_sim(st,exp,exp,"isaac"); sim.NOISE={k:0. for k in sim.NOISE}; sim.JVEL_FLOOR=sim.JVEL_PER_SPEED=0.; sim.imu_bias_deg={k:0. for k in sim.imu_bias_deg}
    if not os.path.exists(GOALS):
        pool,rng,D=R.GoalPool(st),np.random.default_rng(7),[]
        for _ in range(-(-T//EVERY)): p,q=pool.draw(rng); D.append((np.asarray(p).reshape(2,7),np.asarray(q).reshape(-1),float(pool.drop)))
        np.savez(GOALS,goal_v=np.array([x[0] for x in D]),seed=np.array([x[1] for x in D]),drop=np.array([x[2] for x in D]))
    g=np.load(GOALS); fresh=np.random.default_rng(0); sim.reset(fresh); R.reset_actors(sim)
    for k in range(T):
        i=k//EVERY; sim.vel_cmd=cmd[k].astype(float)
        if k%EVERY==0 or (F and F[-1]): sim.set_arm_goal(g["goal_v"][i],g["seed"][i],drop=float(g["drop"][i])); obs=sim.observations()
        obs=sim.step(obs); Q.append(np.r_[sim.d.qpos[:7],sim.d.qpos[sim.qadr]]); V.append(np.r_[sim.d.qvel[:6],sim.d.qvel[sim.vadr]]); fell=bool(R.fell(sim)); F.append(fell); G.append(g["goal_v"][i])
        if fell: sim.reset(fresh); R.reset_actors(sim)
    names=list(ALL_NAMES)
np.savez(out,qpos=np.array(Q),qvel=np.array(V),fell=np.array(F),goal_v=np.array(G),cmd=cmd,names=names,seg=np.concatenate([[n]*int(s*100) for n,s,_ in SEG])); print(which,"done, falls",sum(F))
