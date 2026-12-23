import sys,re,jax,jax.numpy as jp,numpy as np,torch
X=sys.argv[1]=='64'; jax.config.update('jax_enable_x64',X)
from locomanipulation_mjx import config,model,actuation,shared
from locomanipulation_mjx.arm_goals import ArmGoals
from locomanipulation_mjx.kinematics import Arms,main_kinematics
c=config.load(100); names=c['actions']['arm_pos']['joint_names']; stops=shared.asset('h1_2_limits').load_stops()
hard=np.array([stops[j] for j in names]); sh=[next((f for p,f in c['soft_joint_pos_limit_factors'].items() if re.fullmatch(p,j)),c['scene']['robot']['soft_joint_pos_limit_factor']) for j in names]
mid,half=hard.mean(1),.5*(hard[:,1]-hard[:,0])*np.array(sh); soft=np.stack([mid-half,mid+half],1); default=np.array([next(v for p,v in c['scene']['robot']['init_state']['joint_pos'].items() if re.fullmatch(p,j)) for j in names])
pool=torch.load(sys.argv[2],map_location='cpu',weights_only=False)
G=ArmGoals(c,pool,{n:tuple(s) for n,s in zip(names,soft)},default,.01,96,Arms(main_kinematics())); m=1500; ft=jp.float64 if X else jp.float32
r=np.random.default_rng(0); le,re_=names.index('left_elbow_joint'),names.index('right_elbow_joint')
for lab,scale in (('trained: ramp 1',1.0),('warm start: ramp 0',0.0)):
    g,start,drop=jax.jit(lambda k:G.fresh(k,m,1,scale))(jax.random.PRNGKey(3)); low,high=G.bounds(scale)
    # the pelvis upright at stance height: the goal in its frame is the stance-frame goal
    goal=g.astype(ft); d=jp.broadcast_to(jp.asarray(default,ft),(m,15)); prev=jp.asarray(np.asarray(start)[r.permutation(m)],ft); prev=prev.at[:,0].set(jp.clip(prev[:,0],low[0],high[0]))
    q=jax.jit(lambda go,a,b:G.arms.solve_best(go,jp.stack([a,b,d]),low.astype(ft),high.astype(ft),G.c['draw_solve_iters'],G.c['solve_damping'],G.c['solve_rot_weight']))(goal,start.astype(ft),prev)
    t=q
    for _ in range(300): pass
    step=jax.jit(lambda q:jax.lax.scan(lambda q,_:(G.arms.solve(goal,q,low.astype(ft),high.astype(ft),G.c['step_solve_iters'],G.c['solve_damping'],G.c['solve_rot_weight'],torso_weight=G.c['solve_torso_weight'],center=G.c['solve_torso_center_gain']),None),q,None,length=400)[0]); t=step(q)
    miss=np.asarray(G.arms.miss(t,goal)[0])
    f=lambda x:np.round([float(np.asarray(x)[:,le].mean()),float(np.asarray(x)[:,re_].mean())],3)
    print(f'float{sys.argv[1]} {lab}: left/right elbow mean: pool {f(start)} solved {f(q)} after 400 steps {f(t)} | miss mm L/R median {np.round(1e3*np.median(miss,0),2)} p95 {np.round(1e3*np.percentile(miss,95,0),1)} mean {np.round(1e3*miss.mean(0),1)}',flush=True)
