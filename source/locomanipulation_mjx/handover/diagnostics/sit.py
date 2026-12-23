import sys,torch,jax,jax.numpy as jp,numpy as np
from collections import Counter
from pathlib import Path
from locomanipulation_mjx import config,ppo
from locomanipulation_mjx.env import Env
N=32; ck=Path(sys.argv[1]); cfg=config.load(100); env=Env(torch.load(ck.parents[1]/'arm_goal_pool.pt',map_location='cpu',weights_only=False),N,seed=0,cfg=cfg)
S,o=env.init(jax.random.PRNGKey(0)); obs=o['obs']; L=ppo.Learner(cfg,{k:v.shape[1] for k,v in obs.items()},{"legs":12,"arms":15},N)
s=jax.tree.map(lambda x:x.astype(jp.float32),ppo.from_torch(L.init(jax.random.PRNGKey(0)),torch.load(ck,map_location='cpu',weights_only=False))); mem=L.memory()
def step(S,s,mem,obs,k):
    a,new=L.act(s,obs,mem,k); S,out=env._step(S,a['action'],a['mean']); return S,jax.tree.map(lambda x:x*~(out['terminated']|out['timeout'])[:,None],new),out['obs'],(out['reward']['legs'],out['own']['legs'],out['terminated'])
step=env.jit(step,donate=(0,)); m=env.m; acc={'down':[], 'up':[]}; start=np.full(N,-1); fallen=0; W=Counter()
from locomanipulation_mjx.safety import roll_pitch
for i in range(2500):
    S,mem,obs,(rew,own,term)=step(S,s,mem,obs,jax.random.PRNGKey(i)); q=S['data'].qpos; z=np.asarray(q[:,2]); down=z<.5; rew,own,term=map(np.asarray,(rew,own,term)); fallen+=term.sum()
    start=np.where(down&~term,np.where(start<0,i,start),-1)
    if i>200:
        acc['down']+=list(zip(rew[down],own[down])); acc['up']+=list(zip(rew[~down],own[~down]))
    if i%250==249:
        r,p=(np.degrees(np.asarray(x)) for x in roll_pitch(q[:,3:7])); lng=np.where(start>=0,i-start,0)
        print(f't {(i+1)/100:.1f}s down {down.sum()}/{N} longest down {lng.max()/100:.1f}s falls so far {fallen} | roll,pitch,height of the down:',[(int(a),int(b),round(float(c),2)) for a,b,c in zip(r[down],p[down],z[down])][:12],flush=True)
        c=S['data']._impl; k=int(np.asarray(c.nacon).ravel()[0]); g=np.asarray(c.contact__geom)[:k]; w=np.asarray(c.contact__worldid)[:k]; e=np.asarray(c.contact__efc_address)[:k,0]; f=np.asarray(c.efc__force)
        W.update({(ww,n) for (a,b),ww,ee in zip(g,w,e) if down[ww] and ee>=0 and f[ww,ee]>5 for n in ['-'.join(sorted(m.body(m.geom_bodyid[x]).name for x in (a,b)))]} and [n for _,n in {(ww,'-'.join(sorted(m.body(m.geom_bodyid[x]).name for x in (a,b)))) for (a,b),ww,ee in zip(g,w,e) if down[ww] and ee>=0 and f[ww,ee]>5}])
for k,v in acc.items(): print(k,'robot-steps',len(v),'legs reward, own terms per step (mean):',np.mean(v,0).round(4) if v else None)
print('what the down robots touch:',W.most_common(12))
