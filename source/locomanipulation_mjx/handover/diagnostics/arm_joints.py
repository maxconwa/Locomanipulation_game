import numpy as np
z=np.load(__import__('sys').argv[1]); q,J=z['q'],z['joints'].tolist(); T,E=q.shape[:2]
h=lambda x:np.round(np.percentile(x,[1,5,25,50,75,95,99]),2)
for n in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw'):
    a,b=(q[...,J.index(f'{s}_{n}_joint')] for s in('left','right')); m=-1 if n in('shoulder_roll','shoulder_yaw','wrist_roll','wrist_yaw') else 1
    print(f'{n:15s} L {h(a)}\n{"":15s} R {h(m*b)}  (mirrored)')
e=q[...,J.index('right_elbow_joint')]; per=e.mean(0); print('right elbow per robot mean pct',h(per),'| robots with elbow >1.5 all the time',np.mean((e>1.5).all(0)),' left',np.mean((q[...,J.index('left_elbow_joint')]>1.5).all(0)))
t=e.mean(1); print('right elbow over time (each 100 steps)',np.round(t[::100],3),' left',np.round(q[...,J.index('left_elbow_joint')].mean(1)[::100],3))
st=np.sort(per)[::-1]; stuck=per>1.5; print('robots',E,'elbow mean>1.5:',stuck.sum()); 
c,v=z['cmd'],z['vel_b']; cs=np.cumsum(np.concatenate([np.zeros((1,E,2)),v]),0); cc=np.cumsum(np.concatenate([np.zeros((1,E,2)),c[...,:2]]),0); ts=np.arange(70,T+1,10); mv=(cs[ts]-cs[ts-70])/70; mc=(cc[ts]-cc[ts-70])/70; s=np.linalg.norm(mc,axis=-1); cos=(mv*mc).sum(-1)/np.maximum(np.linalg.norm(mv,axis=-1)*s,1e-9); go=s>.05
el=np.stack([e[t-70:t].mean(0) for t in ts])
for lo,hi in((-2,.5),(.5,1),(1,1.5),(1.5,4)):
    k=go&(el>=lo)&(el<hi); print(f'  right elbow {lo}..{hi}: share {k.sum()/go.sum():.3f} cos {cos[k].mean():.3f}')
