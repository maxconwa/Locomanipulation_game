import numpy as np,sys
def load(p):
    z=np.load(p); return {k:z[k].astype(np.float32) if z[k].dtype!=bool and z[k].dtype.kind=='f' else z[k] for k in ('height','roll','pitch','cmd','vel_b','yaw_rate','fell')}
def show(n,z,S=70):  # 0.7 s = one stride, windows with a constant command after 1.5 s of it
    T,E=z['height'].shape; c=z['cmd']; same=np.abs(np.diff(c,axis=0)).max(-1)<1e-6; run=np.zeros((T,E)); 
    for t in range(1,T): run[t]=np.where(same[t-1],run[t-1]+1,0)
    ts=np.arange(300,T,S); mv=np.stack([z['vel_b'][t-S:t].mean(0) for t in ts]); mw=np.stack([z['yaw_rate'][t-S:t].mean(0) for t in ts]); cm=np.stack([c[t-1] for t in ts]); ok=np.stack([(run[t-1]>=150+S)&~z['fell'][t-S-150 if t>S+150 else 0:t].any(0) for t in ts])
    v,w,C=mv[ok],mw[ok],cm[ok]; s=np.linalg.norm(C[:,:2],axis=1); go=s>.05
    cos=(v*C[:,:2]).sum(1)/np.maximum(np.linalg.norm(v,axis=1)*s,1e-9)
    print(f'== {n}: windows {len(v)}, command speed zero {np.mean(s<1e-3):.3f}, all zero {np.mean((s<1e-3)&(np.abs(C[:,2])<1e-3)):.3f}, |cmd| pct 10/50/90 of moving {np.round(np.percentile(s[go],[10,50,90]),2)}, cmd mean {np.round(C.mean(0),3)} std {np.round(C.std(0),3)}')
    print('  cos all',round(float(cos[go].mean()),3),' by |cmd|:',{f'{a}-{b}':(round(float(cos[(s>a)&(s<=b)].mean()),3),int(((s>a)&(s<=b)).sum())) for a,b in ((.05,.1),(.1,.2),(.2,.3),(.3,.5),(.5,1.5)) if ((s>a)&(s<=b)).any()})
    for i,k in enumerate('xy'): A=np.stack([C[:,0],C[:,1],C[:,2],np.ones(len(C))],1); print(f'  v{k} = [cx cy cwz 1] .',np.round(np.linalg.lstsq(A,v[:,i],rcond=None)[0],3),'residual rms',round(float((v[:,i]-A@np.linalg.lstsq(A,v[:,i],rcond=None)[0]).std()),3))
    print('  wz =',np.round(np.linalg.lstsq(A,w,rcond=None)[0],3),'residual rms',round(float((w-A@np.linalg.lstsq(A,w,rcond=None)[0]).std()),3))
    st=np.abs(C).max(1)<1e-3; print('  standing: v mean',np.round(v[st].mean(0),3),'wz',round(float(w[st].mean()),3),'| height',round(float(z['height'].mean()),3),'pitch deg',round(float(np.degrees(z['pitch'].mean())),2),'roll',round(float(np.degrees(z['roll'].mean())),2))
for n,p in zip(sys.argv[1::2],sys.argv[2::2]): show(n,load(p))
