import numpy as np
import sys
D,P=sys.argv[1:3]  # Isaac's nominal_sampled.npz, the port's probe_policy.py --dump file
for n,p in (('Isaac',D),('port',P)):
    z=np.load(p); c=z['cmd'].astype('f4'); v=z['vel_b'].astype('f4'); w=z['yaw_rate'].astype('f4'); f=z['fell']; T,E=f.shape; S=70
    ch=np.zeros((T,E),bool); ch[1:]=np.abs(np.diff(c,axis=0)).max(-1)>1e-6
    # raw command changes per robot-minute; a low-passed command changes every step
    print('==',n,'steps',T,'robots',E,'| share of steps the command moves',round(float(ch.mean()),4),'| jumps >0.05 per robot-min',round(float((np.abs(np.diff(c,axis=0)).max(-1)>.05).sum()/(T*E*.01/60)),2))
    cs=np.cumsum(np.concatenate([np.zeros((1,E,2)),v]),0); cw=np.cumsum(np.concatenate([np.zeros((1,E)),w]),0); cc=np.cumsum(np.concatenate([np.zeros((1,E,3)),c]),0)
    ts=np.arange(S,T+1,10); mv=(cs[ts]-cs[ts-S])/S; mw=(cw[ts]-cw[ts-S])/S; mc=(cc[ts]-cc[ts-S])/S; bad=np.cumsum(np.concatenate([np.zeros((1,E)),f]),0); ok=(bad[ts-1]-bad[np.maximum(ts-S-150,0)])==0
    since=np.zeros((T,E)); last=np.full(E,-9999)
    J=np.zeros((T,E),bool); J[1:]=np.abs(c[1:]-c[:-1]).max(-1)>1e-6
    for t in range(T): last=np.where(J[t],t,last); since[t]=t-last
    a=since[ts-1]; e=np.linalg.norm(mv-mc[...,:2],axis=-1); ew=np.abs(mw-mc[...,2]); s=np.linalg.norm(mc[...,:2],axis=-1); cos=(mv*mc[...,:2]).sum(-1)/np.maximum(np.linalg.norm(mv,axis=-1)*s,1e-9); go=s>.05
    print('  stride-mean, all steps: cos',round(float(cos[ok&go].mean()),3),'lin err',round(float(e[ok].mean()),3),'ang err',round(float(ew[ok].mean()),3),'moving share',round(float(go[ok].mean()),3))
    for lo,hi in ((0,1),(1,50),(50,100),(100,200),(200,400),(400,99999)):
        k=ok&(a>=lo)&(a<hi); g=k&go; print(f'   {lo/100}-{hi/100}s since the command moved: share {k[ok].mean() if 0 else (k.sum()/ok.sum()):.3f} cos {cos[g].mean() if g.any() else np.nan:.3f} lin {e[k].mean() if k.any() else np.nan:.3f} ang {ew[k].mean() if k.any() else np.nan:.3f}')
    for nm,k in (('standing',(s<.02)&(np.abs(mc[...,2])<.02)),('turn only',(s<.02)&(np.abs(mc[...,2])>.1)),('forward',(mc[...,0]>.1)&(np.abs(mc[...,1])<.05)),('backward',(mc[...,0]<-.1)&(np.abs(mc[...,1])<.05)),('sideways',(np.abs(mc[...,1])>.1)&(np.abs(mc[...,0])<.05))):
        k=k&ok; g=k&go; print(f'   {nm}: share {k.sum()/ok.sum():.3f} cos {cos[g].mean() if g.any() else np.nan:.3f} lin {e[k].mean():.3f} ang {ew[k].mean():.3f} lin err pct 50/90/99 {np.round(np.percentile(e[k],[50,90,99]),3)}')
    r=np.where(ok&go,1-cos,np.nan); per=np.nanmean(r,0); per=np.sort(per[np.isfinite(per)])[::-1]; print('  of all the (1-cos), the worst 5 % of robots hold',round(float(per[:max(1,len(per)//20)].sum()/per.sum()),2),'| robots with mean cos <0.5:',round(float((per>.5).mean()),3),'median robot cos',round(float(1-np.median(per)),3))
