"""score_run.py RUN : the marks of PASS_MARKS.md and the run beside Isaac's baseline and the uncorrected port run"""
import sys,glob,numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E
def load(p): e=E(glob.glob(p+"/events*")[0],size_guidance={"scalars":0}); e.Reload(); return e
r="Reward_per_step/legs/"; K={"cos":"Metrics/sport/cos","ratio":"Metrics/sport/speed_ratio","lin_err":"Metrics/sport/lin_err","ang_err":"Metrics/sport/ang_err","swing":r+"feet_swing_height_tracking","pass":r+"feet_pass","steps/s":"Feet/steps_per_s","stepping":"Feet/robots_stepping","both_down":"Feet/both_down","orientation":r+"orientation","fell %/step":"Env/fell","episode s":"Env/episode_s","warm over":"Env/enabled","std":"Learning/legs/std","ms":"Stats/ms_per_env_step","cap ankles %":"Speed_cap/share_ankles","cap all %":"Speed_cap/share_all","cap run":"Speed_cap/longest_run","slipping":"Feet/slipping","broken":"Env/broken"}
new=load(sys.argv[1]); old=[load(p) for g in ("*fixed_25k","*25k_to_50k") for p in glob.glob("logs/skrl/locomanip_marl/"+g)[:1]]  # niraj has these runs
def ser(es,k):
    s=[x for e in es if k in e.Tags()["scalars"] for x in e.Scalars(k)]; return np.array([x.step for x in s]),np.array([x.value for x in s])
def m(es,k,a,b): s,v=ser(es,k); w=(s>=a)&(s<=b); return np.nanmean(v[w]) if w.any() else np.nan
end=ser([new],K["swing"])[0].max(); C=[c for c in (1000,5000,10000,15000,20000,24500,30000,35000,40000,45000,50000,55000,60000,65000,70000) if c<=end]
print("last step",end); print("%-13s"%"",*("%7d"%c for c in C))
for n,k in K.items():
    f=100 if "%" in n else 1; print("%-13s"%n,*("%7.3f"%(f*m([new],k,c-500,c+500)) for c in C)); 
    if n in("cos","ratio","swing","pass","steps/s"): print("%-13s"%"  uncorrected",*("%7.3f"%m(old,k,c-500,c+500) if c<=50000 else "      -" for c in C))
I={"cos":(0,.02,.05,.12,.16,.39,.80,None,None,.91),"ratio":(1.62,1.51,.40,.53,.75,.62,.74,None,None,.90),"swing":(.42,.47,.58,.78,1.65,2.20,2.67,None,None,3.16),"pass":(.032,.036,.081,.171,.190,.208,.221,None,None,.263)}
for n,v in I.items(): print("%-13s"%("Isaac "+n),*("%7.3f"%x if x is not None else "      -" for x,_ in zip(v,C)))
if end>=25000:
    s,p=(m([new],K[k],24000,25000) for k in("swing","pass")); print("\nMARK 1, 24-25k: swing %.3f pass %.3f ->"%(s,p),"DELAY GONE" if s>=1.29 and p>=.165 else "NO CHANGE" if s<=.75 else "FASTER BUT STILL LATE")
s,p,q=(m([new],K[k],end-1000,end) for k in("swing","pass","ratio")); print("MARK 2, last 1,000 steps: swing %.3f pass %.3f ratio %.3f ->"%(s,p,q),"WALKS (good)" if s>=1.39 and p>=.217 and q>=.64 else "NOT MET")
