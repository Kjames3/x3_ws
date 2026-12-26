import sys,json,logging
from pathlib import Path
sys.path.insert(0,'/home/kamren/Researcher/llm_trial/motion'); logging.disable(50)
import numpy as np, phase7, phase8
from phase8 import twin
class P(phase8.Planner):
    """adaptive/early as published; reach5 = look 5 m ahead, no warning; brake = the warning's braking, 3.2 m."""
    def __init__(s,kind,lane,mirror):
        super().__init__('adaptive' if kind=='adaptive' else 'early',lane,mirror); s.kind=kind
    def __call__(s,pos,people,now=None,route=None):
        orig,of=phase7.plan,phase8.forecast
        if s.kind=='reach5': phase8.forecast=lambda *a:9.0
        if s.kind=='brake': phase7.plan=lambda *a,**k:orig(*a,**{**k,'reach':3.2})
        try: return super().__call__(pos,people,now,route)
        finally: phase7.plan,phase8.forecast=orig,of
m=int(sys.argv[1]); sim=phase8.fixture(Path.home()/'x3_ws',m); out=[]
for lane in twin.LANES:
  for case in('straight','turn','pair'):
    for f in(.8,1.2):
      for r in(False,True):
        for k in('adaptive','reach5','brake','early'):
          w=phase8.trial(sim,lane,case,k,f,m,r,planner=P(k,lane,m))
          out.append({q:w[q] for q in('lane','case','factor','mirror','reactive','policy','clean_goal','contact','goal','min_gap')})
json.dump(out,open(sys.argv[2],'w'))
