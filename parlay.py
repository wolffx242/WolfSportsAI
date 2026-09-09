import numpy as np
import pandas as pd
from analytics import decimal,american

SIZES=[2,3,4,5,6,8,10,12,16]

def score(r,mode):
    p=float(r.model_prob);d=decimal(r.best_price);e=float(r.edge);ev=p*d-1
    if mode=="Highest Chance":base=4*np.log(max(p,1e-8))+1.2*e+.15*np.log(d)
    elif mode=="Best Value":base=2.5*np.log(max(p,1e-8))+2.2*e+ev+.35*np.log(d)
    else:base=2.1*np.log(max(p,1e-8))+1.4*e+.85*np.log(d)+.55*ev

    # Small recency preference: when two legs are similarly strong, take the nearer game.
    try:
        t=pd.to_datetime(r.get("commence_time"),utc=True,errors="coerce")
        if pd.notna(t):
            days=max(0.0,(t-pd.Timestamp.now(tz="UTC")).total_seconds()/86400.0)
            base-=min(days,60.0)*0.012
    except Exception:
        pass
    return base

def _contradicts(candidate,picks):
    """Never put mutually exclusive sides of the same market/game on one ticket."""
    eid=candidate.get("event_id")
    market=str(candidate.get("market","")).lower()
    selection=str(candidate.get("selection","")).lower()
    line=candidate.get("line",np.nan)
    for p in picks:
        if p.get("event_id")!=eid:
            continue
        pm=str(p.get("market","")).lower()
        ps=str(p.get("selection","")).lower()
        pline=p.get("line",np.nan)
        if pm!=market:
            continue
        # Same market + different side in the same game is contradictory for ML/spread/totals.
        if selection!=ps and market in ("moneyline","h2h","spread","spreads","total","totals"):
            return True
        # Duplicate exact selection is also unnecessary.
        if selection==ps:
            try:
                if (pd.isna(line) and pd.isna(pline)) or float(line)==float(pline):
                    return True
            except Exception:
                return True
    return False

def build(df,n,minp,minedge,mode,allow_same):
    if df is None or df.empty:return None
    d=df.copy()
    d=d[pd.to_numeric(d.model_prob,errors="coerce").fillna(0)>=minp]
    d=d[pd.to_numeric(d.edge,errors="coerce").fillna(-99)>=minedge]
    d=d.dropna(subset=["best_price"])
    if d.empty:return None
    d["rank_score"]=d.apply(lambda r:score(r,mode),axis=1)
    # Quality first, then nearer game time as a deterministic tie-breaker.
    d["_start_time"]=pd.to_datetime(d.get("commence_time"),utc=True,errors="coerce")
    d=d.sort_values(["rank_score","model_prob","edge","_start_time"],ascending=[False,False,False,True],na_position="last")
    picks=[];events=set();playerkeys=set()
    for _,r in d.iterrows():
        if not allow_same and r.event_id in events:continue
        if _contradicts(r,picks):continue
        if r.get("leg_type")=="Player Prop":
            pk=(r.event_id,r.get("player_name"),r.get("market"))
            if pk in playerkeys:continue
            playerkeys.add(pk)
        picks.append(r);events.add(r.event_id)
        if len(picks)>=n:break
    legs=pd.DataFrame(picks).drop(columns=["_start_time"],errors="ignore")
    out={"legs":legs,"requested":n,"complete":len(legs)>=n}
    if len(legs)>=2:
        cp=float(np.prod(legs.model_prob.astype(float)))
        cd=float(np.prod([decimal(o) for o in legs.best_price]))
        out.update({"combined_prob":cp,"decimal_odds":cd,"american_odds":american(cd)})
    return out
