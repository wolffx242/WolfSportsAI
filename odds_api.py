
from datetime import datetime, timezone
from pathlib import Path
import json
import requests
import pandas as pd

BASE="https://api.the-odds-api.com/v4"
SPORT_KEYS={"NBA":"basketball_nba","NFL":"americanfootball_nfl","MLB":"baseball_mlb","NHL":"icehockey_nhl"}
DEFAULT_REGIONS="us"
QUOTA_FILE=Path(__file__).parent/"data"/"odds_api_quota.json"
QUOTA_FILE.parent.mkdir(parents=True,exist_ok=True)

class OddsAPIQuotaError(RuntimeError):
    pass

def _quota_int(v):
    try:
        return int(v)
    except Exception:
        return None

def get_quota_status():
    try:
        if QUOTA_FILE.exists():
            return json.loads(QUOTA_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"remaining":None,"used":None,"last_cost":None,"blocked":False,"updated_at":None,"message":None}

def _save_quota(headers=None, blocked=None, message=None):
    current=get_quota_status()
    h=headers or {}
    rem=_quota_int(h.get("x-requests-remaining"))
    used=_quota_int(h.get("x-requests-used"))
    cost=_quota_int(h.get("x-requests-last"))
    if rem is not None: current["remaining"]=rem
    if used is not None: current["used"]=used
    if cost is not None: current["last_cost"]=cost
    if blocked is not None: current["blocked"]=bool(blocked)
    if message is not None: current["message"]=str(message)[:500]
    current["updated_at"]=datetime.now(timezone.utc).isoformat()
    try:
        QUOTA_FILE.write_text(json.dumps(current,indent=2),encoding="utf-8")
    except Exception:
        pass
    return current

def quota_allows_request(reserve=3):
    q=get_quota_status()
    if q.get("blocked"):
        # Quotas reset monthly. Do not leave the app permanently locked after a prior 401.
        # Once the calendar month changes, allow one normal request to re-check the provider.
        try:
            updated=datetime.fromisoformat(str(q.get("updated_at") or "").replace("Z","+00:00"))
            now=datetime.now(timezone.utc)
            if (updated.year,updated.month)!=(now.year,now.month):
                q["blocked"]=False
                q["message"]="Monthly quota block cleared for recheck."
                QUOTA_FILE.write_text(json.dumps(q,indent=2),encoding="utf-8")
            else:
                return False
        except Exception:
            return False
    remaining=q.get("remaining")
    return remaining is None or int(remaining) > int(reserve)

NBA_PROPS=[
 "player_points","player_rebounds","player_assists","player_threes",
 "player_points_rebounds_assists","player_points_rebounds",
 "player_points_assists","player_rebounds_assists","player_blocks",
 "player_steals","player_turnovers"
]
NFL_PROPS=[
 "player_pass_yds","player_pass_tds","player_pass_attempts",
 "player_pass_completions","player_pass_interceptions","player_rush_yds",
 "player_rush_attempts","player_receptions","player_reception_yds",
 "player_anytime_td"
]

def _get(path,key,params=None,force=False):
    if not key:
        raise RuntimeError("Add your The Odds API key in Settings.")
    if not force and not quota_allows_request():
        q=get_quota_status()
        raise OddsAPIQuotaError(
            f"Odds API credit saver is active. Remaining credits: {q.get('remaining')}. "
            "WolfSportsAI is using cached lines until credits are available again."
        )
    p=dict(params or {})
    p["apiKey"]=key
    r=requests.get(BASE+path,params=p,timeout=30)
    if r.ok:
        _save_quota(r.headers,blocked=False,message=None)
        return r.json(),r.headers

    body=r.text[:500]
    blocked=False
    try:
        payload=r.json()
        blocked=payload.get("error_code")=="OUT_OF_USAGE_CREDITS"
    except Exception:
        blocked="OUT_OF_USAGE_CREDITS" in body.upper()

    _save_quota(r.headers,blocked=blocked,message=body)
    if blocked:
        raise OddsAPIQuotaError(
            "The Odds API monthly quota has been reached. WolfSportsAI will stop live odds requests "
            "and continue using the newest cached lines."
        )
    raise RuntimeError(f"Odds API {r.status_code}: {body}")

def featured(sport,key,regions=DEFAULT_REGIONS):
    data,h=_get(f"/sports/{SPORT_KEYS[sport]}/odds",key,{
      "regions":regions,"markets":"h2h,spreads,totals",
      "oddsFormat":"american","dateFormat":"iso"
    })
    now=datetime.now(timezone.utc).isoformat()
    rows=[]
    for ev in data:
        for book in ev.get("bookmakers",[]):
            for market in book.get("markets",[]):
                for out in market.get("outcomes",[]):
                    rows.append({
                      "captured_at":now,"sport":sport,"event_id":ev.get("id"),
                      "commence_time":ev.get("commence_time"),
                      "home_team":ev.get("home_team"),"away_team":ev.get("away_team"),
                      "bookmaker":book.get("title"),"market":market.get("key"),
                      "outcome":out.get("name"),"point":out.get("point"),
                      "price":out.get("price")
                    })
    return pd.DataFrame(rows),h

def scores(sport,key):
    data,h=_get(f"/sports/{SPORT_KEYS[sport]}/scores",key,{
      "daysFrom":3,"dateFormat":"iso"
    })
    now=datetime.now(timezone.utc).isoformat()
    rows=[]
    for ev in data:
        sm={x.get("name"):x.get("score") for x in (ev.get("scores") or [])}
        home,away=ev.get("home_team"),ev.get("away_team")
        rows.append({
          "event_id":ev.get("id"),"sport":sport,"commence_time":ev.get("commence_time"),
          "home_team":home,"away_team":away,
          "home_score":pd.to_numeric(sm.get(home),errors="coerce"),
          "away_score":pd.to_numeric(sm.get(away),errors="coerce"),
          "completed":int(bool(ev.get("completed"))),"updated_at":now
        })
    return pd.DataFrame(rows),h

def events(sport,key):
    return _get(f"/sports/{SPORT_KEYS[sport]}/events",key,{"dateFormat":"iso"})

def event_props(sport,event_id,key,regions=DEFAULT_REGIONS):
    if sport not in ("NBA","NFL"):
        return pd.DataFrame(),{}
    markets=NBA_PROPS if sport=="NBA" else NFL_PROPS
    data,h=_get(f"/sports/{SPORT_KEYS[sport]}/events/{event_id}/odds",key,{
      "regions":regions,"markets":",".join(markets),
      "oddsFormat":"american","dateFormat":"iso"
    })
    now=datetime.now(timezone.utc).isoformat()
    rows=[]
    for book in data.get("bookmakers",[]):
        for market in book.get("markets",[]):
            for out in market.get("outcomes",[]):
                rows.append({
                  "captured_at":now,"sport":sport,"event_id":data.get("id"),
                  "commence_time":data.get("commence_time"),
                  "home_team":data.get("home_team"),"away_team":data.get("away_team"),
                  "bookmaker":book.get("title"),"market":market.get("key"),
                  "player_name":out.get("description") or "Unknown",
                  "side":out.get("name"),"point":out.get("point"),"price":out.get("price")
                })
    return pd.DataFrame(rows),h


def upcoming_events(sport,key):
    """Return normalized upcoming events from The Odds API events endpoint."""
    data,h=events(sport,key)
    now=datetime.now(timezone.utc).isoformat()
    rows=[]
    for ev in data or []:
        ct=ev.get("commence_time")
        if not ct:
            continue
        rows.append({
            "event_id":ev.get("id"),
            "sport":sport,
            "commence_time":ct,
            "home_team":ev.get("home_team"),
            "away_team":ev.get("away_team"),
            "source":"The Odds API",
            "updated_at":now,
        })
    x=pd.DataFrame(rows)
    if len(x):
        x["commence_time"]=pd.to_datetime(x["commence_time"],utc=True,errors="coerce")
        x=x[x["commence_time"].notna()]
        x=x[x["commence_time"]>=pd.Timestamp.now(tz="UTC")-pd.Timedelta(hours=3)]
        x=x.sort_values("commence_time")
        x["commence_time"]=x["commence_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return x,h

