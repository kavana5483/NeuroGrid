import io, json, sqlite3, os
import numpy as np, pandas as pd, joblib
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.responses import FileResponse, Response, HTMLResponse
from fastapi.staticfiles import StaticFiles
import core

app = FastAPI(title="Neuro-Genetic Smart Grid (academic simulation)")
DBP = f"{core.ROOT}/data/runs.db"; S = {"df": None, "model": None}

def db():
    os.makedirs(os.path.dirname(DBP), exist_ok=True); c = sqlite3.connect(DBP)
    c.execute("create table if not exists runs(id integer primary key, ts text default current_timestamp, kind text, label text, params text, result text)"); return c

def df():
    if S["df"] is None:
        if not os.path.exists(core.DATA):
            os.makedirs(os.path.dirname(core.DATA), exist_ok=True); core.generate().to_csv(core.DATA, index=False)
        S["df"] = core.clean(pd.read_csv(core.DATA))[0]
    return S["df"]

def model():
    if S["model"] is None:
        if not os.path.exists(core.MODEL): raise HTTPException(400, "No trained model yet. Train the neural network first.")
        S["model"] = joblib.load(core.MODEL)
    return S["model"]

@app.get("/api/dataset/status")
def status():
    d = df(); return dict(rows=len(d), start=str(d.timestamp.min()), end=str(d.timestamp.max()), sources=d.data_source.value_counts().to_dict(), model_trained=os.path.exists(core.MODEL))

@app.post("/api/dataset/generate")
def gen(body: dict = Body(default={})):
    d = core.generate(int(body.get("seed", 42)), int(body.get("days", 365))); d.to_csv(core.DATA, index=False); S["df"] = d; S["model"] = None
    if os.path.exists(core.MODEL): os.remove(core.MODEL)
    return status()

@app.post("/api/dataset/upload")
async def upload(file: UploadFile = File(...)):
    try: d, rep = core.clean(pd.read_csv(io.BytesIO(await file.read())))
    except Exception as e: raise HTTPException(400, str(e))
    d.to_csv(core.DATA, index=False); S["df"] = d; S["model"] = None
    if os.path.exists(core.MODEL): os.remove(core.MODEL)
    return dict(report=rep, **status())

@app.get("/api/dataset/preview")
def preview(n: int = 50): return json.loads(df().head(n).to_json(orient="records", date_format="iso"))

@app.get("/api/dataset/summary")
def summary():
    d = df(); z = d.groupby("zone").demand_mw.agg(["mean", "min", "max", "std"]).round(2)
    return dict(per_zone=z.to_dict("index"), temperature=d.temperature_c.describe().round(2).to_dict(), missing=int(d.isna().sum().sum()), **status())

@app.get("/api/dataset/sample.csv")
def sample(): df(); return FileResponse(core.DATA, filename="sample_electricity_simulated.csv")

@app.post("/api/train")
def train(body: dict = Body(default={})):
    S["model"] = core.train(df(), int(body.get("epochs", 60)), tuple(body.get("hidden", (48, 24))), int(body.get("seed", 42))); return S["model"]["result"]

@app.get("/api/model")
def model_info(): return model()["result"]

@app.post("/api/forecast")
def fc(body: dict = Body(default={})):
    dem, sol, wind, hrs, times = core.forecast(df(), model(), float(body.get("temp_delta", 0)))
    t = dem.sum(1); k = int(t.argmax())
    return dict(times=times, hours=hrs, zones=core.ZONES, demand=dem.round(2).tolist(), solar=sol.round(1).tolist(), wind=wind.round(1).tolist(), peak_mw=float(t.max()), peak_time=times[k], total_mwh=float(t.sum()))

def save(kind, label, req, res):
    c = db(); cur = c.execute("insert into runs(kind,label,params,result) values(?,?,?,?)", (kind, label, json.dumps(req), json.dumps(res))); c.commit(); i = cur.lastrowid; c.close(); return i

@app.post("/api/optimize")
def opt(body: dict = Body(default={})):
    res = core.pipeline(df(), model(), body); res["id"] = save("optimize", body.get("label") or res["scenario"], body, res); return res

@app.post("/api/scenario")
def scen(body: dict = Body(default={})):
    n = core.pipeline(df(), model(), {**body, "scenario": None}); s = core.pipeline(df(), model(), body)
    g, h = n["ga"], s["ga"]
    chg = [f"Conventional generation {h['conv_mwh'] - g['conv_mwh']:+.0f} MWh, renewable use {h['renew_mwh'] - g['renew_mwh']:+.0f} MWh, battery discharge {h['batt_discharge_mwh'] - g['batt_discharge_mwh']:+.0f} MWh vs normal.",
           f"Unserved energy {g['unserved_mwh']:.1f} → {h['unserved_mwh']:.1f} MWh; essential-service supply {g['essential_sat']:.1f}% → {h['essential_sat']:.1f}%."]
    out = dict(normal=n, scenario=s, changes=chg + s["explanations"]); out["id"] = save("scenario", s["scenario"], body, out); return out

@app.get("/api/history")
def hist():
    c = db(); rows = c.execute("select id,ts,kind,label,result from runs order by id desc").fetchall(); c.close(); o = []
    for i, ts, k, l, r in rows:
        r = json.loads(r); g = (r.get("ga") or r["scenario"]["ga"]); o.append(dict(id=i, ts=ts, kind=k, label=l, cost=g["cost"], unserved_mwh=g["unserved_mwh"], J=g["J"]))
    return o

def run(i):
    c = db(); r = c.execute("select kind,label,params,result,ts from runs where id=?", (i,)).fetchone(); c.close()
    if not r: raise HTTPException(404, "Run not found")
    return dict(kind=r[0], label=r[1], params=json.loads(r[2]), result=json.loads(r[3]), ts=r[4])

@app.get("/api/history/{i}")
def one(i: int): return run(i)

@app.get("/api/compare")
def cmp(a: int, b: int):
    f = lambda i: (lambda r: r["result"].get("ga") and r["result"] or r["result"]["scenario"])(run(i))
    k = ["J", "cost", "unserved_mwh", "peak_mw", "loss_mwh", "renew_util", "essential_sat"]
    A, B = f(a), f(b); return dict(a=dict(id=a, params=run(a)["params"], **{x: A["ga"][x] for x in k}), b=dict(id=b, params=run(b)["params"], **{x: B["ga"][x] for x in k}))

def flat(i):
    r = run(i)["result"]; r = r if "ga" in r else r["scenario"]; rows = []
    for t, h in enumerate(r["hours"]):
        row = dict(hour=h)
        for z, n in enumerate(core.ZONES): row[f"demand_{n}"] = r["demand"][t][z]; row[f"ga_alloc_{n}"] = r["ga"]["A"][t][z]; row[f"baseline_alloc_{n}"] = r["base"]["A"][t][z]
        row.update(ga_conv=r["ga"]["conv"][t], ga_renew=r["ga"]["ru"][t], ga_battery=r["ga"]["B"][t], ga_soc=r["ga"]["soc"][t]); rows.append(row)
    return r, pd.DataFrame(rows)

@app.get("/api/export/{i}.csv")
def export(i: int): return Response(flat(i)[1].to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename=run_{i}.csv"})

@app.get("/api/report/{i}", response_class=HTMLResponse)
def report(i: int):
    r, t = flat(i); g, b = r["ga"], r["base"]; k = ["cost", "unserved_mwh", "peak_mw", "loss_mwh", "renew_util", "essential_sat"]
    tr = "".join(f"<tr><td>{x}</td><td>{b[x]:.2f}</td><td>{g[x]:.2f}</td></tr>" for x in k if g[x] is not None and b[x] is not None)
    ex = "".join(f"<li>{e}</li>" for e in r["explanations"])
    return f"<html><body style='font-family:sans-serif;max-width:800px;margin:2em auto'><h1>Run #{i} report ({r['scenario']})</h1><p><i>Academic simulation; synthetic data unless uploaded.</i></p><p>GA params: {r['ga_info']['params']}</p><table border=1 cellpadding=6><tr><th>Metric</th><th>Baseline</th><th>GA</th></tr>{tr}</table><h3>Explanation</h3><ul>{ex}</ul>{t.round(1).to_html(index=False)}<script>window.print()</script></body></html>"

app.mount("/", StaticFiles(directory=f"{core.ROOT}/frontend", html=True), name="ui")
