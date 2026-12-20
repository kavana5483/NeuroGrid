"""Core: synthetic data, ANN forecasting, simulation model, GA, baseline, demand response."""
import os, copy, time
import numpy as np, pandas as pd, joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ZONES = ["Residential", "Commercial", "Industrial", "Essential"]
BASE = np.array([260., 180., 300., 60.])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = f"{ROOT}/datasets/electricity.csv"
MODEL = f"{ROOT}/models/ann.joblib"
REQ = ["timestamp", "zone", "demand_mw", "temperature_c", "humidity", "hour", "day_of_week", "holiday", "solar_mw", "wind_mw"]
DEF_CFG = dict(conv_cap=650., conv_cost=60., solar_cost=5., wind_cost=8., batt_cap=400., batt_pmax=100.,
               eff_c=.95, eff_d=.95, soc0=.5, soc_min=.1, soc_max=.9, zone_cap=[380., 260., 420., 100.],
               loss_k=[1.2e-4, 1e-4, 8e-5, 1e-4], renew_scale=1.)
DEF_W = dict(cost=1., unserved=10., loss=1., peak=1., curtail=.5, essential=20.)

# ---------------- data ----------------
def generate(seed=42, days=365):
    r = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=days * 24, freq="h"); n = len(ts)
    h = ts.hour.values; dow = ts.dayofweek.values; doy = ts.dayofyear.values
    hol = np.asarray(ts.strftime("%m-%d").isin(["01-01", "01-26", "08-15", "10-02", "12-25"])).astype(int)
    we = (dow >= 5) | (hol == 1)
    temp = 24 + 8 * np.sin(2 * np.pi * (doy - 100) / 365) + 5 * np.sin(2 * np.pi * (h - 9) / 24) + r.normal(0, 1.2, n)
    hum = np.clip(60 + 15 * np.cos(2 * np.pi * (doy - 200) / 365) - 8 * np.sin(2 * np.pi * (h - 9) / 24) + r.normal(0, 4, n), 20, 100)
    g = lambda c, w: np.exp(-((h - c) / w) ** 2)
    hot = np.clip(temp - 26, 0, None)
    prof = [(.65 + .3 * g(20, 2.5) + .15 * g(7, 2)) * np.where(we, 1.08, 1) * (1 + .02 * hot),
            (.45 + .55 * ((h >= 9) & (h <= 18))) * np.where(we, .65, 1) * (1 + .01 * hot),
            (.8 + .15 * ((h >= 8) & (h <= 20))) * np.where(we, .88, 1),
            .9 + .1 * g(19, 4)]
    sol = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None) * (1 - .5 * (r.random(n) < .3) * r.random(n)) * 220
    wind = np.clip(70 + 30 * np.sin(2 * np.pi * (h + 3) / 24) + r.normal(0, 20, n), 0, None)
    out = []
    for i, z in enumerate(ZONES):
        d = BASE[i] * prof[i] * (1 + r.normal(0, .03, n))
        d = d * np.where(r.random(n) < .004, 1.15 + .2 * r.random(n), 1)  # occasional spikes
        out.append(pd.DataFrame(dict(timestamp=ts, zone=z, demand_mw=d.round(2), temperature_c=temp.round(2), humidity=hum.round(1),
                                     hour=h, day_of_week=dow, holiday=hol, solar_mw=sol.round(2), wind_mw=wind.round(2), data_source="simulated")))
    return pd.concat(out, ignore_index=True)

def clean(df):
    miss = [c for c in REQ if c not in df.columns]
    if miss: raise ValueError(f"Missing required columns: {miss}")
    df = df.copy(); n0 = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "zone"]).drop_duplicates(["timestamp", "zone"])
    bad = set(df.zone) - set(ZONES)
    if bad: raise ValueError(f"Unknown zones {sorted(bad)}; expected {ZONES}")
    num = [c for c in REQ if c not in ("timestamp", "zone")]
    df = df.sort_values(["zone", "timestamp"]); nm = int(df[num].isna().sum().sum())
    df[num] = df.groupby("zone")[num].transform(lambda s: s.interpolate(limit_direction="both"))
    if df[num].isna().any().any(): raise ValueError("Columns contain no usable values")
    if (df.demand_mw < 0).any(): raise ValueError("demand_mw has negative values")
    if df.timestamp.nunique() < 24 * 10: raise ValueError("Need at least 10 days of hourly data")
    if "data_source" not in df: df["data_source"] = "uploaded"
    return df.reset_index(drop=True), dict(rows=len(df), missing_values_filled=nm, duplicates_or_invalid_dropped=n0 - len(df))

# ---------------- ANN ----------------
FC = ["lag1", "lag24", "lag168", "temperature_c", "humidity", "hs", "hc", "day_of_week", "holiday"] + ["z_" + z for z in ZONES]

def _prep(df, scales):
    f = df.sort_values(["zone", "timestamp"]).copy()
    f["scale"] = f.zone.map(scales); g = f.groupby("zone")["demand_mw"]
    for k, l in (("lag1", 1), ("lag24", 24), ("lag168", 168)): f[k] = g.shift(l) / f.scale
    f["hs"] = np.sin(2 * np.pi * f.hour / 24); f["hc"] = np.cos(2 * np.pi * f.hour / 24)
    for z in ZONES: f["z_" + z] = (f.zone == z).astype(float)
    f["y"] = f.demand_mw / f.scale
    return f.dropna(subset=["lag168"]).sort_values("timestamp")

def metrics(y, p):
    e = y - p; nz = y > 0
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                R2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), MAPE=float((np.abs(e[nz]) / y[nz]).mean() * 100))

def train(df, epochs=60, hidden=(48, 24), seed=42):
    ts = np.sort(df.timestamp.unique()); t1 = ts[int(len(ts) * .7)]; t2 = ts[int(len(ts) * .85)]
    scales = df[df.timestamp <= t1].groupby("zone").demand_mw.mean().to_dict()  # scales from training period only
    f = _prep(df, scales)
    tr, va, te = f[f.timestamp <= t1], f[(f.timestamp > t1) & (f.timestamp <= t2)], f[f.timestamp > t2]
    sx = StandardScaler().fit(tr[FC]); Xtr, Xva, Xte = (sx.transform(d[FC]) for d in (tr, va, te))
    m = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam", learning_rate_init=2e-3, batch_size=128, random_state=seed)
    trl, val, best, bv = [], [], None, 1e9
    for _ in range(epochs):
        m.partial_fit(Xtr, tr.y.values)
        trl.append(float(np.mean((m.predict(Xtr) - tr.y.values) ** 2))); v = float(np.mean((m.predict(Xva) - va.y.values) ** 2)); val.append(v)
        if v < bv: bv, best = v, copy.deepcopy(m)
    m = best; te = te.copy(); te["pred"] = m.predict(Xte) * te.scale; te["base"] = te.lag24 * te.scale
    res = dict(ann=metrics(te.demand_mw.values, te.pred.values), baseline_prev_day=metrics(te.demand_mw.values, te.base.values),
               per_zone={z: metrics(d.demand_mw.values, d.pred.values) for z, d in te.groupby("zone")},
               train_loss=trl, val_loss=val, best_epoch=int(np.argmin(val)) + 1,
               split=dict(train_end=str(pd.Timestamp(t1)), val_end=str(pd.Timestamp(t2)), n_train=len(tr), n_val=len(va), n_test=len(te)))
    s = te.groupby("timestamp")[["demand_mw", "pred", "base"]].sum().tail(168)
    res["series"] = dict(t=[str(x) for x in s.index], actual=s.demand_mw.round(1).tolist(), predicted=s.pred.round(1).tolist(), baseline=s.base.round(1).tolist())
    b = dict(model=m, sx=sx, scales=scales, result=res, hidden=hidden, seed=seed)
    os.makedirs(os.path.dirname(MODEL), exist_ok=True); joblib.dump(b, MODEL)
    return b

def forecast(df, b, temp_delta=0.):
    """Recursive 24h forecast; weather = same hour of last observed day (+ optional delta)."""
    last = df.timestamp.max()
    H = {z: list(df[df.zone == z].sort_values("timestamp").demand_mw.values[-168:]) for z in ZONES}
    d1 = df[df.timestamp > last - pd.Timedelta(hours=24)]
    wx = d1.groupby("hour")[["temperature_c", "humidity"]].mean()
    d7 = df[df.timestamp > last - pd.Timedelta(hours=168)].drop_duplicates("timestamp").groupby("hour")[["solar_mw", "wind_mw"]].mean()
    times = [last + pd.Timedelta(hours=k + 1) for k in range(24)]
    out = np.zeros((24, 4))
    for k, t in enumerate(times):
        rows = []
        for i, z in enumerate(ZONES):
            s = b["scales"][z]; hz = H[z]
            rows.append([hz[-1] / s, hz[-24] / s, hz[-168] / s, wx.temperature_c[t.hour] + temp_delta, wx.humidity[t.hour],
                         np.sin(2 * np.pi * t.hour / 24), np.cos(2 * np.pi * t.hour / 24), t.dayofweek, 0] + [float(i == j) for j in range(4)])
        p = b["model"].predict(b["sx"].transform(pd.DataFrame(rows, columns=FC)))
        for i, z in enumerate(ZONES):
            v = max(float(p[i]) * b["scales"][z], 0.); out[k, i] = v; H[z].append(v)
    hrs = [t.hour for t in times]
    return out, np.array([d7.solar_mw[h] for h in hrs]), np.array([d7.wind_mw[h] for h in hrs]), hrs, [str(t) for t in times]

# ---------------- grid simulation + objective ----------------
def simulate(F, b, dem, cfg, sol, wind):
    """Repairs a candidate schedule into a feasible one and computes power flows.
    F[t,z]: fraction of min(demand, zone cap) delivered; b[t] in [-1,1]: battery discharge(+)/charge(-) as fraction of max power.
    Balance each hour: renewable_used + conventional + battery = delivered + losses; losses_z = k_z * P_z^2."""
    T = len(dem); ren = sol + wind; k = np.array(cfg["loss_k"]); zc = np.array(cfg["zone_cap"])
    cap = cfg["batt_cap"]; lo, hi = cfg["soc_min"] * cap, cfg["soc_max"] * cap; soc = cfg["soc0"] * cap
    ec, ed = cfg["eff_c"], cfg["eff_d"]
    A = np.zeros((T, 4)); B = np.zeros(T); conv = np.zeros(T); ru = np.zeros(T); loss = np.zeros(T); S = np.zeros(T); need_a = np.zeros(T); rep = 0.
    for t in range(T):
        a = np.clip(F[t], 0, 1) * np.minimum(dem[t], zc); a0 = a.sum()
        bt = float(np.clip(b[t], -1, 1)) * cfg["batt_pmax"]
        bt = min(bt, max((soc - lo) * ed, 0)) if bt > 0 else max(bt, -max((hi - soc) / ec, 0))
        avail = ren[t] + cfg["conv_cap"] + bt
        for _ in range(6):  # repair: shed non-essential first, essential last
            d = a.sum() + (k * a * a).sum() - avail
            if d <= 1e-9: break
            ne = a[:3].sum()
            if ne > 1e-9: a[:3] *= max(0., 1 - min(d * 1.1, ne) / ne)
            else: a[3] = max(0., a[3] - d * 1.1)
        rep += a0 - a.sum(); need = a.sum() + (k * a * a).sum()
        if bt > need: bt = need
        r = min(ren[t], max(need - bt, 0)); c = min(max(need - bt - r, 0), cfg["conv_cap"])
        soc = soc - bt / ed if bt > 0 else soc - bt * ec
        A[t], B[t], conv[t], ru[t], loss[t], S[t], need_a[t] = a, bt, c, r, (k * a * a).sum(), soc, need
    rc = (sol * cfg["solar_cost"] + wind * cfg["wind_cost"]) / np.maximum(ren, 1e-9)
    return dict(A=A, B=B, conv=conv, ru=ru, loss=loss, soc=S, ren=ren, rc=rc, need=need_a, repair_mw=rep,
                residual=float(np.abs(ru + conv + B - need_a).max()))

def terms(s, dem, cfg):
    tot = dem.sum(); A = s["A"]
    return dict(cost=(s["conv"] * cfg["conv_cost"] + s["ru"] * s["rc"]).sum() / (tot * cfg["conv_cost"] + 1e-9),
                unserved=(dem - A).clip(0).sum() / tot, loss=s["loss"].sum() / tot, peak=A.sum(1).max() / max(dem.sum(1).max(), 1e-9),
                curtail=(s["ren"] - s["ru"]).sum() / max(s["ren"].sum(), 1e-9), essential=(dem[:, 3] - A[:, 3]).clip(0).sum() / max(dem[:, 3].sum(), 1e-9))

def J(s, dem, cfg, w):
    t = terms(s, dem, cfg); return float(sum(w[q] * v for q, v in t.items())), {q: float(w[q] * v) for q, v in t.items()}

def summarize(s, dem, cfg, w):
    A = s["A"]; j, comp = J(s, dem, cfg, w); ren = s["ren"].sum()
    return dict(J=j, components=comp, cost=float((s["conv"] * cfg["conv_cost"] + s["ru"] * s["rc"]).sum()),
                unserved_mwh=float((dem - A).clip(0).sum()), peak_mw=float(A.sum(1).max()), loss_mwh=float(s["loss"].sum()),
                renew_util=float(s["ru"].sum() / ren * 100) if ren > 1e-9 else None, curtail_mwh=float((s["ren"] - s["ru"]).sum()),
                essential_sat=float(A[:, 3].sum() / dem[:, 3].sum() * 100), conv_mwh=float(s["conv"].sum()), renew_mwh=float(s["ru"].sum()),
                batt_discharge_mwh=float(s["B"].clip(0).sum()), batt_charge_mwh=float((-s["B"]).clip(0).sum()),
                balance_residual=s["residual"], soc_min=float(s["soc"].min()), soc_max=float(s["soc"].max()), repaired_mw=float(s["repair_mw"]),
                A=A.round(2).tolist(), conv=s["conv"].round(2).tolist(), ru=s["ru"].round(2).tolist(), B=s["B"].round(2).tolist(),
                soc=s["soc"].round(2).tolist(), loss=s["loss"].round(3).tolist())

# ---------------- optimisers ----------------
def baseline(dem, cfg, sol, wind):
    """Rule-based: serve everything (essential-first repair), charge battery 11-15h, discharge 18-22h. Hours are step indices mapped by caller."""
    T = len(dem); b = np.zeros(T)
    return b

def baseline_rule(dem, cfg, sol, wind, hours):
    b = np.array([-1. if 11 <= h <= 15 else 1. if 18 <= h <= 22 else 0. for h in hours])
    return simulate(np.ones((len(dem), 4)), b, dem, cfg, sol, wind)

def ga(dem, sol, wind, cfg, w, pop=60, gens=120, cx=.8, mut=.05, elite=2, seed=1, tk=3):
    r = np.random.default_rng(seed); T = len(dem); n = 5 * T
    lo = np.r_[np.zeros(4 * T), -np.ones(T)]; hi = np.ones(n)
    P = lo + (hi - lo) * r.random((pop, n)); P[:, :4 * T] = 1 - .4 * r.random((pop, 4 * T)) ** 6  # feasible-biased init
    sim = lambda x: simulate(x[:4 * T].reshape(T, 4), x[4 * T:], dem, cfg, sol, wind)
    ev = lambda x: J(sim(x), dem, cfg, w)[0]
    t0 = time.time(); fit = np.array([ev(x) for x in P]); init = float(fit.min())
    H = dict(best=[], avg=[], diversity=[]); snaps = []
    for g in range(gens):
        o = np.argsort(fit); H["best"].append(float(fit[o[0]])); H["avg"].append(float(fit.mean())); H["diversity"].append(float(P.std(0).mean()))
        if g % 5 == 0 or g == gens - 1: snaps.append(dict(gen=g, fitness=float(fit[o[0]]), served=sim(P[o[0]])["A"].sum(1).round(1).tolist()))
        E = P[o[:elite]].copy(); idx = r.integers(0, pop, (pop, tk)); par = P[idx[np.arange(pop), fit[idx].argmin(1)]]; ch = par.copy()
        for i in range(0, pop - 1, 2):
            if r.random() < cx:
                m = r.random(n) < .5; ch[i, m], ch[i + 1, m] = par[i + 1, m], par[i, m]  # uniform crossover
        ch += (r.random(ch.shape) < mut) * r.normal(0, .25 * (1 - g / gens) + .02, ch.shape)  # gaussian mutation, decaying step
        ch = np.clip(ch, lo, hi); ch[:elite] = E; P = ch; fit = np.array([ev(x) for x in P])
    o = np.argsort(fit); H["best"].append(float(fit[o[0]])); H["avg"].append(float(fit.mean())); H["diversity"].append(float(P.std(0).mean()))
    best = P[o[0]]; s = sim(best)
    return s, dict(history=H, snapshots=snaps, initial_best=init, final_best=float(fit[o[0]]), seconds=time.time() - t0,
                   params=dict(pop=pop, gens=gens, crossover=cx, mutation=mut, elite=elite, seed=seed, tournament=tk), chromosome=best.round(4).tolist())

def demand_response(dem, cfg, hours, frac=.15, hi_q=.85, n_off=8):
    tot = dem.sum(1); peak = np.where(tot >= np.quantile(tot, hi_q))[0]; off = np.argsort(tot)[:n_off]
    new = dem.copy(); flex = [1, 2]; pool = np.zeros(2); sched = []
    price = lambda h: cfg["conv_cost"] * (1.3 if 18 <= h <= 22 else .8 if h < 6 else 1.)
    sav = 0.
    for t in peak:
        mv = dem[t, flex] * frac; new[t, flex] -= mv; pool += mv; sav += mv.sum() * price(hours[t])
        sched += [dict(hour=int(hours[t]), zone=ZONES[z], delta_mw=float(-mv[i])) for i, z in enumerate(flex)]
    add = pool / len(off)
    for t in off:
        new[t, flex] += add; sav -= add.sum() * price(hours[t])
        sched += [dict(hour=int(hours[t]), zone=ZONES[z], delta_mw=float(add[i])) for i, z in enumerate(flex)]
    return new, dict(schedule=sched, peak_before=float(tot.max()), peak_after=float(new.sum(1).max()), shifted_mwh=float(pool.sum()),
                     energy_preserved=bool(abs(new.sum() - dem.sum()) < 1e-6), est_savings=float(sav), essential_untouched=bool(np.allclose(new[:, 3], dem[:, 3])))

def pct(base, val):
    return None if base is None or abs(base) < 1e-9 else float((base - val) / base * 100)

def explain(g, bs, dem, hours, dr):
    out = []; hs = np.array(hours); ga_un, bs_un = g["unserved_mwh"], bs["unserved_mwh"]
    if ga_un > 1e-6 or bs_un > 1e-6:
        out.append(f"Supply was insufficient: GA left {ga_un:.1f} MWh unserved (baseline {bs_un:.1f} MWh). Essential-service demand was served at {g['essential_sat']:.1f}% (baseline {bs['essential_sat']:.1f}%) because shortfalls are penalised most heavily there.")
    else: out.append("Supply covered all forecast demand, so no load had to be shed and essential services were served at 100%.")
    ru = np.array(g["ru"]); day = (hs >= 8) & (hs <= 16)
    out.append(f"Renewable utilisation was {g['renew_util']:.1f}% (baseline {bs['renew_util']:.1f}%); {ru[day].sum():.0f} MWh of the {ru.sum():.0f} MWh of renewable energy used fell in the 08-16h solar window." if g["renew_util"] is not None else "No renewable energy was available.")
    B = np.array(g["B"]); dis = np.where(B > 1)[0]
    if len(dis):
        tot = np.array(g["A"]).sum(1); pk = int(tot.argmax())
        out.append(f"Battery discharged {g['batt_discharge_mwh']:.0f} MWh (charged {g['batt_charge_mwh']:.0f} MWh) over hours {sorted(set(int(hs[i]) for i in dis))}; delivered peak was {g['peak_mw']:.0f} MW at {hs[pk]:02d}:00 vs baseline {bs['peak_mw']:.0f} MW.")
    else: out.append("The battery was not used (idle or unavailable).")
    c = g["components"]; top = max(c, key=c.get)
    out.append(f"Largest weighted objective term: {top} ({c[top]:.3f} of J={g['J']:.3f}). Distribution losses: {g['loss_mwh']:.1f} MWh.")
    if dr: out.append(f"Demand response shifted {dr['shifted_mwh']:.0f} MWh of flexible commercial/industrial load out of peak hours, lowering forecast peak from {dr['peak_before']:.0f} to {dr['peak_after']:.0f} MW.")
    return out

def pipeline(df, b, req):
    cfg = {**DEF_CFG, **req.get("config", {})}; w = {**DEF_W, **req.get("weights", {})}; gp = req.get("ga", {}); sc = req.get("scenario") or {}
    name = sc.get("name", "normal"); p = sc.get("pct"); dm = np.ones(4); td = 0.; sm = 1.
    if name == "surge": dm *= 1 + (p if p is not None else .2)
    elif name == "conv_reduction": cfg["conv_cap"] *= 1 - (p if p is not None else .3)
    elif name == "cloudy": sm = 1 - (p if p is not None else .6)
    elif name == "battery_off": cfg["batt_cap"] = 0.; cfg["batt_pmax"] = 0.
    elif name == "heatwave": td = p if p is not None else 8.
    elif name == "industrial_spike": dm[2] *= 1 + (p if p is not None else .4)
    elif name == "combined": dm *= 1.15; cfg["conv_cap"] *= .75; sm = .5; cfg["batt_cap"] = 0.; cfg["batt_pmax"] = 0.
    dem, sol, wind, hrs, times = forecast(df, b, td); dem = dem * dm; sol = sol * sm * cfg["renew_scale"]; wind = wind * cfg["renew_scale"]
    raw = dem.copy(); dr = None
    if req.get("demand_response"):
        dem, dr = demand_response(dem, cfg, hrs, **req.get("dr", {}))
    s, info = ga(dem, sol, wind, cfg, w, **gp); g = summarize(s, dem, cfg, w)
    t0 = time.time(); bsim = baseline_rule(dem, cfg, sol, wind, hrs); bt = time.time() - t0; bs = summarize(bsim, dem, cfg, w)
    imp = {k: pct(bs[k], g[k]) for k in ("cost", "unserved_mwh", "peak_mw", "loss_mwh")}
    tp = dem.sum(1); pk = int(tp.argmax())
    return dict(scenario=name, hours=hrs, times=times, demand=dem.round(2).tolist(), demand_raw=raw.round(2).tolist(), solar=sol.round(2).tolist(), wind=wind.round(2).tolist(),
                config=cfg, weights=w, zones=ZONES, ga=g, base=bs, ga_info=info, baseline_seconds=bt, improvement_pct=imp, demand_response=dr,
                forecast=dict(total_mwh=float(dem.sum()), peak_mw=float(tp.max()), peak_hour=int(hrs[pk]), capacity=cfg["conv_cap"] + float(np.max(sol + wind))),
                explanations=explain(g, bs, dem, hrs, dr))
