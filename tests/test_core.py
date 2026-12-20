import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
import numpy as np, core
cfg = dict(core.DEF_CFG)
def mk():
    dem = np.tile([200., 100., 200., 50.], (24, 1)); sol = np.zeros(24); sol[8:16] = 100; return dem, sol, np.full(24, 40.)
def test_power_balance_and_soc():
    dem, sol, wind = mk(); r = np.random.default_rng(0)
    s = core.simulate(r.random((24, 4)), r.uniform(-1, 1, 24), dem, cfg, sol, wind)
    assert s["residual"] < 1e-6
    assert s["soc"].min() >= cfg["soc_min"] * cfg["batt_cap"] - 1e-6 and s["soc"].max() <= cfg["soc_max"] * cfg["batt_cap"] + 1e-6
    assert (s["conv"] <= cfg["conv_cap"] + 1e-9).all() and (s["A"] >= 0).all()
def test_essential_priority_and_unmet():
    dem, sol, wind = mk(); c = {**cfg, "conv_cap": 100., "batt_cap": 0., "batt_pmax": 0.}
    s = core.simulate(np.ones((24, 4)), np.zeros(24), dem, c, np.zeros(24), np.zeros(24))
    assert np.allclose(s["A"][:, 3], 50) and (s["A"][:, :3].sum(1) < 350 - 50).all() and s["residual"] < 1e-6
    assert core.terms(s, dem, c)["unserved"] > 0
def test_fitness_zero_unserved_when_supply_ample():
    dem, sol, wind = mk(); t = core.terms(core.simulate(np.ones((24, 4)), np.zeros(24), dem, cfg, sol, wind), dem, cfg)
    assert t["unserved"] == 0 and t["essential"] == 0
def test_demand_response_preserves_energy():
    dem = np.random.default_rng(1).uniform(50, 300, (24, 4)); n, d = core.demand_response(dem, cfg, list(range(24)))
    assert d["energy_preserved"] and d["essential_untouched"] and d["peak_after"] <= d["peak_before"]
def test_forecast_to_optimization_pipeline():
    df = core.generate(days=40); b = core.train(df, epochs=8)
    r = core.pipeline(df, b, {"ga": {"pop": 16, "gens": 8}, "demand_response": True})
    assert len(r["demand"]) == 24 and r["ga_info"]["final_best"] <= r["ga_info"]["initial_best"] + 1e-9
    assert r["ga"]["balance_residual"] < 1e-6 and b["result"]["ann"]["MAE"] > 0
