import time
import requests
import numpy as np
import pandas as pd

BASE = "https://api.jolpi.ca/ergast/f1/2026"
RACE_PTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
SPRINT_PTS = [8, 7, 6, 5, 4, 3, 2, 1]
TODAY = pd.Timestamp.today().strftime("%Y-%m-%d")

def get(path="", **params):
    url = f"{BASE}/{path}.json" if path else f"{BASE}.json"
    r = requests.get(url, params={"limit": 100, **params}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} từ {r.url}\n{r.text[:300]}")
    return r.json()["MRData"]

def get_all_races(path, result_key="Results"):
    """Lấy toàn bộ kết quả của mùa, tự phân trang và gộp theo chặng."""
    by_round, offset = {}, 0
    while True:
        data = get(path, offset=offset)
        total = int(data["total"])
        for race in data["RaceTable"]["Races"]:
            rnd = race["round"]
            if rnd in by_round:
                by_round[rnd][result_key].extend(race[result_key])
            else:
                by_round[rnd] = race
        offset += 100
        if offset >= total:
            break
        time.sleep(0.5)  # tránh rate limit
    return list(by_round.values())

def is_dnf(status):
    return not (status == "Finished" or status.startswith("+"))

def load_season():
    st = get("driverStandings")["StandingsTable"]["StandingsLists"][0]["DriverStandings"]
    current = {s["Driver"]["driverId"]: float(s["points"]) for s in st}

    races = get_all_races("results")
    schedule = get()["RaceTable"]["Races"]
    done = {r["round"] for r in races}
    # chỉ giữ chặng chưa có kết quả VÀ chưa diễn ra (tránh chặng Jolpica cập nhật chậm)
    remaining = [r for r in schedule if r["round"] not in done and r["date"] >= TODAY]

    rows = [
        (int(r["round"]), x["Driver"]["driverId"], int(x["position"]), is_dnf(x["status"]))
        for r in races for x in r["Results"]
    ]
    df = pd.DataFrame(rows, columns=["rnd", "drv", "pos", "dnf"])
    return current, df, remaining

def estimate_strength(df, decay=0.85):
    latest = df["rnd"].max()
    df = df.assign(w=decay ** (latest - df["rnd"]), score=-df["pos"])

    def wavg(g):
        return np.average(g["score"], weights=g["w"])

    strength = df.groupby("drv")[["score", "w"]].apply(wavg)
    dnf_rate = df.groupby("drv")["dnf"].mean().clip(0.02, 0.30)
    return strength, dnf_rate

def countback_base(df, drivers):
    """Số lần về nhất/nhì/ba của mỗi tay đua trong các chặng chính đã đua."""
    out = np.zeros((3, len(drivers)))
    idx = {d: i for i, d in enumerate(drivers)}
    for k in range(3):
        counts = df[df["pos"] == k + 1].groupby("drv").size()
        for d, c in counts.items():
            if d in idx:
                out[k, idx[d]] = c
    return out

def simulate(current, df, strength, dnf_rate, remaining, active,
             n_sims=20000, temp=3.0, seed=0):
    rng = np.random.default_rng(seed)
    drivers = list(current)
    n = len(drivers)
    mu = strength.reindex(drivers).fillna(strength.min()).to_numpy()
    dnf = dnf_rate.reindex(drivers).fillna(0.10).to_numpy()
    inactive = np.array([d not in active for d in drivers])

    pts = np.tile(np.array([current[d] for d in drivers]), (n_sims, 1))
    cb = countback_base(df, drivers)                     # (3, n)
    cb = np.tile(cb[:, None, :], (1, n_sims, 1)).copy()  # (3, sims, n)
    sims = np.arange(n_sims)

    def run(points_table, with_dnf, is_main):
        perf = mu / temp + rng.gumbel(size=(n_sims, n))
        if with_dnf:
            perf[rng.random(perf.shape) < dnf] = -np.inf
        perf[:, inactive] = -np.inf               
        order = np.argsort(-perf, axis=1)
        for rank, p in enumerate(points_table):
            np.add.at(pts, (sims, order[:, rank]), p)
        if is_main:
            for k in range(3):
                np.add.at(cb[k], (sims, order[:, k]), 1)

    for race in remaining:
        if "Sprint" in race:
            run(SPRINT_PTS, with_dnf=False, is_main=False)
        run(RACE_PTS, with_dnf=True, is_main=True)

    # khóa xếp hạng: điểm, rồi số lần thắng, nhì, ba (hòa điểm)
    key = pts + cb[0] * 1e-3 + cb[1] * 1e-6 + cb[2] * 1e-9
    return drivers, pts, key

def summarize(drivers, pts, key, current, top_k=6):
    final_rank = (-key).argsort(axis=1).argsort(axis=1) + 1
    out = pd.DataFrame({"driver": drivers, "points_now": [current[d] for d in drivers]})
    for k in range(1, top_k + 1):
        out[f"P(P{k})"] = (final_rank == k).mean(axis=0)
    out["exp_points"] = pts.mean(axis=0)
    return out.sort_values("exp_points", ascending=False).reset_index(drop=True)

if __name__ == "__main__":
    current, df, remaining = load_season()
    print("Số chặng đã có kết quả:", df["rnd"].nunique())
    print("Còn lại:", [r["raceName"] for r in remaining])
    print("Có sprint:", [("Sprint" in r) for r in remaining])

    strength, dnf_rate = estimate_strength(df)
    active = set(df.loc[df["rnd"] == df["rnd"].max(), "drv"])
    print("Tay đua tham gia mô phỏng:", sorted(active))

    drivers, pts, key = simulate(current, df, strength, dnf_rate, remaining, active)
    result = summarize(drivers, pts, key, current)

    pd.set_option("display.width", 160)
    print(result.head(10).round(3).to_string(index=False))