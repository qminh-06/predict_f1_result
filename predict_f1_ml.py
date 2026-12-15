"""
Dự đoán F1 mùa 2027 bằng nhiều mô hình Machine Learning (scikit-learn).
Mục tiêu:
1. Thu thập dữ liệu nhiều mùa (2024-2026) từ Jolpica F1 API.
2. Feature Engineering (tạo đặc trưng từ lịch sử: phong độ gần đây, đội đua, grid, tỷ lệ DNF).
3. Chia tập Train/Test theo thời gian (Train: 2024-2025, Test: 2026) để tránh rò rỉ dữ liệu (data leakage).
4. So sánh nhiều mô hình ML: Linear/Ridge, RandomForest, GradientBoosting, HistGradientBoosting, MLP (Neural Net).
5. Dùng mô hình tốt nhất dự đoán bảng xếp hạng Pre-season 2027.
"""

import time
import requests
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.neural_network import MLPRegressor

RACE_PTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
TRAIN_SEASONS = [2024, 2025]
TEST_SEASON = 2026
TARGET_SEASON = 2027

def get_json(url, **params):
    r = requests.get(url, params={"limit": 100, **params}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} từ {r.url}\n{r.text[:200]}")
    return r.json()["MRData"]


def fetch_season_results(season):
    """Tải toàn bộ kết quả chặng chính của 1 mùa giải."""
    base = f"https://api.jolpi.ca/ergast/f1/{season}"
    by_round, offset = {}, 0
    while True:
        data = get_json(f"{base}/results.json", offset=offset)
        total = int(data["total"])
        for race in data["RaceTable"]["Races"]:
            rnd = race["round"]
            if rnd in by_round:
                by_round[rnd]["Results"].extend(race["Results"])
            else:
                by_round[rnd] = race
        offset += 100
        if offset >= total:
            break
        time.sleep(0.3)

    rows = []
    for race in by_round.values():
        rnd = int(race["round"])
        circuit = race["Circuit"]["circuitId"]
        for res in race["Results"]:
            status = res["status"]
            is_dnf = int(not (status == "Finished" or status.startswith("+")))
            grid = int(res["grid"]) if int(res["grid"]) > 0 else 20
            rows.append({
                "season": season,
                "round": rnd,
                "circuit": circuit,
                "driver": res["Driver"]["driverId"],
                "constructor": res["Constructor"]["constructorId"],
                "grid": grid,
                "position": int(res["position"]),
                "points": float(res["points"]),
                "dnf": is_dnf,
            })
    return pd.DataFrame(rows)


def build_features(df):
    """
    Tạo đặc trưng (Feature Engineering) chỉ dùng thông tin QUÁ KHỨ (shift(1))
    để tránh data leakage khi dự đoán chặng hiện tại.
    """
    df = df.sort_values(["season", "round", "driver"]).reset_index(drop=True)

    # Phong độ tay đua trong 5 chặng gần nhất
    g_drv = df.groupby("driver")
    df["drv_avg_pos_5"] = g_drv["position"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["drv_avg_pts_5"] = g_drv["points"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["drv_dnf_rate_10"] = g_drv["dnf"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())

    # Sức mạnh đội đua (Constructor) trong 5 chặng gần nhất
    g_con = df.groupby("constructor")
    df["con_avg_pos_5"] = g_con["position"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    df["con_avg_pts_5"] = g_con["points"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())

    # Thành tích trung bình của tay đua tại chính trường đua này
    df["drv_circuit_avg_pos"] = df.groupby(["driver", "circuit"])["position"].transform(lambda s: s.shift(1).expanding().mean())

    # Điền giá trị thiếu cho các chặng đầu tiên
    fill_defaults = {
        "drv_avg_pos_5": 11.0,
        "drv_avg_pts_5": 2.0,
        "drv_dnf_rate_10": 0.10,
        "con_avg_pos_5": 11.0,
        "con_avg_pts_5": 2.0,
        "drv_circuit_avg_pos": 11.0,
    }
    df = df.fillna(fill_defaults)
    return df

FEATURE_COLS = [
    "round",
    "grid",
    "drv_avg_pos_5",
    "drv_avg_pts_5",
    "drv_dnf_rate_10",
    "con_avg_pos_5",
    "con_avg_pts_5",
    "drv_circuit_avg_pos",
]

def get_models():
    """Danh sách các mô hình ML để thử nghiệm và so sánh."""
    return {
        "LinearRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Ridge (L2)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=6, random_state=42
        ),
        "MLP (Neural Net)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)),
        ]),
    }

def evaluate_models(train_df, test_df):
    X_train, y_train = train_df[FEATURE_COLS], train_df["position"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["position"]
    results = []
    fitted = {}
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        results.append({"model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        fitted[name] = model

    res_df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    return res_df, fitted

def get_feature_importance(model, X_test, y_test):
    """Đo mức độ quan trọng của từng feature bằng Permutation Importance."""
    perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
    return (
        pd.DataFrame({"feature": FEATURE_COLS, "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def predict_2027_preseason(best_model, full_df, rmse, n_sims=5000, seed=42):
    """
    Dự đoán bảng xếp hạng Pre-season 2027:
    - Kết hợp giá trị dự đoán từ ML với sai số RMSE để mô phỏng Monte Carlo xác suất vô địch & Top 3.
    - Trả về cả bảng xếp hạng Tay đua (WDC) và Đội đua (WCC).
    """
    try:
        sched = get_json(f"https://api.jolpi.ca/ergast/f1/{TARGET_SEASON}.json")["RaceTable"]["Races"]
        n_races = len(sched) if sched else 24
    except Exception:
        n_races = 24

    latest_2026 = (
        full_df[full_df["season"] == TEST_SEASON]
        .sort_values("round")
        .groupby("driver")
        .last()
        .reset_index()
    )

    drivers = latest_2026["driver"].tolist()
    constructors = latest_2026["constructor"].tolist()
    n_drv = len(drivers)

    # Dự đoán vị trí trung bình của từng tay đua qua n_races chặng
    base_pos = np.zeros((n_races, n_drv))
    for i, (_, row) in enumerate(latest_2026.iterrows()):
        X_pred = pd.DataFrame([{
            "round": rnd,
            "grid": row["drv_avg_pos_5"],
            "drv_avg_pos_5": row["drv_avg_pos_5"],
            "drv_avg_pts_5": row["drv_avg_pts_5"],
            "drv_dnf_rate_10": row["drv_dnf_rate_10"],
            "con_avg_pos_5": row["con_avg_pos_5"],
            "con_avg_pts_5": row["con_avg_pts_5"],
            "drv_circuit_avg_pos": row["drv_circuit_avg_pos"],
        } for rnd in range(1, n_races + 1)])
        base_pos[:, i] = best_model.predict(X_pred)

    # Mô phỏng Monte Carlo dựa trên độ bất định (RMSE) của mô hình ML
    rng = np.random.default_rng(seed)
    total_pts = np.zeros((n_sims, n_drv))
    sims_idx = np.arange(n_sims)

    for rnd_idx in range(n_races):
        noise = rng.normal(0, rmse, size=(n_sims, n_drv))
        sim_pos = base_pos[rnd_idx][None, :] + noise
        order = np.argsort(sim_pos, axis=1)  # vị trí nhỏ hơn = xếp trên
        for rank, p in enumerate(RACE_PTS):
            np.add.at(total_pts, (sims_idx, order[:, rank]), p)

    final_rank = (-total_pts).argsort(axis=1).argsort(axis=1) + 1
    wdc_df = pd.DataFrame({
        "driver": drivers,
        "constructor": constructors,
        "avg_pred_pos": np.round(base_pos.mean(axis=0), 2),
        "exp_2027_points": np.round(total_pts.mean(axis=0), 1),
        "P(WDC)": np.round((final_rank == 1).mean(axis=0), 3),
        "P(Top3)": np.round((final_rank <= 3).mean(axis=0), 3),
    }).sort_values("exp_2027_points", ascending=False).reset_index(drop=True)

    wcc_df = (
        wdc_df.groupby("constructor", as_index=False)["exp_2027_points"]
        .sum()
        .sort_values("exp_2027_points", ascending=False)
        .reset_index(drop=True)
    )
    return wdc_df, wcc_df

if __name__ == "__main__":
    print("Đang tải dữ liệu các mùa 2024-2026...")
    dfs = [fetch_season_results(y) for y in TRAIN_SEASONS + [TEST_SEASON]]
    raw_df = pd.concat(dfs, ignore_index=True)
    df = build_features(raw_df)

    train_df = df[df["season"].isin(TRAIN_SEASONS)]
    test_df = df[df["season"] == TEST_SEASON]

    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}\n")
    eval_table, fitted_models = evaluate_models(train_df, test_df)
    print("=== SO SÁNH CÁC MÔ HÌNH ML (Đánh giá trên mùa 2026) ===")
    print(eval_table.to_string(index=False))

    best_name = eval_table.iloc[0]["model"]
    best_rmse = float(eval_table.iloc[0]["RMSE"])
    print(f"\n-> Mô hình tốt nhất (MAE thấp nhất): {best_name} (RMSE={best_rmse:.3f})")

    print("\n=== MỨC ĐỘ QUAN TRỌNG CỦA CÁC ĐẶC TRƯNG (Permutation Importance) ===")
    imp_df = get_feature_importance(fitted_models[best_name], test_df[FEATURE_COLS], test_df["position"])
    print(imp_df.to_string(index=False))

    # Huấn luyện lại mô hình tốt nhất trên toàn bộ dữ liệu 2024-2026 để dự đoán 2027
    best_model = fitted_models[best_name]
    best_model.fit(df[FEATURE_COLS], df["position"])

    wdc_2027, wcc_2027 = predict_2027_preseason(best_model, df, rmse=best_rmse)
    print(f"\n=== DỰ ĐOÁN TAY ĐUA (WDC) PRE-SEASON {TARGET_SEASON} ({best_name}) ===")
    print(wdc_2027.head(15).to_string(index=False))

    print(f"\n=== DỰ ĐOÁN ĐỘI ĐUA (WCC) PRE-SEASON {TARGET_SEASON} ===")
    print(wcc_2027.to_string(index=False))
