import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from predict_f1 import (
    load_season,
    estimate_strength,
    simulate,
    summarize,
)

st.set_page_config(
    page_title="F1 2026 Championship Predictor",
    page_icon="🏎️",
    layout="wide",
)

st.title("🏎️ F1 2026 Championship Monte Carlo Predictor")
st.caption("Mô phỏng Monte Carlo kết quả mùa giải F1 2026 dựa trên dữ liệu từ Jolpica/Ergast API")


@st.cache_data(ttl=1800, show_spinner="Đang tải dữ liệu mùa giải F1 2026...")
def fetch_season_data():
    return load_season()


# --- Sidebar: Tham số mô phỏng ---
st.sidebar.header("⚙️ Tham số mô phỏng")
n_sims = st.sidebar.slider("Số lần mô phỏng (n_sims)", 2000, 50000, 20000, step=2000)
decay = st.sidebar.slider("Hệ số suy giảm phong độ (decay)", 0.50, 0.99, 0.85, step=0.01)
temp = st.sidebar.slider("Độ ngẫu nhiên (temp)", 1.0, 6.0, 3.0, step=0.2)
top_k = st.sidebar.slider("Số thứ hạng hiển thị (top_k)", 3, 10, 6)
seed = st.sidebar.number_input("Random seed", min_value=0, value=0, step=1)

if st.sidebar.button("🔄 Tải lại dữ liệu API"):
    st.cache_data.clear()
    st.rerun()

# --- Tải dữ liệu & Chạy mô phỏng ---
try:
    current, df, remaining = fetch_season_data()
except Exception as e:
    st.error(f"Không thể tải dữ liệu từ API: {e}")
    st.stop()

if df.empty:
    st.warning("Chưa có dữ liệu chặng đua nào.")
    st.stop()

strength, dnf_rate = estimate_strength(df, decay=decay)
active = set(df.loc[df["rnd"] == df["rnd"].max(), "drv"])
drivers, pts, key = simulate(
    current,
    df,
    strength,
    dnf_rate,
    remaining,
    active,
    n_sims=n_sims,
    temp=temp,
    seed=int(seed),
)
result = summarize(drivers, pts, key, current, top_k=top_k)

# --- KPIs Tổng quan ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Số chặng đã đua", int(df["rnd"].nunique()))
col2.metric("Số chặng còn lại", len(remaining))
col3.metric("Chặng còn lại có Sprint", sum("Sprint" in r for r in remaining))
col4.metric("Tay đua đang thi đấu", len(active))

with st.expander("📅 Danh sách các chặng còn lại"):
    if remaining:
        rem_df = pd.DataFrame(
            [
                {
                    "Round": r.get("round"),
                    "Chặng đua": r.get("raceName"),
                    "Ngày": r.get("date"),
                    "Có Sprint": "Có" if "Sprint" in r else "Không",
                }
                for r in remaining
            ]
        )
        st.dataframe(rem_df, use_container_width=True, hide_index=True)
    else:
        st.info("Mùa giải đã kết thúc!")

# --- Tabs hiển thị ---
tab1, tab2, tab3 = st.tabs([
    "🏆 Xác suất Vô địch & Thứ hạng",
    "📈 Phân bố Điểm & Phong độ",
    "📊 Lịch sử Chặng đua",
])

with tab1:
    st.subheader("Xác suất vô địch (P1) và Thứ hạng Top K")
    top_drivers = result.head(10).copy()

    c1, c2 = st.columns(2)
    with c1:
        fig_p1 = px.bar(
            top_drivers,
            x="driver",
            y="P(P1)",
            text=top_drivers["P(P1)"].map(lambda x: f"{x:.1%}"),
            title="Xác suất Vô địch (P1) - Top 10",
            labels={"driver": "Tay đua", "P(P1)": "Xác suất P1"},
            color="P(P1)",
            color_continuous_scale="Viridis",
        )
        fig_p1.update_layout(yaxis_tickformat=".0%", showlegend=False)
        st.plotly_chart(fig_p1, use_container_width=True)

    with c2:
        prob_cols = [f"P(P{k})" for k in range(1, top_k + 1)]
        melted = top_drivers.melt(
            id_vars="driver",
            value_vars=prob_cols,
            var_name="Thứ hạng",
            value_name="Xác suất",
        )
        fig_stack = px.bar(
            melted,
            x="driver",
            y="Xác suất",
            color="Thứ hạng",
            title=f"Phân bố xác suất từ P1 đến P{top_k} - Top 10",
            labels={"driver": "Tay đua"},
        )
        fig_stack.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig_stack, use_container_width=True)

    st.markdown("#### Bảng tổng hợp xác suất & điểm kỳ vọng")
    display_df = result.copy()
    for col in [f"P(P{k})" for k in range(1, top_k + 1)]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.1%}")
    display_df["exp_points"] = display_df["exp_points"].round(1)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Điểm hiện tại vs Điểm kỳ vọng & Chỉ số đầu vào")

    c1, c2 = st.columns(2)
    with c1:
        top10_names = result["driver"].head(10).tolist()
        idx_map = {d: i for i, d in enumerate(drivers)}
        box_data = []
        for d in top10_names:
            d_pts = pts[:, idx_map[d]]
            # Lấy mẫu tối đa 2000 điểm để vẽ mượt
            sample_pts = d_pts[:2000] if len(d_pts) > 2000 else d_pts
            for p in sample_pts:
                box_data.append({"Tay đua": d, "Điểm cuối mùa": p})
        box_df = pd.DataFrame(box_data)
        fig_box = px.box(
            box_df,
            x="Tay đua",
            y="Điểm cuối mùa",
            title="Phân bố điểm cuối mùa (Monte Carlo) - Top 10",
            color="Tay đua",
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    with c2:
        metrics_df = pd.DataFrame({
            "driver": drivers,
            "strength": strength.reindex(drivers).values,
            "dnf_rate": dnf_rate.reindex(drivers).values,
        }).dropna()
        fig_scatter = px.scatter(
            metrics_df,
            x="strength",
            y="dnf_rate",
            text="driver",
            title="Phong độ ước lượng (Strength) vs Tỷ lệ DNF",
            labels={"strength": "Strength (cao hơn = tốt hơn)", "dnf_rate": "Tỷ lệ DNF"},
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    st.subheader("Lịch sử vị trí qua từng chặng đã đua")
    top10_drivers = result["driver"].head(10).tolist()
    hist_df = df[df["drv"].isin(top10_drivers)].copy()
    fig_hist = px.line(
        hist_df,
        x="rnd",
        y="pos",
        color="drv",
        markers=True,
        title="Thứ hạng qua các chặng - Top 10",
        labels={"rnd": "Chặng (Round)", "pos": "Vị trí", "drv": "Tay đua"},
    )
    fig_hist.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_hist, use_container_width=True)
