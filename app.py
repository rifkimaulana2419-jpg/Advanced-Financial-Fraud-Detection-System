import logging
import traceback
import numpy as np
import pandas as pd
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import fraud_algo

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fraudguard")

FEATURE_COLS = ["amount", "tx_velocity_1h", "distance_km", "hour", "is_night"]
DEFAULT_BATCHES = "1500, 1200, 250, 1800, 850, 400"

app = Dash(__name__, title="FraudGuard Pro — Dash Executive SOC")
server = app.server

PRO_CSS = """
:root {
  --bg: #050a14;
  --panel: rgba(13, 23, 42, 0.88);
  --border: rgba(148, 163, 184, 0.16);
  --text: #f1f5f9;
  --muted: #94a3b8;
  --cyan: #38bdf8;
  --emerald: #10b981;
  --amber: #f59e0b;
  --rose: #fb7185;
  --violet: #a78bfa;
}
*, *::before, *::after { box-sizing: border-box; font-family: "Inter", "Segoe UI", system-ui, sans-serif; }
body {
  margin: 0;
  background:
    radial-gradient(ellipse at 12% 0%, rgba(56, 189, 248, 0.14) 0%, transparent 45%),
    radial-gradient(ellipse at 88% 8%, rgba(167, 139, 250, 0.12) 0%, transparent 45%),
    var(--bg);
  color: var(--text);
}
.shell { display: grid; grid-template-columns: 315px 1fr; min-height: 100vh; }
.sidebar {
  padding: 20px;
  border-right: 1px solid var(--border);
  background: rgba(7, 13, 26, 0.94);
  backdrop-filter: blur(14px);
  display: flex;
  flex-direction: column;
  gap: 13px;
}
.brand-row { display: flex; justify-content: space-between; align-items: center; }
.brand-title { font-size: 18px; font-weight: 800; letter-spacing: -0.02em; }
.brand-pill {
  font-size: 10px; font-weight: 700; padding: 3px 8px; border-radius: 999px;
  background: rgba(16, 185, 129, 0.16); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.35);
}
.brand-sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
.ctrl-group { display: flex; flex-direction: column; gap: 5px; }
.ctrl-label { font-size: 12px; color: #cbd5e1; font-weight: 600; display: flex; justify-content: space-between; }
.text-inp {
  width: 100%; padding: 8px 11px; border-radius: 10px;
  border: 1px solid var(--border); background: #091224; color: var(--text); font-size: 12.5px;
}
.btn-run {
  width: 100%; padding: 11px 14px; border: 0; border-radius: 11px; cursor: pointer;
  font-weight: 700; font-size: 13px; color: #04101f;
  background: linear-gradient(135deg, #38bdf8, #34d399);
}
.main { padding: 20px 24px; display: flex; flex-direction: column; gap: 15px; }
.topbar {
  display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
  padding: 14px 18px; border-radius: 16px; background: var(--panel); border: 1px solid var(--border);
}
.actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.btn-sec {
  padding: 8px 13px; border-radius: 10px; border: 1px solid var(--border);
  background: rgba(15, 28, 52, 0.9); color: var(--text); font-size: 12px; font-weight: 600; cursor: pointer;
}
.btn-sec.active { border-color: var(--cyan); color: #7dd3fc; background: rgba(56, 189, 248, 0.14); }
.badge {
  font-size: 11px; padding: 5px 10px; border-radius: 999px;
  border: 1px solid rgba(56, 189, 248, 0.35); background: rgba(56, 189, 248, 0.12); color: #bae6fd;
}
.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.card {
  background: var(--panel); border: 1px solid var(--border);
  border-radius: 15px; padding: 15px 17px; backdrop-filter: blur(10px);
}
.kpi-title { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
.kpi-val { font-size: 24px; font-weight: 800; margin-top: 6px; letter-spacing: -0.02em; }
.kpi-note { font-size: 11.5px; color: var(--muted); margin-top: 4px; }
.grid-2 { display: grid; grid-template-columns: 2.1fr 1fr; gap: 14px; }
.decision-strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
.dec-box { padding: 10px; border-radius: 11px; background: rgba(9, 18, 36, 0.85); border: 1px solid var(--border); text-align: center; }
.dec-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; }
.dec-num { font-size: 16px; font-weight: 800; margin-top: 3px; }
.table-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
@media (max-width: 1020px) {
  .shell { grid-template-columns: 1fr; }
  .kpi-grid, .grid-2 { grid-template-columns: 1fr; }
}
"""

app.index_string = f"""<!DOCTYPE html>
<html>
  <head>
    {{%metas%}}
    <title>{{%title%}}</title>
    {{%favicon%}}
    {{%css%}}
    <style>{PRO_CSS}</style>
  </head>
  <body>
    {{%app_entry%}}
    <footer>{{%config%}}{{%scripts%}}{{%renderer%}}</footer>
  </body>
</html>"""


def parse_batch_ranges(raw: str, total_rows: int) -> list[tuple[int, int]]:
    sizes = [int(t.strip()) for t in (raw or "").split(",") if t.strip().isdigit() and int(t.strip()) > 0]
    if not sizes:
        sizes = [1500]
    ranges, cur = [], 0
    for sz in sizes:
        if cur >= total_rows:
            break
        nxt = min(cur + sz, total_rows)
        ranges.append((cur, nxt))
        cur = nxt
    if cur < total_rows:
        ranges.append((cur, total_rows))
    return ranges


def run_full_simulation(cost_fp, cost_fn, min_tau, cooldown, psi_thresh, min_psi_rows, batch_raw, seed):
    cfg = fraud_algo.FraudConfig(
        cost_fp=float(cost_fp or 5.0),
        cost_fn=float(cost_fn or 50.0),
        min_tau=float(min_tau or 0.20),
        retrain_cooldown=int(cooldown or 0),
        drift_psi_threshold=float(psi_thresh or 0.20),
        random_state=int(seed or 42),
    )
    df = fraud_algo.generate_fraud_stream(n_rows=12000, seed=cfg.random_state)
    train_df = df.iloc[:6000].reset_index(drop=True)
    stream_df = df.iloc[6000:].reset_index(drop=True)

    algo = fraud_algo.DynamicFraudAlgorithm(cfg)
    fit_summary = algo.fit_dynamic(train_df[FEATURE_COLS], train_df["is_fraud"].to_numpy())

    ranges = parse_batch_ranges(batch_raw, len(stream_df))
    logs_rows = []
    buffer_X = []
    total_approve = total_review = total_block = 0

    for start, end in ranges:
        batch_df = stream_df.iloc[start:end]
        X_b = batch_df[FEATURE_COLS]
        y_b = batch_df["is_fraud"].to_numpy()

        pred_df = algo.predict_transaction(X_b)
        probs = pred_df["p_final"].to_numpy()
        tau = float(algo.tau_star)
        review_low = max(0.05, tau - 0.12)

        block_mask = probs >= tau
        review_mask = (probs >= review_low) & (~block_mask)

        block_cnt = int(np.sum(block_mask))
        review_cnt = int(np.sum(review_mask))
        approve_cnt = int(len(probs) - block_cnt - review_cnt)
        total_block += block_cnt
        total_review += review_cnt
        total_approve += approve_cnt

        y_hat = block_mask.astype(int)
        fp = int(np.sum((y_hat == 1) & (y_b == 0)))
        fn = int(np.sum((y_hat == 0) & (y_b == 1)))
        cost = fp * cfg.cost_fp + fn * cfg.cost_fn
        has_pos = bool(np.any(y_b == 1))
        pr_auc = fraud_algo.compute_pr_auc_np(y_b, probs) if has_pos else np.nan

        buffer_X.append(X_b)
        X_drift = pd.concat(buffer_X, ignore_index=True)
        flushed = len(X_drift) >= int(min_psi_rows or 300)

        seen_df = pd.concat([train_df, stream_df.iloc[:end]], ignore_index=True)
        upd = algo.online_update(
            X_recent=X_drift if flushed else X_b,
            history_X=seen_df[FEATURE_COLS],
            history_y=seen_df["is_fraud"].to_numpy(),
            recent_pr_auc=None if np.isnan(pr_auc) else float(pr_auc),
        )
        if flushed:
            buffer_X.clear()

        logs_rows.append({
            "batch": f"{start}-{end} (n={len(batch_df)})",
            "pr_auc": None if np.isnan(pr_auc) else round(float(pr_auc), 4),
            "cost": round(float(cost), 2),
            "fp": fp,
            "fn": fn,
            "approve": approve_cnt,
            "review": review_cnt,
            "block": block_cnt,
            "max_psi": round(float(upd["max_psi"]), 4),
            "retrained": bool(upd["retrained"]),
            "tau_star": round(float(upd["tau_star"]), 4),
            "buffer_status": f"FLUSH ({len(X_drift)})" if flushed else f"BUFFER ({len(X_drift)}/{int(min_psi_rows or 300)})",
        })

    return {
        "fit_summary": fit_summary,
        "weights": {k: round(float(v), 4) for k, v in algo.weights.items()},
        "logs": logs_rows,
        "decisions": {"APPROVE": total_approve, "REVIEW": total_review, "BLOCK": total_block},
    }


def make_empty_fig(title: str = "") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(9,18,36,0.92)",
        plot_bgcolor="rgba(9,18,36,0.92)",
    )
    return fig


app.layout = html.Div(
    className="shell",
    children=[
        dcc.Store(id="sim-store"),
        dcc.Store(id="step-store", data=0),
        dcc.Store(id="filter-store", data="all"),
        dcc.Interval(id="step-timer", interval=900, disabled=True, n_intervals=0),
        dcc.Download(id="csv-download"),

        html.Aside(
            className="sidebar",
            children=[
                html.Div([
                    html.Div(className="brand-row", children=[
                        html.Div("FraudGuard Pro", className="brand-title"),
                        html.Span("DASH SOC", className="brand-pill"),
                    ]),
                    html.Div("Executive Monitoring · fraud_algo.py", className="brand-sub"),
                ]),
                html.Div(className="ctrl-group", children=[
                    html.Div(className="ctrl-label", children=["Cost FP", html.Span(id="v-fp")]),
                    dcc.Slider(1, 25, 0.5, value=5.0, id="cost-fp"),
                ]),
                html.Div(className="ctrl-group", children=[
                    html.Div(className="ctrl-label", children=["Cost FN", html.Span(id="v-fn")]),
                    dcc.Slider(10, 200, 5, value=50.0, id="cost-fn"),
                ]),
                html.Div(className="ctrl-group", children=[
                    html.Div(className="ctrl-label", children=["Min Tau", html.Span(id="v-tau")]),
                    dcc.Slider(0.05, 0.60, 0.05, value=0.20, id="min-tau"),
                ]),
                html.Div(className="ctrl-group", children=[
                    html.Div(className="ctrl-label", children=["Retrain Cooldown", html.Span(id="v-cd")]),
                    dcc.Slider(0, 5, 1, value=2, id="cooldown"),
                ]),
                html.Div(className="ctrl-group", children=[
                    html.Div(className="ctrl-label", children=["PSI Threshold", html.Span(id="v-psi")]),
                    dcc.Slider(0.05, 0.50, 0.05, value=0.20, id="psi-thresh"),
                ]),
                html.Div(className="ctrl-group", children=[
                    html.Div(className="ctrl-label", children=["Min PSI Rows", html.Span(id="v-buf")]),
                    dcc.Slider(100, 1000, 50, value=300, id="min-psi-rows"),
                ]),
                html.Div(className="ctrl-group", children=[
                    html.Label("Ukuran Batch Fleksibel", className="ctrl-label"),
                    dcc.Input(id="batch-sizes", type="text", value=DEFAULT_BATCHES, className="text-inp"),
                ]),
                html.Div(className="ctrl-group", children=[
                    html.Label("Random Seed", className="ctrl-label"),
                    dcc.Input(id="seed", type="number", value=42, className="text-inp"),
                ]),
                html.Button("Jalankan Simulasi Penuh", id="run-btn", n_clicks=0, className="btn-run"),
            ],
        ),

        html.Main(
            className="main",
            children=[
                html.Div(className="topbar", children=[
                    html.Div([
                        html.H2("Executive Fraud Stream & Drift Telemetry", style={"margin": 0, "fontSize": "19px"}),
                        html.Div(id="step-caption", style={"fontSize": "12px", "color": "#94a3b8"}),
                    ]),
                    html.Div(className="actions", children=[
                        html.Span(id="oof-badge", className="badge"),
                        html.Button("Play Step-by-Step", id="play-btn", n_clicks=0, className="btn-sec"),
                        html.Button("Reset Step", id="reset-step-btn", n_clicks=0, className="btn-sec"),
                        html.Button("Export CSV", id="export-btn", n_clicks=0, className="btn-sec"),
                    ]),
                ]),

                html.Div(id="kpi-row", className="kpi-grid"),

                html.Div(className="grid-2", children=[
                    html.Div(className="card", children=[
                        dcc.Graph(
                            id="main-chart",
                            figure=make_empty_fig("Menunggu simulasi..."),
                            config={"displayModeBar": True, "responsive": True},
                            style={"height": "450px"},
                        ),
                    ]),
                    html.Div(className="card", children=[
                        dcc.Graph(
                            id="weights-chart",
                            figure=make_empty_fig("Ensemble Weights"),
                            config={"displayModeBar": False, "responsive": True},
                            style={"height": "285px"},
                        ),
                        html.Div(id="decision-strip", className="decision-strip"),
                    ]),
                ]),

                html.Div(className="card", children=[
                    html.Div(className="table-head", children=[
                        html.Div("Log Stream per Batch (log_df)", style={"fontWeight": 700, "fontSize": "14px"}),
                        html.Div(className="actions", children=[
                            html.Button("All", id="flt-all", n_clicks=0, className="btn-sec active"),
                            html.Button("Retrained Only", id="flt-retrain", n_clicks=0, className="btn-sec"),
                            html.Button("Buffered", id="flt-buf", n_clicks=0, className="btn-sec"),
                        ]),
                    ]),
                    dash_table.DataTable(
                        id="log-table",
                        sort_action="native",
                        page_size=10,
                        style_table={"overflowX": "auto"},
                        style_header={
                            "backgroundColor": "#091224",
                            "color": "#94a3b8",
                            "border": "1px solid rgba(148,163,184,0.18)",
                            "fontWeight": "700",
                            "fontSize": "12px",
                        },
                        style_cell={
                            "backgroundColor": "rgba(13,23,42,0.75)",
                            "color": "#e2e8f0",
                            "border": "1px solid rgba(148,163,184,0.12)",
                            "fontSize": "12px",
                            "padding": "8px 10px",
                        },
                    ),
                ]),
            ],
        ),
    ],
)


@app.callback(
    Output("v-fp", "children"), Output("v-fn", "children"), Output("v-tau", "children"),
    Output("v-cd", "children"), Output("v-psi", "children"), Output("v-buf", "children"),
    Input("cost-fp", "value"), Input("cost-fn", "value"), Input("min-tau", "value"),
    Input("cooldown", "value"), Input("psi-thresh", "value"), Input("min-psi-rows", "value"),
)
def sync_ctrl_labels(fp, fn, tau, cd, psi, buf):
    return f"{fp:.1f}", f"{fn:.0f}", f"{tau:.2f}", f"{cd}", f"{psi:.2f}", f"{buf}"


@app.callback(
    Output("sim-store", "data"),
    Output("step-store", "data"),
    Output("step-timer", "disabled"),
    Output("play-btn", "children"),
    Output("play-btn", "className"),
    Input("run-btn", "n_clicks"),
    State("cost-fp", "value"), State("cost-fn", "value"), State("min-tau", "value"),
    State("cooldown", "value"), State("psi-thresh", "value"), State("min-psi-rows", "value"),
    State("batch-sizes", "value"), State("seed", "value"),
)
def trigger_sim(n_clicks, cost_fp, cost_fn, min_tau, cooldown, psi_thresh, min_psi_rows, batch_raw, seed):
    log.info("trigger_sim n_clicks=%s batch_raw=%r seed=%r", n_clicks, batch_raw, seed)
    data = run_full_simulation(cost_fp, cost_fn, min_tau, cooldown, psi_thresh, min_psi_rows, batch_raw, seed)
    return data, len(data["logs"]), True, "Play Step-by-Step", "btn-sec"


@app.callback(
    Output("step-timer", "disabled", allow_duplicate=True),
    Output("play-btn", "children", allow_duplicate=True),
    Output("play-btn", "className", allow_duplicate=True),
    Input("play-btn", "n_clicks"),
    State("step-timer", "disabled"),
    prevent_initial_call=True,
)
def toggle_play(n_clicks, is_disabled):
    nxt = not is_disabled
    return nxt, ("Pause Step" if not nxt else "Play Step-by-Step"), ("btn-sec active" if not nxt else "btn-sec")


@app.callback(
    Output("step-store", "data", allow_duplicate=True),
    Output("step-timer", "disabled", allow_duplicate=True),
    Input("reset-step-btn", "n_clicks"),
    prevent_initial_call=True,
)
def reset_step(n_clicks):
    return 1, True


@app.callback(
    Output("step-store", "data", allow_duplicate=True),
    Output("step-timer", "disabled", allow_duplicate=True),
    Input("step-timer", "n_intervals"),
    State("step-store", "data"),
    State("sim-store", "data"),
    prevent_initial_call=True,
)
def advance_step(n_intervals, cur_step, sim_data):
    if not sim_data or not sim_data.get("logs"):
        return 0, True
    total = len(sim_data["logs"])
    nxt = (cur_step or 0) + 1
    if nxt >= total:
        return total, True
    return nxt, False


@app.callback(
    Output("filter-store", "data"),
    Output("flt-all", "className"),
    Output("flt-retrain", "className"),
    Output("flt-buf", "className"),
    Input("flt-all", "n_clicks"),
    Input("flt-retrain", "n_clicks"),
    Input("flt-buf", "n_clicks"),
)
def set_filter(a, r, b):
    trig = ctx.triggered_id or "flt-all"
    if trig == "flt-retrain":
        return "retrained", "btn-sec", "btn-sec active", "btn-sec"
    if trig == "flt-buf":
        return "buffered", "btn-sec", "btn-sec", "btn-sec active"
    return "all", "btn-sec active", "btn-sec", "btn-sec"


@app.callback(
    Output("oof-badge", "children"),
    Output("step-caption", "children"),
    Output("kpi-row", "children"),
    Output("main-chart", "figure"),
    Output("weights-chart", "figure"),
    Output("decision-strip", "children"),
    Output("log-table", "data"),
    Output("log-table", "columns"),
    Input("sim-store", "data"),
    Input("step-store", "data"),
    Input("filter-store", "data"),
    State("min-tau", "value"),
    State("cooldown", "value"),
)
def render_all(sim_data, step_val, flt_mode, min_tau, cooldown):
    try:
        if not sim_data:
            sim_data = run_full_simulation(5.0, 50.0, 0.20, 2, 0.20, 300, DEFAULT_BATCHES, 42)

        logs_all = sim_data["logs"]
        k = max(1, min(step_val or len(logs_all), len(logs_all)))
        df_vis = pd.DataFrame(logs_all[:k])
        fit_sum = sim_data["fit_summary"]
        weights = sim_data["weights"]
        dec = sim_data["decisions"]

        total_cost = float(df_vis["cost"].sum())
        total_fp = int(df_vis["fp"].sum())
        total_fn = int(df_vis["fn"].sum())
        retrain_cnt = int(df_vis["retrained"].sum())
        last_tau = float(df_vis["tau_star"].iloc[-1])

        kpis = [
            html.Div(className="card", children=[
                html.Div("OOF PR-AUC Weighted", className="kpi-title"),
                html.Div(f"{fit_sum['oof_pr_auc_weighted']:.4f}", className="kpi-val", style={"color": "#38bdf8"}),
                html.Div(f"Initial tau*: {fit_sum['tau_star']:.2f}", className="kpi-note"),
            ]),
            html.Div(className="card", children=[
                html.Div("Total Stream Cost", className="kpi-title"),
                html.Div(f"{total_cost:,.0f}", className="kpi-val", style={"color": "#fb7185"}),
                html.Div(f"FP: {total_fp:,} · FN: {total_fn:,}", className="kpi-note"),
            ]),
            html.Div(className="card", children=[
                html.Div("Retrain Triggered", className="kpi-title"),
                html.Div(f"{retrain_cnt} / {k}", className="kpi-val", style={"color": "#10b981"}),
                html.Div(f"Cooldown: {cooldown} batch", className="kpi-note"),
            ]),
            html.Div(className="card", children=[
                html.Div("Latest tau*", className="kpi-title"),
                html.Div(f"{last_tau:.2f}", className="kpi-val", style={"color": "#f59e0b"}),
                html.Div(f"Min tau floor: {float(min_tau or 0.20):.2f}", className="kpi-note"),
            ]),
        ]

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.52, 0.48], vertical_spacing=0.14,
            subplot_titles=("PR-AUC per Batch (Hover / Crosshair)", "Total Cost (FP + FN)"),
        )

        pr_series = pd.to_numeric(df_vis["pr_auc"], errors="coerce")
        pr_valid = pr_series.dropna()
        pr_min = float(pr_valid.min()) if len(pr_valid) else 0.0
        pr_max = float(pr_valid.max()) if len(pr_valid) else 1.0
        pr_pad = max(0.06, (pr_max - pr_min) * 0.30)

        cost_series = pd.to_numeric(df_vis["cost"], errors="coerce").fillna(0.0)
        cost_max = float(cost_series.max()) if len(cost_series) else 1.0
        cost_pad = max(200.0, cost_max * 0.18)

        custom_cd = np.stack(
            [
                df_vis["fp"].to_numpy(),
                df_vis["fn"].to_numpy(),
                df_vis["tau_star"].to_numpy(),
                df_vis["max_psi"].to_numpy(),
                df_vis["retrained"].to_numpy(),
            ],
            axis=-1,
        )

        fig.add_trace(
            go.Scatter(
                x=df_vis["batch"],
                y=pr_series,
                mode="lines+markers+text",
                text=["" if pd.isna(v) else f"{v:.3f}" for v in pr_series],
                textposition="top center",
                textfont={"size": 11, "color": "#e2e8f0"},
                line={"color": "#38bdf8", "width": 2.8},
                marker={"size": 9, "color": "#38bdf8", "line": {"color": "#0f172a", "width": 1.5}},
                connectgaps=False,
                customdata=custom_cd,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "PR-AUC: %{y:.4f}<br>"
                    "FP: %{customdata[0]} · FN: %{customdata[1]}<br>"
                    "tau*: %{customdata[2]:.4f} · max PSI: %{customdata[3]:.4f}<br>"
                    "Retrained: %{customdata[4]}<extra></extra>"
                ),
                name="PR-AUC",
            ),
            row=1, col=1,
        )

        bar_colors = [
            "#fb7185" if bool(r) else "rgba(167, 139, 250, 0.82)"
            for r in df_vis["retrained"]
        ]
        fig.add_trace(
            go.Bar(
                x=df_vis["batch"],
                y=cost_series,
                text=[f"{v:,.0f}" for v in cost_series],
                textposition="outside",
                textfont={"size": 11, "color": "#e2e8f0"},
                marker={"color": bar_colors},
                customdata=custom_cd,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Total Cost: %{y:,.0f}<br>"
                    "FP: %{customdata[0]} · FN: %{customdata[1]}<br>"
                    "Retrained: %{customdata[4]}<extra></extra>"
                ),
                name="Total Cost",
            ),
            row=2, col=1,
        )

        retrain_added = False
        for _, row in df_vis.iterrows():
            if bool(row.get("retrained", False)):
                x_val = row["batch"]
                for yref in ("y domain", "y2 domain"):
                    fig.add_shape(
                        type="line",
                        x0=x_val, x1=x_val,
                        y0=0, y1=1,
                        xref="x", yref=yref,
                        line={"dash": "dash", "color": "#fb7185", "width": 1.4},
                    )
                if not retrain_added:
                    fig.add_annotation(
                        x=x_val, y=1.02,
                        xref="x", yref="y domain",
                        text="Retrain",
                        showarrow=False,
                        font={"color": "#fb7185", "size": 11},
                        xanchor="left",
                        xshift=6,
                    )
                    retrain_added = True

        fig.update_yaxes(
            range=[max(0.0, pr_min - pr_pad * 0.5), min(1.05, pr_max + pr_pad)],
            row=1, col=1,
        )
        fig.update_yaxes(range=[0, cost_max + cost_pad], row=2, col=1)
        fig.update_xaxes(
            showspikes=True, spikemode="across", spikesnap="cursor",
            spikecolor="#64748b", spikethickness=1,
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(9,18,36,0.65)",
            hovermode="closest",
            margin={"l": 48, "r": 20, "t": 56, "b": 48},
            legend={"orientation": "h", "y": 1.18},
        )

        # Hitung batas y agar label angka tidak menabrak judul/garis Retrain
        pr_vals = df_vis["pr_auc"].dropna()
        pr_min = float(pr_vals.min()) if len(pr_vals) else 0.0
        pr_max = float(pr_vals.max()) if len(pr_vals) else 1.0
        pr_pad = max(0.05, (pr_max - pr_min) * 0.25)

        cost_max = float(df_vis["cost"].max()) if len(df_vis) else 1.0
        cost_pad = max(200.0, cost_max * 0.18)

        custom_cd = np.stack(
            [
                df_vis["fp"].to_numpy(),
                df_vis["fn"].to_numpy(),
                df_vis["tau_star"].to_numpy(),
                df_vis["max_psi"].to_numpy(),
                df_vis["retrained"].to_numpy(),
            ],
            axis=-1,
        )

        fig.add_trace(
            go.Scatter(
                x=df_vis["batch"],
                y=df_vis["pr_auc"],
                mode="lines+markers+text",
                text=["" if pd.isna(v) else f"{v:.3f}" for v in df_vis["pr_auc"]],
                textposition="top center",
                textfont={"size": 11, "color": "#e2e8f0"},
                line={"color": "#38bdf8", "width": 2.6},
                marker={"size": 8, "color": "#38bdf8"},
                customdata=custom_cd,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "PR-AUC: %{y:.4f}<br>"
                    "FP: %{customdata[0]} · FN: %{customdata[1]}<br>"
                    "tau*: %{customdata[2]:.4f} · max PSI: %{customdata[3]:.4f}<br>"
                    "Retrained: %{customdata[4]}<extra></extra>"
                ),
                name="PR-AUC",
            ),
            row=1, col=1,
        )

        bar_colors = [
            "#fb7185" if bool(r) else "rgba(167, 139, 250, 0.82)"
            for r in df_vis["retrained"]
        ]
        fig.add_trace(
            go.Bar(
                x=df_vis["batch"],
                y=df_vis["cost"],
                text=[f"{v:,.0f}" for v in df_vis["cost"]],
                textposition="outside",
                textfont={"size": 11, "color": "#e2e8f0"},
                marker={"color": bar_colors},
                customdata=custom_cd,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Total Cost: %{y:,.0f}<br>"
                    "FP: %{customdata[0]} · FN: %{customdata[1]}<br>"
                    "Retrained: %{customdata[4]}<extra></extra>"
                ),
                name="Total Cost",
            ),
            row=2, col=1,
        )

        retrain_added = False
        for _, row in df_vis.iterrows():
            if bool(row.get("retrained", False)):
                x_val = row["batch"]
                for yref in ("y domain", "y2 domain"):
                    fig.add_shape(
                        type="line",
                        x0=x_val, x1=x_val,
                        y0=0, y1=1,
                        xref="x", yref=yref,
                        line={"dash": "dash", "color": "#fb7185", "width": 1.4},
                    )
                if not retrain_added:
                    fig.add_annotation(
                        x=x_val, y=1.13,
                        xref="x", yref="y domain",
                        text="Retrain",
                        showarrow=False,
                        font={"color": "#fb7185", "size": 11},
                        xanchor="left",
                        xshift=6,
                    )
                    retrain_added = True

        fig.update_yaxes(range=[max(0.0, pr_min - pr_pad * 0.6), min(1.05, pr_max + pr_pad)], row=1, col=1)
        fig.update_yaxes(range=[0, cost_max + cost_pad], row=2, col=1)
        fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikecolor="#64748b", spikethickness=1)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(9,18,36,0.65)",
            hovermode="x unified",
            margin={"l": 48, "r": 20, "t": 56, "b": 48},
            legend={"orientation": "h", "y": 1.18},
        )
        
        fig.add_trace(
            go.Scatter(
                x=df_vis["batch"], y=df_vis["pr_auc"],
                mode="lines+markers+text",
                text=["" if pd.isna(v) else f"{v:.3f}" for v in df_vis["pr_auc"]],
                textposition="top center",
                line={"color": "#38bdf8", "width": 2.6},
                marker={"size": 8},
                name="PR-AUC",
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Bar(
                x=df_vis["batch"], y=df_vis["cost"],
                text=[f"{v:.0f}" for v in df_vis["cost"]],
                textposition="outside",
                marker={"color": "rgba(167, 139, 250, 0.82)"},
                name="Total Cost",
            ),
            row=2, col=1,
        )

        retrain_added = False
        for _, row in df_vis.iterrows():
            if bool(row.get("retrained", False)):
                x_val = row["batch"]
                for yref in ("y domain", "y2 domain"):
                    fig.add_shape(
                        type="line",
                        x0=x_val, x1=x_val,
                        y0=0, y1=1,
                        xref="x", yref=yref,
                        line={"dash": "dash", "color": "#fb7185", "width": 1.4},
                    )
                if not retrain_added:
                    fig.add_annotation(
                        x=x_val, y=1.0,
                        xref="x", yref="y domain",
                        text="Retrain", showarrow=False,
                        font={"color": "#fb7185", "size": 11},
                        xanchor="left",
                    )
                    retrain_added = True

        fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikecolor="#64748b", spikethickness=1)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(9,18,36,0.65)",
            hovermode="x unified",
            margin={"l": 45, "r": 20, "t": 44, "b": 48},
            legend={"orientation": "h", "y": 1.14},
        )

        w_fig = go.Figure(
            go.Bar(
                x=list(weights.keys()),
                y=list(weights.values()),
                text=[f"{v:.1%}" for v in weights.values()],
                textposition="outside",
                marker={"color": ["#38bdf8", "#10b981", "#a78bfa"]},
            )
        )
        w_fig.update_layout(
            title="Ensemble Weights",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(9,18,36,0.65)",
            yaxis={"range": [0, 0.65]},
            margin={"l": 40, "r": 16, "t": 44, "b": 36},
        )

        dec_cards = [
            html.Div(className="dec-box", children=[html.Div("APPROVE", className="dec-lbl"), html.Div(f"{dec['APPROVE']:,}", className="dec-num", style={"color": "#10b981"})]),
            html.Div(className="dec-box", children=[html.Div("REVIEW", className="dec-lbl"), html.Div(f"{dec['REVIEW']:,}", className="dec-num", style={"color": "#f59e0b"})]),
            html.Div(className="dec-box", children=[html.Div("BLOCK", className="dec-lbl"), html.Div(f"{dec['BLOCK']:,}", className="dec-num", style={"color": "#fb7185"})]),
        ]

        if flt_mode == "retrained":
            df_tbl = df_vis[df_vis["retrained"]]
        elif flt_mode == "buffered":
            df_tbl = df_vis[df_vis["buffer_status"].str.startswith("BUFFER")]
        else:
            df_tbl = df_vis

        cols = [{"name": c, "id": c} for c in df_tbl.columns]
        log.info("render_all ok k=%d/%d filter=%s", k, len(logs_all), flt_mode)
        return (
            f"OOF PR-AUC: {fit_sum['oof_pr_auc_weighted']:.4f}",
            f"Menampilkan {k} dari {len(logs_all)} batch · Filter: {flt_mode}",
            kpis,
            fig,
            w_fig,
            dec_cards,
            df_tbl.to_dict("records"),
            cols,
        )
    except Exception:
        traceback.print_exc()
        err_fig = make_empty_fig("Render Error — Cek Terminal")
        return (
            "Error",
            "Terjadi error saat render (cek terminal PowerShell)",
            [],
            err_fig,
            err_fig,
            [],
            [],
            [],
        )


@app.callback(
    Output("csv-download", "data"),
    Input("export-btn", "n_clicks"),
    State("sim-store", "data"),
    prevent_initial_call=True,
)
def export_csv(n_clicks, sim_data):
    if not sim_data or not sim_data.get("logs"):
        return None
    df = pd.DataFrame(sim_data["logs"])
    return dcc.send_data_frame(df.to_csv, "fraud_stream_log_df.csv", index=False)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)