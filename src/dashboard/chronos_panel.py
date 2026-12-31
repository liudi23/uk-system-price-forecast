"""
Dashboard section for the Chronos-3 shadow forecast (Phase 5d).

Every number shown is computed from committed files:
  reports/phase5d/                            pre-registered evaluation
  model_assets/chronos_forecast_history.csv   daily shadow forecasts
  model_assets/forecasts/                     as-published HGBR forecasts

The section can fail without affecting the rest of the page: streamlit_app.py calls
render() inside try/except.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

N_SP = 48
KEYS = ["settlement_date", "settlement_period"]
SHADOW_DAYS = 30                       # minimum shadow period set by the plan
FAIR_FROM = "2026-12-15"               # first HGBR forecast after the CPI = 0 bug was fixed

# Same colours as the rest of the dashboard; Chronos-3 is always violet
VIOLET, ORANGE, TEAL = "#7048c8", "#e05c00", "#2a9d8f"
BAND = "rgba(112,72,200,0.16)"
FOLD_NAMES = {"summer-2025": "Summer 25", "autumn-2025": "Autumn 25", "winter-2025": "Winter 25",
              "spring-2026": "Spring 26", "autumn-2026": "Autumn 26"}
NO_TOOLBAR = {"displayModeBar": False}
LEGEND = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)


# ── Data (no Streamlit calls, so it can be tested) ────────────────────────────

def load_evidence(root: Path) -> dict:
    """MAE by fold and on the held-out window, from the evaluation files."""
    d = root / "reports" / "phase5d"
    folds = pd.read_csv(d / "fold_mae.csv", index_col=0)[["A", "B", "C2"]]
    allf = pd.read_csv(d / "summary.csv", index_col="arm")
    c = pd.read_csv(d / "wf_chronos3_C2_confirm.csv")
    h = pd.read_csv(d / "hgbr_confirm_weekly.csv")[KEYS + ["ssp_predicted"]]
    m = c.merge(h, on=KEYS, validate="1:1")
    return {"folds": folds,
            "back_chronos": float(allf.loc["C2", "MAE"]), "back_hgbr": float(allf.loc["A", "MAE"]),
            "coverage": float(allf.loc["C2", "cov"]),
            "held_chronos": float((m["pred"] - m["ssp_actual"]).abs().mean()),
            "held_hgbr": float((m["ssp_predicted"] - m["ssp_actual"]).abs().mean()),
            "held_days": int(m["settlement_date"].nunique())}


def load_hgbr(root: Path, dates) -> pd.DataFrame:
    """As-published HGBR forecasts, before any actuals were spliced in."""
    rows = []
    for d in dates:
        for suffix in ("", "_shadow"):
            p = root / "model_assets" / "forecasts" / f"forecast_phase3_{d}{suffix}.csv"
            if not p.exists():
                continue
            g = pd.read_csv(p)
            if "is_actual" in g.columns and g["is_actual"].astype(str).eq("True").any():
                continue                              # contains settled prices: not a forecast
            if "archive_source" in g.columns and g["archive_source"].eq("H+2").any():
                continue                              # two-day-ahead placeholder: not comparable
            rows.append(g[["settlement_period", "ssp_q50"]].rename(columns={"ssp_q50": "hgbr"})
                        .assign(settlement_date=d))
            break
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=KEYS + ["hgbr"])


def scoreboard(hist: pd.DataFrame, hgbr: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Daily MAE of both models, only for days that both forecast in full."""
    m = (hist[hist["settlement_date"] >= FAIR_FROM]
         .merge(hgbr, on=KEYS).merge(actual, on=KEYS).dropna(subset=["chronos_pred", "hgbr", "actual"]))
    if m.empty:
        return pd.DataFrame(columns=["settlement_date", "source", "chronos", "hgbr", "coverage"])
    m["c"], m["h"] = (m["chronos_pred"] - m["actual"]).abs(), (m["hgbr"] - m["actual"]).abs()
    m["in"] = m["actual"].between(m["chronos_q10"], m["chronos_q90"])
    g = m.groupby("settlement_date").agg(source=("source", "first"), n=("c", "size"),
                                         chronos=("c", "mean"), hgbr=("h", "mean"), coverage=("in", "mean"))
    return g[g["n"] >= N_SP - 2].drop(columns="n").reset_index()


# ── Charts ────────────────────────────────────────────────────────────────────

def _times(date: str, sp) -> pd.Series:
    return pd.Timestamp(date) + pd.to_timedelta((pd.Series(sp).to_numpy() - 1) * 30, unit="min")


def day_chart(date: str, c: pd.DataFrame, h: pd.DataFrame, a: pd.DataFrame) -> go.Figure:
    fig, x = go.Figure(), _times(date, c["settlement_period"])
    fig.add_trace(go.Scatter(x=x, y=c["chronos_q90"], line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=c["chronos_q10"], line=dict(width=0), fill="tonexty", fillcolor=BAND,
                             hoverinfo="skip", name="Chronos-3 P10–P90"))
    fig.add_trace(go.Scatter(x=x, y=c["chronos_pred"], name="Chronos-3 P50 (shadow)",
                             line=dict(color=VIOLET, width=2.5), hovertemplate="£%{y:.1f}"))
    if len(h):
        fig.add_trace(go.Scatter(x=_times(date, h["settlement_period"]), y=h["hgbr"],
                                 name="HGBR P50 (production, as published)",
                                 line=dict(color=ORANGE, width=2, dash="dash"), hovertemplate="£%{y:.1f}"))
    if len(a):
        fig.add_trace(go.Scatter(x=_times(date, a["settlement_period"]), y=a["actual"], name="Actual",
                                 mode="markers", marker=dict(color="#808495", size=7),
                                 hovertemplate="£%{y:.1f}"))
    fig.update_layout(height=340, margin=dict(t=30, b=30), hovermode="x unified", legend=LEGEND,
                      yaxis_title="£/MWh", xaxis=dict(tickformat="%H:%M"))
    return fig


def evidence_chart(ev: dict) -> go.Figure:
    f = ev["folds"]
    x = [FOLD_NAMES.get(i, i) for i in f.index] + ["<b>Held out</b><br>Nov–Dec 26"]
    fig = go.Figure()
    for name, col, held, color in [("Chronos-3 (zero-shot)", "C2", ev["held_chronos"], VIOLET),
                                   ("HGBR (production)", "A", ev["held_hgbr"], ORANGE),
                                   ("LEAR (benchmark)", "B", None, TEAL)]:
        y = [*f[col], held]
        fig.add_trace(go.Bar(x=x, y=y, name=name, marker=dict(color=color, cornerradius=4),
                             text=[f"{v:.1f}" if v is not None and col == "C2" else "" for v in y],
                             textposition="outside", cliponaxis=False,
                             hovertemplate=name + " £%{y:.1f}/MWh<extra></extra>"))
    fig.update_layout(height=340, margin=dict(t=40, b=30), barmode="group", bargap=0.28, bargroupgap=0.08,
                      legend=LEGEND, yaxis_title="MAE £/MWh (lower is better)")
    return fig


def live_chart(s: pd.DataFrame) -> go.Figure:
    fig, x = go.Figure(), pd.to_datetime(s["settlement_date"])
    for name, col, color, dash in [("Chronos-3 (shadow)", "chronos", VIOLET, "solid"),
                                   ("HGBR (production)", "hgbr", ORANGE, "dash")]:
        fig.add_trace(go.Scatter(x=x, y=s[col], name=name, mode="lines+markers", marker=dict(size=8),
                                 line=dict(color=color, width=2, dash=dash), hovertemplate="£%{y:.1f}"))
    live = s.loc[s["source"] == "live", "settlement_date"]
    past = s.loc[s["source"] != "live", "settlement_date"]
    if len(past):
        end = (pd.Timestamp(live.min()) if len(live) else x.max() + pd.Timedelta(days=1)) - pd.Timedelta(hours=12)
        fig.add_vrect(x0=x.min() - pd.Timedelta(hours=12), x1=end, fillcolor="rgba(128,132,149,0.12)",
                      line_width=0, layer="below", annotation_text="backfilled, not live",
                      annotation_position="top left")
    fig.update_layout(height=300, margin=dict(t=30, b=30), hovermode="x unified", legend=LEGEND,
                      yaxis_title="Daily MAE £/MWh", yaxis_rangemode="tozero",
                      xaxis=dict(tickformat="%d %b", dtick=86400000 * max(1, len(s) // 8)))
    return fig


# ── Section ───────────────────────────────────────────────────────────────────

def render(root: Path, df: pd.DataFrame, fc: pd.DataFrame | None) -> None:
    """`df` is the settled price history; `fc` is today's published forecast file."""
    ev = load_evidence(root)
    path = root / "model_assets" / "chronos_forecast_history.csv"
    hist = (pd.read_csv(path) if path.exists() else
            pd.DataFrame(columns=KEYS + ["chronos_pred", "chronos_q10", "chronos_q90", "source", "issued_at"]))
    hist["settlement_date"] = hist["settlement_date"].astype(str).str[:10]

    actual = df[KEYS].assign(actual=df["ssp_raw"].fillna(df["ssp"]) if "ssp_raw" in df else df["ssp"])
    actual["settlement_date"] = pd.to_datetime(actual["settlement_date"]).dt.strftime("%Y-%m-%d")
    hgbr = load_hgbr(root, sorted(hist["settlement_date"].unique()))
    score = scoreboard(hist, hgbr, actual)
    live = score[score["source"] == "live"]

    st.subheader("Foundation Model — Chronos-3 (live shadow)")
    st.markdown(
        "**Chronos-3 forecasts UK system prices without any training on this project's data.** It is Amazon's "
        "pre-trained time series model, run here zero-shot on 680 days of prices plus day-ahead wind, "
        "demand and margin forecasts. The evaluation rules were fixed before scoring. It now runs in "
        "shadow: HGBR above remains the production forecast.")

    c1, c2, c3 = st.columns(3)
    pct = lambda new, old: f"{100 * (new / old - 1):+.1f}% vs HGBR £{old:.1f}"
    c1.metric("Backtest MAE · 147 days, 5 seasons", f"£{ev['back_chronos']:.1f}/MWh",
              pct(ev["back_chronos"], ev["back_hgbr"]), delta_color="inverse")
    c2.metric(f"Held-out MAE · {ev['held_days']} days, scored once", f"£{ev['held_chronos']:.1f}/MWh",
              pct(ev["held_chronos"], ev["held_hgbr"]), delta_color="inverse",
              help="31 Oct – 13 Dec 2026, against HGBR refitted weekly as in production.")
    if len(live):
        c3.metric(f"Live shadow MAE · day {len(live)} of {SHADOW_DAYS}", f"£{live['chronos'].mean():.1f}/MWh",
                  pct(live["chronos"].mean(), live["hgbr"].mean()), delta_color="inverse",
                  help="Forecasts recorded on the day, on days when both models have a complete forecast. "
                       "Fewer than 30 days is too short to judge.")
    else:
        c3.metric(f"Live shadow · day 0 of {SHADOW_DAYS}", "Starting",
                  help="Appears once the first live day has settled.")

    t_day, t_ev, t_live = st.tabs(["Latest forecast", "Evidence", "Live record"])

    with t_day:
        if hist.empty:
            st.info("The first shadow forecast has not been published yet.")
        else:
            date = hist["settlement_date"].max()
            c = hist[hist["settlement_date"] == date].sort_values("settlement_period")
            a = actual[actual["settlement_date"] == date]
            if a.empty and fc is not None and "is_actual" in fc and str(fc["settlement_date"].iloc[0])[:10] == date:
                f = fc[fc["is_actual"].astype(str).eq("True")]
                a = f[["settlement_period"]].assign(actual=f["ssp_q50"] if "ssp_q50" in f else f["ssp_predicted"])
            st.plotly_chart(day_chart(date, c, hgbr[hgbr["settlement_date"] == date], a), key="chronos_day", config=NO_TOOLBAR)
            how = ("recorded " + pd.Timestamp(c["issued_at"].iloc[0]).strftime("%d %b %Y %H:%M UTC")
                   + (", using prices up to the end of the previous day" if c["source"].iloc[0] == "live"
                      else " as a backfill, after the day had settled"))
            st.caption(f"{pd.Timestamp(date):%A %d %B %Y} · {how}.")

    with t_ev:
        st.plotly_chart(evidence_chart(ev), key="chronos_evidence", config=NO_TOOLBAR)
        st.caption(
            f"Lower error than HGBR in all five seasonal folds and in the held-out window. Its raw P10–P90 band "
            f"covered {100 * ev['coverage']:.0f}% of backtest prices against a target of 80%. In spring 2026 the "
            "gain was not statistically significant. On the most expensive 10% of held-out periods, the two "
            "models were almost level.")
        with st.expander("Table and method"):
            t = ev["folds"].rename(index=FOLD_NAMES, columns={"A": "HGBR", "B": "LEAR", "C2": "Chronos-3"})
            t.loc["Held out, Nov–Dec 26"] = [ev["held_hgbr"], np.nan, ev["held_chronos"]]
            change = (100 * (t["Chronos-3"] / t["HGBR"] - 1)).map("{:+.1f}%".format)
            t = t[["Chronos-3", "HGBR", "LEAR"]].apply(
                lambda c: c.map(lambda v: "—" if pd.isna(v) else f"£{v:.2f}"))
            t["Chronos-3 vs HGBR"] = change
            t.index.name = "MAE, £/MWh"
            st.table(t)
            st.markdown(
                "- **Fair inputs:** every model uses prices up to the end of the previous day, and wind and demand "
                "forecasts published by 12:00 UTC on that day.\n"
                "- **Leakage test:** replacing all data unknown at forecast time leaves the forecast unchanged.\n"
                "- **Training cutoff:** Amazon states 15 January 2025. All test days are later.\n"
                "- **Model:** `amazon/chronos-3-small`, pinned version, chosen on 60 separate days.\n"
                "- **Not tested:** forecasts for two days ahead, or trading and battery profit.")

    with t_live:
        if score.empty:
            st.info("Daily scores appear here once a forecast day has settled.")
        else:
            st.plotly_chart(live_chart(score), key="chronos_live", config=NO_TOOLBAR)
            if len(live):
                wins = int((live["chronos"] < live["hgbr"]).sum())
                st.caption(f"Live days: Chronos-3 had the lower error on {wins} of {len(live)}. Its P10–P90 band "
                           f"covered {100 * live['coverage'].mean():.0f}% of prices.")
            st.caption("Starts on 15 December 2026, when a bug in the live HGBR inputs was fixed; earlier HGBR "
                       "forecasts would not be a fair comparison. Backfilled days use the same inputs, but were "
                       "recorded after the outcome was known, so they do not count towards the live figure.")
    st.divider()
