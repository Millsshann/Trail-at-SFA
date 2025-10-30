from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import re
import unicodedata

import altair as alt
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D

from analytics import (
    DATA_PATH,
    HMMConfig,
    build_report_bundle,
    compute_recent_changes,
    compute_weekly,
    load_metal_prices,
    run_hmm,
    summarise_friday_window,
)

try:  # Optional OpenAI integration
    from openai import OpenAI  # type: ignore
except ImportError:
    OpenAI = None  # type: ignore


METAL_DISPLAY: Dict[str, str] = {
    "pt": "Platinum",
    "pd": "Palladium",
    "rh": "Rhodium",
    "ir": "Iridium",
    "ru": "Ruthenium",
    "au": "Gold",
    "ag": "Silver",
}

DEFAULT_METAL = "pt"
METAL_OPTIONS = [(code, METAL_DISPLAY[code]) for code in METAL_DISPLAY]

METAL_ALIASES: Dict[str, str] = {label.lower(): code for code, label in METAL_DISPLAY.items()}
for code in METAL_DISPLAY:
    METAL_ALIASES[code] = code


OPENAI_MODELS = [
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-4o",
    "gpt-4.1",
    "o4-mini",
    "o4",
    "gpt-5", 
    "gpt-5-turbo",
    "gpt-4-turbo",
    "gpt-5-chat-latest",
    "gpt-5-pro"
]


@st.cache_data(show_spinner="Loading price history...")
def _load_prices(workbook: str, metal_code: str) -> pd.DataFrame:
    df = load_metal_prices(metal_code, Path(workbook))
    if getattr(df.index, "tz", None) is not None:
        df = df.tz_localize(None)
    return df


@st.cache_data(show_spinner="Fitting hidden Markov model...")
def _run_hmm_cached(
    prices: pd.DataFrame,
    window: int,
    max_states: int,
    selection_metric: str,
    mode: str,
) -> dict:
    cfg = HMMConfig()
    cfg = replace(cfg, selection=replace(cfg.selection, metric=selection_metric.lower()))

    if mode == "Intraday trading (short-term)":
        cfg = replace(
            cfg,
            features=replace(
                cfg.features,
                vol_window=max(3, window),
                short_vol_window=2,
                ewm_span=5,
                add_intraday_range=True,
            ),
            smoothing=replace(cfg.smoothing, threshold=0.55, min_duration=1),
        )
    elif mode == "Long-term smoothing":
        cfg = replace(
            cfg,
            features=replace(
                cfg.features,
                vol_window=max(8, window),
                short_vol_window=4,
                ewm_span=20,
                add_intraday_range=False,
            ),
            smoothing=replace(cfg.smoothing, threshold=0.7, min_duration=3),
        )

    result = run_hmm(prices, window=window, max_states=max_states, config=cfg)
    trimmed = dict(result)
    trimmed.pop("model", None)
    return trimmed


def _format_currency(value: Optional[float]) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"${value:,.2f}"


def _format_percent(value: Optional[float]) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:+.2f}%"


def _prepare_recent_table(recent: pd.DataFrame) -> pd.DataFrame:
    table = recent.sort_index(ascending=False).reset_index().rename(columns={"index": "Date"})
    if "Date" in table:
        table["Date"] = pd.to_datetime(table["Date"]).dt.strftime("%Y-%m-%d")
    return table


def _prepare_weekly_table(weekly: pd.DataFrame) -> pd.DataFrame:
    table = weekly.sort_index(ascending=False).reset_index()
    date_col = table.columns[0]
    table = table.rename(columns={date_col: "Week ending"})
    table["Week ending"] = pd.to_datetime(table["Week ending"]).dt.strftime("%Y-%m-%d")
    return table


def _prepare_friday_table(friday_window: pd.DataFrame) -> pd.DataFrame:
    table = friday_window.sort_index(ascending=False).reset_index().rename(columns={"index": "Date"})
    table["Date"] = pd.to_datetime(table["Date"]).dt.strftime("%Y-%m-%d")
    return table


def _weekly_friday_table(weekly: pd.DataFrame) -> pd.DataFrame:
    if weekly.empty:
        return pd.DataFrame(columns=["Week ending", "Close", "Change", "Change %"])
    table = weekly.reset_index()
    date_col = table.columns[0]
    if date_col != "Week ending":
        table = table.rename(columns={date_col: "Week ending"})
    table["Week ending"] = pd.to_datetime(table["Week ending"]).dt.strftime("%Y-%m-%d")
    table["Close"] = table["close"]
    table["Change"] = table["change"]
    table["Change %"] = table["change_pct"]
    return table[["Week ending", "Close", "Change", "Change %"]].sort_values("Week ending", ascending=False)


def _describe_prices(prices: pd.DataFrame, metal_label: str) -> str:
    latest_date = prices.index.max()
    latest_price = float(prices["Price"].iloc[-1])
    summary_parts = [
        f"{metal_label} latest end-of-day close on {latest_date.date()}: {_format_currency(latest_price)}."
    ]
    if len(prices) > 1:
        prev_price = float(prices["Price"].iloc[-2])
        delta = latest_price - prev_price
        delta_pct = (delta / prev_price * 100) if prev_price else float("nan")
        summary_parts.append(f"Day-over-day change: {delta:+.2f} USD ({delta_pct:+.2f}%).")
    weekly = compute_weekly(prices)
    if not weekly.empty:
        last_week = weekly.iloc[-1]
        summary_parts.append(
            f"Latest weekly move: {last_week['change']:+.2f} USD ({last_week['change_pct']:+.2f}%)."
        )
    return " ".join(summary_parts)


def _summarise_hmm(hmm_info: dict, metal_label: str) -> str:
    regime = hmm_info.get("current_label")
    confidence = hmm_info.get("current_confidence")
    last_break = hmm_info.get("last_break")
    parts: List[str] = []
    if regime is not None and confidence is not None:
        parts.append(
            f"HMM indicates a {regime} regime for {metal_label.lower()} with {confidence * 100:.1f}% confidence."
        )
    else:
        parts.append(f"HMM regime information unavailable for {metal_label.lower()}.")
    if last_break is not None:
        parts.append(f"Last regime change detected on {pd.Timestamp(last_break).date()}.")
    return " ".join(parts)



def _detect_metal(prompt: str, default: str) -> str:
    lowered = prompt.lower()
    for key, code in METAL_ALIASES.items():
        if key in lowered:
            return code
    return default

def _call_openai(
    client: Optional[OpenAI],
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: Optional[float] = 0.2,
) -> Optional[str]:
    if client is None:
        return None
    try:
        system_prompt_clean = _sanitize_text(system_prompt)
        user_prompt_clean = _sanitize_text(user_prompt)
        request_payload = {
            "model": model,
            "input": [
                {"role": "system", "content": system_prompt_clean},
                {"role": "user", "content": user_prompt_clean},
            ],
        }
        if temperature is not None and not model.lower().startswith("o4"):
            request_payload["temperature"] = temperature
        response = client.responses.create(**request_payload)
        return response.output_text  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001
        return f"OpenAI request failed: {exc}"


def _daily_trend_text(prices: pd.DataFrame, metal_label: str) -> str:
    start = float(prices["Price"].iloc[0])
    end = float(prices["Price"].iloc[-1])
    change = end - start
    pct = (change / start * 100) if start else float("nan")
    direction = "up" if change > 0 else "down" if change < 0 else "flat"
    return f"Daily trend for {metal_label.lower()} ({direction}): {change:+.2f} USD ({pct:+.2f}%) across the selected window."


def _chat_table_records(weekly: pd.DataFrame) -> List[dict]:
    table = _weekly_friday_table(weekly)
    return table.head(12).to_dict("records")


def _sanitize_text(text: str) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text))
    replacements = {
        ord("\uf620"): "-",
        ord("\u2212"): "-",
        ord("\u2013"): "-",
        ord("\u2014"): "-",
    }
    sanitized = normalized.translate(replacements)
    return "".join(ch for ch in sanitized if ch.isprintable() or ch in "\n\r\t")


def _render_table(records: List[dict]) -> None:
    if not records:
        st.info("No tabular data available.")
        return
    table_df = pd.DataFrame(records)
    if not table_df.empty:
        first_col = table_df.columns[0]
        table_df = table_df.set_index(first_col)
    st.dataframe(table_df, use_container_width=True)


def _chat_chart_records(prices: pd.DataFrame, window_days: int = 180) -> List[dict]:
    if prices.empty:
        return []
    window = prices.tail(window_days)
    chart_df = window.reset_index().rename(columns={"index": "Date"})
    chart_df["Date"] = pd.to_datetime(chart_df["Date"]).dt.strftime("%Y-%m-%d")
    chart_df = chart_df[["Date", "Price"]]
    return chart_df.to_dict("records")


def _render_chat_chart(records: List[dict], metal_label: str) -> None:
    if not records:
        return
    chart_df = pd.DataFrame(records)
    chart_df["Date"] = pd.to_datetime(chart_df["Date"])
    chart = (
        alt.Chart(chart_df)
        .mark_line(color="#1f77b4")
        .encode(
            x=alt.X("Date:T", title="Date"),
            y=alt.Y("Price:Q", title=f"{metal_label} price (USD/oz)"),
            tooltip=["Date:T", "Price:Q"],
        )
        .properties(height=260)
        .interactive()
    )
    st.altair_chart(chart, use_container_width=True)


def _calculate_metrics(prices: pd.DataFrame) -> pd.DataFrame:
    if prices.empty:
        return pd.DataFrame(columns=[
            "Price",
            "MA_5",
            "MA_20",
            "MA_60",
            "Vol_20",
            "Momentum_20",
            "Price_vs_MA20",
        ])
    series = prices["Price"].sort_index()
    metrics = pd.DataFrame(index=series.index)
    metrics["Price"] = series
    metrics["MA_5"] = series.rolling(5, min_periods=5).mean()
    metrics["MA_20"] = series.rolling(20, min_periods=20).mean()
    metrics["MA_60"] = series.rolling(60, min_periods=60).mean()
    returns = np.log(series).diff()
    metrics["Vol_20"] = returns.rolling(20, min_periods=20).std() * np.sqrt(252) * 100
    metrics["Momentum_20"] = (series / series.shift(20) - 1) * 100
    metrics["Price_vs_MA20"] = series - metrics["MA_20"]
    return metrics


def _prepare_metrics_table(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame(columns=[
            "Date",
            "Price",
            "MA (5d)",
            "MA (20d)",
            "MA (60d)",
            "Vol (20d, %)",
            "Momentum (20d, %)",
            "Price - MA20",
        ])
    table = (
        metrics[["Price", "MA_5", "MA_20", "MA_60", "Vol_20", "Momentum_20", "Price_vs_MA20"]]
        .tail(20)
        .reset_index()
        .rename(
            columns={
                "index": "Date",
                "MA_5": "MA (5d)",
                "MA_20": "MA (20d)",
                "MA_60": "MA (60d)",
                "Vol_20": "Vol (20d, %)",
                "Momentum_20": "Momentum (20d, %)",
                "Price_vs_MA20": "Price - MA20",
            }
        )
    )
    table["Date"] = pd.to_datetime(table["Date"]).dt.strftime("%Y-%m-%d")
    return table.iloc[::-1]  # show most recent first


def _summarise_metrics(metrics: pd.DataFrame, metal_label: str) -> str:
    if metrics.empty:
        return ""
    latest = metrics.dropna(subset=["Price"]).iloc[-1]
    parts: List[str] = []
    price = float(latest["Price"])
    ma_20 = latest.get("MA_20")
    ma_60 = latest.get("MA_60")
    vol = latest.get("Vol_20")
    mom = latest.get("Momentum_20")
    if not pd.isna(ma_20):
        diff = price - float(ma_20)
        direction = "above" if diff >= 0 else "below"
        parts.append(
            f"Trading {abs(diff):.2f} USD {direction} the 20-day average ({float(ma_20):.2f})."
        )
    if not pd.isna(ma_60):
        parts.append(f"60-day average sits at {float(ma_60):.2f} USD.")
    if not pd.isna(vol):
        parts.append(f"20-day annualised volatility {float(vol):.2f}%.")
    if not pd.isna(mom):
        parts.append(f"20-day momentum {float(mom):+.2f}%.")
    summary = " ".join(parts).strip()
    return f"{metal_label}: {summary}" if summary else ""


def _classify_regime(confidence: Optional[float]) -> Tuple[str, str, str]:
    if confidence is None or pd.isna(confidence):
        return ("Unavailable", "#6c757d", "Confidence not available")
    if confidence >= 0.75:
        return ("High", "#2ca02c", f"Confidence {confidence * 100:.0f}%")
    if confidence >= 0.55:
        return ("Medium", "#ffbf00", f"Confidence {confidence * 100:.0f}%")
    return ("Low", "#d62728", f"Confidence {confidence * 100:.0f}%")


def _classify_price_vs_ma(diff: Optional[float]) -> Tuple[str, str, str]:
    if diff is None or pd.isna(diff):
        return ("Unavailable", "#6c757d", "MA20 comparison unavailable")
    if diff >= 10:
        return ("Positive", "#2ca02c", f"${diff:.2f} above MA20")
    if diff <= -10:
        return ("Negative", "#d62728", f"${abs(diff):.2f} below MA20")
    if abs(diff) <= 5:
        return ("Neutral", "#ffbf00", f"Within ${abs(diff):.2f} of MA20")
    return ("Mild", "#1f77b4", f"${diff:+.2f} vs MA20")


def _classify_momentum(momentum: Optional[float]) -> Tuple[str, str, str]:
    if momentum is None or pd.isna(momentum):
        return ("Unavailable", "#6c757d", "Momentum unavailable")
    if momentum >= 1.0:
        return ("Positive", "#2ca02c", f"{momentum:+.2f}% over 20 days")
    if momentum <= -1.0:
        return ("Negative", "#d62728", f"{momentum:+.2f}% over 20 days")
    return ("Flat", "#ffbf00", f"{momentum:+.2f}% over 20 days")


def _build_monitoring_snapshot(
    hmm_info: Optional[dict],
    metrics: pd.DataFrame,
    metal_label: str,
) -> Dict[str, object]:
    items: List[dict] = []
    summary_parts: List[str] = []

    info = hmm_info or {}
    regime_label = info.get("current_label")
    confidence = info.get("current_confidence")
    _, regime_color, regime_caption = _classify_regime(confidence)
    if regime_label:
        regime_value = str(regime_label).title()
        items.append(
            {
                "title": "Regime",
                "value": regime_value,
                "caption": regime_caption,
                "color": regime_color,
                "tooltip": "Hidden Markov model regime using end-of-day closes.",
            }
        )
        summary_parts.append(f"Regime {regime_value} ({regime_caption.lower()})")

    latest_metrics = metrics.dropna(subset=["Price"]).iloc[-1] if not metrics.empty else None
    if latest_metrics is not None:
        diff = latest_metrics.get("Price_vs_MA20")
        _, diff_color, diff_caption = _classify_price_vs_ma(diff)
        if diff is not None and not pd.isna(diff):
            items.append(
                {
                    "title": "Price vs MA20",
                    "value": f"{diff:+.2f} USD",
                    "caption": diff_caption,
                    "color": diff_color,
                    "tooltip": "Difference between latest close and 20-day moving average.",
                }
            )
            summary_parts.append(f"Price {diff_caption.lower()}")

        momentum = latest_metrics.get("Momentum_20")
        _, mom_color, mom_caption = _classify_momentum(momentum)
        if momentum is not None and not pd.isna(momentum):
            items.append(
                {
                    "title": "Momentum (20d)",
                    "value": f"{momentum:+.2f}%",
                    "caption": mom_caption,
                    "color": mom_color,
                    "tooltip": "20-day percentage return using end-of-day closes.",
                }
            )
            summary_parts.append(f"Momentum {mom_caption.lower()}")

    summary_text = "; ".join(summary_parts)
    return {"items": items, "summary": summary_text}


def _render_monitoring_snapshot(snapshot: Dict[str, object]) -> None:
    items: List[dict] = snapshot.get("items", []) if snapshot else []
    if not items:
        st.info("Monitoring snapshot unavailable for the selected range.")
        return
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        color = item.get("color", "#1f77b4")
        col.markdown(
            f"""
            <div style="
                border-radius: 10px;
                padding: 14px 16px;
                border: 1px solid {color}33;
                background-color: {color}1A;
            ">
                <div style="font-size: 0.8rem; font-weight: 600; color: #555;">{item.get("title","")}</div>
                <div style="font-size: 1.3rem; font-weight: 700; margin-top: 4px; color: #202223;">
                    {item.get("value","-")}
                </div>
                <div style="font-size: 0.75rem; color: #5c5f62; margin-top: 6px;">
                    {item.get("caption","")}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if tooltip := item.get("tooltip"):
            col.caption(tooltip)


def _extract_ma_windows(prompt: str) -> List[int]:
    matches = re.findall(r"(\d+)\s*[-]?\s*(?:day|d)?\s*(?:moving\s+average|ma)", prompt, flags=re.IGNORECASE)
    windows = sorted({int(m) for m in matches if 1 <= int(m) <= 500})
    return windows


def _build_ma_chart_payload(prices: pd.DataFrame, windows: List[int], max_points: int = 400) -> Optional[dict]:
    if prices.empty or not windows:
        return None
    series = prices["Price"].sort_index()
    window_span = max(windows)
    tail_len = max(window_span * 3, max_points)
    window = series.tail(tail_len)
    if window.empty:
        return None
    data = pd.DataFrame({"Price": window})
    for w in windows:
        data[f"MA_{w}"] = window.rolling(w, min_periods=w).mean()
    data = data.dropna(subset=["Price"])
    payload = {
        "records": data.reset_index().rename(columns={"index": "Date"}).to_dict("records"),
        "windows": windows,
    }
    return payload


def _summarise_custom_ma(prices: pd.DataFrame, windows: List[int], metal_label: str) -> str:
    if prices.empty or not windows:
        return ""
    series = prices["Price"].sort_index()
    if series.empty:
        return ""
    price = float(series.iloc[-1])
    lines: List[str] = []
    for w in windows:
        if len(series) < w:
            lines.append(f"{w}-day MA unavailable (need {w} data points).")
            continue
        ma = series.rolling(w, min_periods=w).mean().iloc[-1]
        if pd.isna(ma):
            lines.append(f"{w}-day MA unavailable.")
            continue
        diff = price - float(ma)
        direction = "above" if diff >= 0 else "below"
        lines.append(
            f"{w}-day MA {float(ma):.2f} USD ({abs(diff):.2f} {direction} spot)."
        )
    summary = " ".join(lines)
    return f"{metal_label} moving averages: {summary}"


def _render_ma_chat_chart(payload: Optional[dict], metal_label: str) -> None:
    if not payload:
        return
    records = payload.get("records")
    windows = payload.get("windows", [])
    if not records or not isinstance(records, list):
        return
    df = pd.DataFrame(records)
    if df.empty:
        return
    df["Date"] = pd.to_datetime(df["Date"])
    base = (
        alt.Chart(df)
        .mark_line(color="#1f77b4")
        .encode(x=alt.X("Date:T", title="Date"), y=alt.Y("Price:Q", title=f"{metal_label} price (USD/oz)"))
    )
    ma_cols = [col for col in df.columns if col.startswith("MA_")]
    if ma_cols:
        ma_long = df.melt("Date", value_vars=ma_cols, var_name="Series", value_name="Value").dropna(subset=["Value"])
        if not ma_long.empty:
            ma_chart = (
                alt.Chart(ma_long)
                .mark_line(strokeDash=[6, 4])
                .encode(
                    x=alt.X("Date:T", title="Date"),
                    y=alt.Y("Value:Q", title="USD per oz"),
                    color=alt.Color(
                        "Series:N",
                        title="Series",
                        scale=alt.Scale(domain=ma_cols, range=[f"#d62728"] + ["#9467bd", "#2ca02c", "#ff7f0e", "#8c564b"]),
                    ),
                )
            )
            chart = (base + ma_chart).interactive()
        else:
            chart = base.interactive()
    else:
        chart = base.interactive()
    st.altair_chart(chart, use_container_width=True)


def _build_regime_matplot_payload(hmm_info: Optional[dict], months: int = 3) -> Optional[dict]:
    if not hmm_info or "series" not in hmm_info:
        return None
    series = hmm_info["series"]
    if not isinstance(series.index, pd.DatetimeIndex):
        try:
            series = series.copy()
            series.index = pd.to_datetime(series.index)
        except Exception:  # noqa: BLE001
            return None
    if series.empty:
        return None

    window_start = series.index.max() - pd.DateOffset(months=months)
    window = series.loc[series.index >= window_start]
    if window.empty:
        window = series

    price = window["Price"]
    breaks = []
    for bd in hmm_info.get("break_days", []):
        ts = pd.Timestamp(bd)
        if ts in window.index:
            breaks.append(ts.isoformat())

    state_stats = hmm_info.get("state_stats")
    labels_map = hmm_info.get("labels", {})
    legend_lines: List[str] = []
    if state_stats is not None and not state_stats.empty:
        median_sig = float(state_stats["sig"].median())

        def describe_state(state_id: int) -> str:
            row = state_stats.loc[state_id]
            mu = float(row["mu"])
            sig = float(row["sig"])
            trend = "bear" if mu < 0 else ("sideways" if abs(mu) < 0.0005 else "bull")
            vol_tag = "higher vol" if sig > median_sig else "quieter vol"
            reason = (
                "neg. mean return"
                if mu < 0
                else ("flat mean return" if abs(mu) < 0.0005 else "pos. mean return")
            )
            label = labels_map.get(state_id, f"state-{state_id}").title()
            return f"{label}  |  μ={mu * 100:.2f}%  σ={sig * 100:.2f}%  ({reason}, {vol_tag})"

        legend_lines = [describe_state(state_id) for state_id in state_stats.index]

    payload = {
        "dates": [ts.isoformat() for ts in price.index],
        "prices": [float(value) for value in price.values],
        "window_start": price.index.min().isoformat() if len(price) else None,
        "window_end": price.index.max().isoformat() if len(price) else None,
        "breaks": breaks,
        "legend_lines": legend_lines,
    }
    return payload


def _render_regime_matplot(payload: Optional[dict], metal_label: str) -> None:
    if not payload:
        return
    try:
        dates = [pd.Timestamp(x) for x in payload["dates"]]
        prices = payload["prices"]
    except Exception:  # noqa: BLE001
        return
    if not dates or not prices:
        return

    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.plot(dates, prices, color="tab:blue", lw=1.8)

    price_series = pd.Series(prices, index=dates)
    for bd_iso in payload.get("breaks", []):
        bd = pd.Timestamp(bd_iso)
        ax.axvline(bd, color="tomato", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.text(
            bd,
            price_series.max(),
            f"{bd:%Y-%m-%d}",
            rotation=90,
            va="bottom",
            ha="center",
            color="tomato",
            fontsize=8,
            alpha=0.8,
        )

    window_start = pd.Timestamp(payload.get("window_start")) if payload.get("window_start") else dates[0]
    window_end = pd.Timestamp(payload.get("window_end")) if payload.get("window_end") else dates[-1]
    ax.set_title(
        f"{window_start:%Y-%m-%d} → {window_end:%Y-%m-%d}",
        loc="left",
        fontsize=10,
        pad=10,
    )
    ax.set_ylabel("Price", fontsize=9)
    ax.set_xlabel(f"{window_start:%b-%Y}", fontsize=9, labelpad=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d\n%b"))
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(alpha=0.15)

    legend_handles = [
        Line2D([0], [0], color="tab:blue", lw=1.8, label="Price"),
        Line2D([0], [0], color="tomato", linestyle="--", label="Regime break"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False, fontsize=8)

    legend_lines = payload.get("legend_lines", [])
    if legend_lines:
        fig.text(
            0.02,
            -0.05,
            "Regime guide:\n" + "\n".join(legend_lines),
            fontsize=8,
            va="top",
            fontfamily="monospace",
        )

    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def main() -> None:
    st.set_page_config(page_title="SFA Insights", layout="wide")

    st.sidebar.header("Branding")
    logo_candidates = [Path("assets/sfa_logo.png")]
    preset_logo = next((p for p in logo_candidates if p.exists()), None)
    logo_default = str(preset_logo) if preset_logo else ""
    logo_path_input = st.sidebar.text_input(
        "Logo image path (optional)",
        value=logo_default,
        placeholder="e.g. assets/company_logo.png",
    )
    logo_path = Path(logo_path_input) if logo_path_input else None
    if logo_path_input and not (logo_path and logo_path.exists()):
        st.sidebar.warning("Logo path not found. The header will display without an image.")

    if logo_path and logo_path.exists():
        st.image(str(logo_path), width=220)

    if "selected_metal" not in st.session_state:
        st.session_state["selected_metal"] = DEFAULT_METAL
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "chat_context" not in st.session_state:
        st.session_state["chat_context"] = {}

    metal_codes = [code for code, _ in METAL_OPTIONS]
    metal_labels = [label for _, label in METAL_OPTIONS]
    previous_metal = st.session_state["selected_metal"]

    st.title("SFA Precious Metal Insights")
    st.caption("Powered by Aiden AI.")

    with st.sidebar:
        st.header("Configuration")
        metal_index = metal_codes.index(previous_metal) if previous_metal in metal_codes else 0
        selected_display = st.selectbox("Metal", metal_labels, index=metal_index)
        selected_metal = metal_codes[metal_labels.index(selected_display)]
        st.session_state["selected_metal"] = selected_metal

        workbook_path = str(DATA_PATH)
        lookback = st.slider("Recent change lookback (trading days)", min_value=5, max_value=60, value=14)
        vol_window = st.slider("Volatility window (days)", min_value=3, max_value=30, value=5)
        max_states = st.slider("Max HMM states", min_value=3, max_value=8, value=6)
        selection_metric = st.selectbox("Model selection metric", options=["BIC", "AIC"], index=0)
        hmm_mode = st.selectbox(
            "HMM flavour",
            options=[
                "Standard (returns & volatility)",
                "Intraday trading (short-term)",
                "Long-term smoothing",
            ],
            index=0,
        )
        show_details = st.checkbox("Show model diagnostics", value=False)

        st.header("OpenAI integration")
        chat_enabled = st.checkbox("Enable OpenAI features", value=False)
        if chat_enabled:
            chat_api_key = st.text_input("OpenAI API key", type="password", placeholder="sk-...", key="openai_api_key")
            chat_model = st.selectbox("Model", OPENAI_MODELS, index=0)
        else:
            chat_api_key = ""
            chat_model = OPENAI_MODELS[0]

    metal_label = METAL_DISPLAY[selected_metal]
    metal_changed = selected_metal != previous_metal

    prices = _load_prices(workbook_path, selected_metal)
    if prices.empty:
        st.warning(f"No price data available for {metal_label}.")
        return

    full_prices = prices.copy()
    min_date = prices.index.min().date()
    max_date = prices.index.max().date()
    date_state_key = f"date_range_{selected_metal}"
    if date_state_key not in st.session_state or metal_changed:
        st.session_state[date_state_key] = (min_date, max_date)

    with st.sidebar:
        start_date, end_date = st.date_input(
            "Date range",
            value=st.session_state[date_state_key],
            min_value=min_date,
            max_value=max_date,
            key=f"date_picker_{selected_metal}",
        )

    if start_date > end_date:
        start_date, end_date = end_date, start_date
    st.session_state[date_state_key] = (start_date, end_date)

    prices = prices.loc[(prices.index.date >= start_date) & (prices.index.date <= end_date)]
    if prices.empty:
        st.warning("No data in the selected range. Adjust the filters to continue.")
        return

    metrics = _calculate_metrics(prices)
    metrics_summary_main = _summarise_metrics(metrics, metal_label)
    weekly = compute_weekly(prices)
    recent = compute_recent_changes(prices, lookback=lookback)
    friday_window = summarise_friday_window(prices)

    try:
        hmm_info = _run_hmm_cached(
            prices,
            window=vol_window,
            max_states=max_states,
            selection_metric=selection_metric,
            mode=hmm_mode,
        )
    except Exception as exc:  # noqa: BLE001
        hmm_info = {}
        st.warning(f"HMM run failed: {exc}")

    monitoring_snapshot = _build_monitoring_snapshot(hmm_info, metrics, metal_label)
    snapshot_summary = monitoring_snapshot.get("summary", "")

    st.success(_describe_prices(prices, metal_label))

    latest_price = float(prices["Price"].iloc[-1])
    prev_price = float(prices["Price"].iloc[-2]) if len(prices) > 1 else None
    delta = latest_price - prev_price if prev_price is not None else None
    delta_pct = (delta / prev_price * 100) if (delta is not None and prev_price) else None

    latest_week = weekly.iloc[-1] if not weekly.empty else None
    weekly_delta = float(latest_week["change"]) if latest_week is not None else None
    weekly_pct = float(latest_week["change_pct"]) if latest_week is not None else None

    col1, col2, col3 = st.columns(3)
    col1.metric(
        f"Latest {metal_label} close",
        _format_currency(latest_price),
        None if delta is None else f"{delta:+.2f} ({_format_percent(delta_pct)})",
    )
    col2.metric("Latest weekly change", _format_currency(weekly_delta), _format_percent(weekly_pct))
    if hmm_info:
        col3.metric(
            "Current regime",
            str(hmm_info.get("current_label", "unknown")).title(),
            f"{hmm_info.get('current_confidence', 0) * 100:.1f}% confidence"
            if hmm_info.get("current_confidence") is not None else None,
        )
    else:
        col3.metric("Current regime", "Unavailable")

    st.subheader("Monitoring snapshot")
    _render_monitoring_snapshot(monitoring_snapshot)

    st.divider()

    st.header("HMM Insights")
    if hmm_info and "series" in hmm_info:
        series = hmm_info["series"].reset_index().rename(columns={"index": "Date"})
        series["Date"] = pd.to_datetime(series["Date"]).dt.normalize()
        transitions = series.loc[series["state"].ne(series["state"].shift())].iloc[1:]
        regime_chart = (
            alt.Chart(series)
            .mark_line()
            .encode(
                x=alt.X("Date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d")),
                y=alt.Y("Price:Q", title="USD per oz"),
                color=alt.Color("regime:N", title="Regime"),
                tooltip=["Date:T", "Price:Q", "regime:N", "confidence:Q"],
            )
            .properties(height=360)
            .interactive()
        )
        if not transitions.empty:
            breaks_chart = (
                alt.Chart(transitions)
                .mark_rule(color="#ff7f0e", strokeDash=[4, 4])
                .encode(x=alt.X("Date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d")))
            )
            regime_chart = regime_chart + breaks_chart
        st.altair_chart(regime_chart, use_container_width=True)

        confidence_chart = (
            alt.Chart(series)
            .mark_line(color="#e45755")
            .encode(
                x=alt.X("Date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d")),
                y=alt.Y("confidence:Q", title="Regime confidence", scale=alt.Scale(domain=[0, 1])),
            )
            .properties(height=200)
        )
        threshold = alt.Chart(pd.DataFrame({"confidence": [0.6]})).mark_rule(color="#666", strokeDash=[6, 4]).encode(y="confidence:Q")
        st.altair_chart((confidence_chart + threshold).interactive(), use_container_width=True)

        last_three_start = series["Date"].max() - pd.DateOffset(months=3)
        recent_breaks = transitions.loc[transitions["Date"] >= last_three_start, ["Date", "regime"]]
        if not transitions.empty:
            st.caption(_summarise_hmm(hmm_info, metal_label))
            if not recent_breaks.empty:
                st.write("Breaks in the last three months:")
                st.dataframe(recent_breaks.assign(Date=recent_breaks["Date"].dt.strftime("%Y-%m-%d")), use_container_width=True)
        else:
            st.caption(_summarise_hmm(hmm_info, metal_label))
    else:
        st.info("HMM output unavailable for the selected range.")

    st.divider()

    st.header("Daily Prices")
    days_available = len(prices)
    max_days_slider = days_available
    min_days_slider = 10 if max_days_slider >= 10 else 1
    if max_days_slider >= 90:
        default_days = 90
    elif max_days_slider >= 45:
        default_days = 45
    else:
        default_days = max_days_slider
    default_days = max(min_days_slider, min(default_days, max_days_slider))
    days_to_plot = st.slider(
        "Number of recent trading days",
        min_value=min_days_slider,
        max_value=max_days_slider,
        value=default_days,
        key=f"daily_days_{selected_metal}",
    )
    daily_prices = prices.tail(int(days_to_plot))
    daily_metrics = metrics.loc[daily_prices.index] if not metrics.empty else metrics
    price_series = daily_prices.reset_index().rename(columns={"index": "Date"})
    price_series["Date"] = pd.to_datetime(price_series["Date"]).dt.normalize()
    show_daily_ma = st.checkbox(
        "Show 20 & 60-day moving averages",
        value=True,
        key=f"toggle_daily_ma_{selected_metal}",
    )
    price_chart = (
        alt.Chart(price_series)
        .mark_line(color="#1f77b4")
        .encode(
            x=alt.X("Date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d")),
            y=alt.Y("Price:Q", title="USD per oz"),
        )
        .properties(height=320)
    )
    ma_df = pd.DataFrame()
    if show_daily_ma and not daily_metrics.empty:
        ma_df = (
            daily_metrics.reset_index()
            .rename(columns={"index": "Date"})
            [["Date", "MA_20", "MA_60"]]
            .assign(Date=lambda df_: pd.to_datetime(df_["Date"]).dt.normalize())
            .melt("Date", var_name="Series", value_name="Value")
            .dropna(subset=["Value"])
        )
    if not ma_df.empty:
        ma_chart = (
            alt.Chart(ma_df)
            .mark_line(strokeDash=[6, 4])
            .encode(
                x=alt.X("Date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d")),
                y=alt.Y("Value:Q", title="USD per oz"),
                color=alt.Color("Series:N", title="Series"),
            )
        )
        daily_line_chart = (price_chart + ma_chart).interactive()
    else:
        daily_line_chart = price_chart.interactive()

    daily_changes = price_series.copy()
    daily_changes["Change_pct"] = daily_changes["Price"].pct_change() * 100
    daily_changes = daily_changes.dropna(subset=["Change_pct"])
    daily_change_chart = (
        alt.Chart(daily_changes)
        .mark_bar()
        .encode(
            x=alt.X("Date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d")),
            y=alt.Y("Change_pct:Q", title="Daily change %"),
            color=alt.condition("datum.Change_pct >= 0", alt.value("#2ca02c"), alt.value("#d62728")),
            tooltip=["Date:T", alt.Tooltip("Change_pct:Q", format=".2f")],
        )
        .properties(height=180)
    )
    st.altair_chart((daily_line_chart & daily_change_chart).resolve_scale(x="shared"), use_container_width=True)
    daily_trend_text = _daily_trend_text(daily_prices, metal_label)
    st.caption(daily_trend_text)
    metrics_summary_daily = _summarise_metrics(daily_metrics, metal_label)
    if metrics_summary_daily:
        st.markdown(f"**Technical snapshot:** {metrics_summary_daily}")
    st.subheader("What happened")
    st.dataframe(_prepare_recent_table(recent).head(10), use_container_width=True)

    st.divider()

    st.header("Weekly Prices")
    if not weekly.empty:
        weeks_available = len(weekly)
        min_weeks_slider = 4 if weeks_available >= 4 else 1
        default_weeks = min(weeks_available, max(12, min_weeks_slider))
        weeks_to_plot = st.slider(
            "Number of recent weeks",
            min_value=min_weeks_slider,
            max_value=weeks_available,
            value=default_weeks,
            key=f"weeks_to_plot_{selected_metal}",
        )
        weekly_subset = weekly.tail(int(weeks_to_plot)).reset_index()
        week_col = weekly_subset.columns[0]
        if week_col != "Week ending":
            weekly_subset = weekly_subset.rename(columns={week_col: "Week ending"})
        weekly_subset["Week ending"] = pd.to_datetime(weekly_subset["Week ending"]).dt.normalize()

        weekly_close_chart = (
            alt.Chart(weekly_subset)
            .mark_line(point=True)
            .encode(
                x=alt.X("Week ending:T", title="Week ending", axis=alt.Axis(format="%Y-%m-%d")),
                y=alt.Y("close:Q", title="Weekly close (USD/oz)"),
                tooltip=["Week ending:T", "close:Q", "change:Q", "change_pct:Q"],
            )
            .properties(height=260)
        )
        weekly_pct_chart = (
            alt.Chart(weekly_subset)
            .mark_bar()
            .encode(
                x=alt.X("Week ending:T", title="Week ending", axis=alt.Axis(format="%Y-%m-%d")),
                y=alt.Y("change_pct:Q", title="Weekly change %"),
                color=alt.condition("datum.change_pct >= 0", alt.value("#2ca02c"), alt.value("#d62728")),
                tooltip=["Week ending:T", "change_pct:Q"],
            )
            .properties(height=200)
        )
        st.altair_chart((weekly_close_chart & weekly_pct_chart).resolve_scale(x="shared"), use_container_width=True)
        weekly_summary_table = _weekly_friday_table(weekly)
        if not weekly_summary_table.empty:
            row = weekly_summary_table.iloc[0]
            st.caption(
                f"Most recent weekly close {row['Week ending']}: {row['Close']:.2f} USD "
                f"({row['Change']:+.2f} USD, {row['Change %']:+.2f}%)."
            )
        st.dataframe(weekly_summary_table, use_container_width=True)
    else:
        st.info("Weekly aggregates unavailable for the selected period.")

    st.divider()

    st.header("Tabular detail")
    st.subheader("Recent daily moves")
    st.dataframe(
        _prepare_recent_table(recent).style.format({
            "Price": _format_currency,
            "delta": _format_currency,
            "delta_pct": _format_percent,
        }),
        use_container_width=True,
    )

    st.subheader("Technical metrics (latest 20 days)")
    metrics_table = _prepare_metrics_table(metrics)
    if metrics_table.empty:
        st.info("Insufficient data to compute moving averages or volatility for this range.")
    else:
        st.dataframe(
            metrics_table.style.format({
                "Price": _format_currency,
                "MA (5d)": _format_currency,
                "MA (20d)": _format_currency,
                "MA (60d)": _format_currency,
                "Vol (20d, %)": lambda v: "-" if pd.isna(v) else f"{v:.2f}%",
                "Momentum (20d, %)": _format_percent,
                "Price - MA20": _format_currency,
            }),
            use_container_width=True,
        )

    st.subheader("Weekly summary")
    st.dataframe(
        _prepare_weekly_table(weekly).style.format({
            "open": _format_currency,
            "close": _format_currency,
            "avg": _format_currency,
            "high": _format_currency,
            "low": _format_currency,
            "change": _format_currency,
            "change_pct": _format_percent,
            "range": _format_currency,
        }),
        use_container_width=True,
    )

    st.subheader("Weekly window detail")
    st.dataframe(_prepare_friday_table(friday_window), use_container_width=True)

    download_col1, download_col2, download_col3 = st.columns(3)
    download_col1.download_button(
        "Download daily prices (CSV)",
        data=prices.to_csv().encode("utf-8"),
        file_name=f"{selected_metal}_daily_prices.csv",
        mime="text/csv",
    )
    download_col2.download_button(
        "Download weekly summary (CSV)",
        data=weekly.to_csv().encode("utf-8"),
        file_name=f"{selected_metal}_weekly_summary.csv",
        mime="text/csv",
    )
    download_col3.download_button(
        "Download recent changes (CSV)",
        data=recent.to_csv().encode("utf-8"),
        file_name=f"{selected_metal}_recent_changes.csv",
        mime="text/csv",
    )

    if hmm_info and show_details:
        st.subheader("Model diagnostics")
        st.write("Model selection summary")
        st.dataframe(pd.DataFrame(hmm_info.get("model_selection", [])), use_container_width=True)
        st.write("Validation summary")
        st.json(hmm_info.get("validation", {}))

    if hmm_info:
        bundle = build_report_bundle(prices, weekly, recent, friday_window, hmm_info)
        st.download_button(
            "Download analytics bundle (JSON)",
            data=bundle,
            file_name=f"{selected_metal}_analytics_bundle.json",
            mime="application/json",
        )

    openai_client = None
    if chat_enabled and chat_api_key and OpenAI is not None:
        openai_client = OpenAI(api_key=chat_api_key)
    elif chat_enabled and OpenAI is None:
        st.warning("OpenAI SDK is not installed. Run `pip install openai` to enable planning features.")

    planning_tab, projects_tab, chatbot_tab = st.tabs(["Planning assistant", "Project ideation", "Aiden"])

    with planning_tab:
        st.markdown("Provide context and receive a planning summary powered by OpenAI (if configured).")
        default_prompt = (
            f"Create a concise weekly plan analysing {metal_label.lower()} price drivers, "
            "anticipated catalysts, and suggested monitoring actions based on the data provided."
        )
        plan_prompt = st.text_area("Planning prompt", value=default_prompt, height=160)
        if st.button("Generate plan", key=f"generate_plan_{selected_metal}"):
            if openai_client is None:
                st.info("Add an OpenAI API key in the sidebar to generate a plan.")
            else:
                context_blob = prices.tail(60).to_csv()
                metrics_blob = (
                    metrics[["Price", "MA_20", "MA_60", "Vol_20", "Momentum_20", "Price_vs_MA20"]]
                    .tail(60)
                    .dropna(how="all")
                    .to_csv()
                )
                system_prompt = (
                    "You are an experienced metals market analyst supporting internal stakeholders. "
                    "Use only the provided SFA pricing and HMM data. End-of-day closes represent daily prices; weekly tables "
                    "are derived from those closes. If information is missing, say so and suggest "
                    "next steps. Craft concise, actionable plans."
                )
                response = _call_openai(
                    openai_client,
                    chat_model,
                    system_prompt,
                    f"PRICE DATA:\n{context_blob}\n\nTECHNICAL METRICS:\n{metrics_blob}\n\nMONITORING SNAPSHOT:\n{snapshot_summary}\n\nSUMMARY:\n{metrics_summary_main}\n\nTASK:\n{plan_prompt}",
                )
                if response is None:
                    st.info("OpenAI response not available.")
                else:
                    st.markdown(response)

    with projects_tab:
        st.markdown("Generate project ideas or research outlines before coding or presentations.")
        default_project_prompt = (
            f"Suggest project ideas that leverage {metal_label.lower()} price analytics, including data sources, "
            "visualisations, and potential deliverables."
        )
        project_prompt = st.text_area(
            "Project prompt", value=default_project_prompt, height=160, key=f"project_prompt_{selected_metal}"
        )
        if st.button("Generate project ideas", key=f"generate_projects_{selected_metal}"):
            if openai_client is None:
                st.info("Add an OpenAI API key in the sidebar to generate ideas.")
            else:
                context_blob = _weekly_friday_table(weekly).to_csv(index=False)
                extra_context = {
                    "hmm_summary": hmm_info.get("current_label") if hmm_info else None,
                    "hmm_confidence": hmm_info.get("current_confidence") if hmm_info else None,
                }
                system_prompt = (
                    "You are a strategic planner inside SFA, proposing impactful analytics projects that rely strictly "
                    "on the supplied SFA datasets (pricing, HMM signals, recent changes). Highlight how internal data "
                    "can be reused before suggesting new sourcing. Daily figures are end-of-day closes; weekly views "
                    "summarise those closes by trading week."
                )
                response = _call_openai(
                    openai_client,
                    chat_model,
                    system_prompt,
                    f"WEEKLY SUMMARY:\n{context_blob}\nTECHNICAL SUMMARY:{metrics_summary_main}\nMONITORING SNAPSHOT:{snapshot_summary}\nEXTRA CONTEXT:{extra_context}\n\nTASK:\n{project_prompt}",
                )
                if response is None:
                    st.info("OpenAI response not available.")
                else:
                    st.markdown(response)

    chat_history_key = f"chat_history_{selected_metal}"
    if chat_history_key not in st.session_state or metal_changed:
        st.session_state[chat_history_key] = []

    with chatbot_tab:
        st.markdown(
            "Chat with **Aiden** about the selected metal. With an OpenAI key, responses include AI reasoning; "
            "otherwise, deterministic summaries are returned."
        )
        for message in st.session_state[chat_history_key]:
            with st.chat_message(message["role"]):
                if title := message.get("title"):
                    st.markdown(f"**{title}**")
                if content := message.get("content"):
                    st.markdown(content)
                if table := message.get("table"):
                    _render_table(table)
                if chart := message.get("chart"):
                    _render_chat_chart(chart, message.get("metal_label", metal_label))
                if custom := message.get("custom_chart"):
                    _render_regime_matplot(custom, message.get("metal_label", metal_label))
                if ma_chart := message.get("ma_chart"):
                    _render_ma_chat_chart(ma_chart, message.get("metal_label", metal_label))

        user_prompt = st.chat_input("Ask about prices, weekly moves, or regimes?")
        if user_prompt:
            st.session_state[chat_history_key].append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            chat_metal_code = _detect_metal(user_prompt, selected_metal)
            chat_metal_label = METAL_DISPLAY.get(chat_metal_code, metal_label)
            if chat_metal_code == selected_metal:
                chat_prices = full_prices
            else:
                chat_prices = _load_prices(workbook_path, chat_metal_code)

            chat_weekly = compute_weekly(chat_prices)
            weekly_records = _chat_table_records(chat_weekly)
            chat_metrics = _calculate_metrics(chat_prices)
            chat_metrics_summary = _summarise_metrics(chat_metrics, chat_metal_label)

            fallback_summary = _describe_prices(chat_prices, chat_metal_label)
            if chat_metal_code != selected_metal:
                fallback_summary = f"Switching to {chat_metal_label.lower()} as requested.\n\n{fallback_summary}"
            if weekly_records:
                latest_week = weekly_records[0]
                try:
                    latest_close = float(latest_week["Close"])
                    latest_change = float(latest_week["Change"])
                    latest_change_pct = float(latest_week["Change %"])
                except (TypeError, ValueError):
                    latest_close = latest_week.get("Close")
                    latest_change = latest_week.get("Change")
                    latest_change_pct = latest_week.get("Change %")
                if isinstance(latest_close, (int, float)) and isinstance(latest_change, (int, float)) and isinstance(latest_change_pct, (int, float)):
                    fallback_summary += (
                        f"\nLatest weekly close {latest_week['Week ending']}: "
                        f"{_format_currency(latest_close)} "
                        f"({latest_change:+.2f} USD, {latest_change_pct:+.2f}%)."
                    )
                else:
                    fallback_summary += (
                        f"\nLatest weekly close {latest_week['Week ending']}: {latest_close}."
                    )
            if chat_metrics_summary:
                fallback_summary += f"\nTechnical snapshot: {chat_metrics_summary}"

            lower_prompt = user_prompt.lower()
            wants_chart = any(word in lower_prompt for word in ("chart", "plot", "graph", "visual"))
            wants_break_view = any(word in lower_prompt for word in ("break", "regime", "custom", "matplot", "matplotlib"))

            ma_windows = _extract_ma_windows(user_prompt)
            ma_chart_payload = None
            ma_summary = ""
            if ma_windows:
                ma_chart_payload = _build_ma_chart_payload(chat_prices, ma_windows)
                ma_summary = _summarise_custom_ma(chat_prices, ma_windows, chat_metal_label)
                if ma_summary:
                    fallback_summary += f"\n{ma_summary}"
                if ma_chart_payload:
                    fallback_summary += "\nCustom moving-average chart displayed below."

            chat_hmm: Optional[dict] = None
            chat_hmm_error: Optional[str] = None
            if chat_metal_code == selected_metal and not wants_break_view:
                chat_hmm = hmm_info

            requires_hmm = wants_break_view or chat_metal_code != selected_metal
            if requires_hmm:
                try:
                    chat_hmm = _run_hmm_cached(
                        chat_prices,
                        window=vol_window,
                        max_states=max_states,
                        selection_metric=selection_metric,
                        mode=hmm_mode,
                    )
                except Exception as exc:  # noqa: BLE001
                    chat_hmm_error = str(exc)
                    chat_hmm = None

            chat_snapshot = _build_monitoring_snapshot(chat_hmm, chat_metrics, chat_metal_label)
            chat_snapshot_summary = chat_snapshot.get("summary", "")
            if chat_snapshot_summary:
                fallback_summary += f"\nMonitoring snapshot: {chat_snapshot_summary}"

            fallback_summary += "\nData note: daily figures are end-of-day closes; weekly tables aggregate those closes."

            chart_records = _chat_chart_records(chat_prices) if wants_chart else []
            if wants_chart and chart_records:
                fallback_summary += "\nA price chart for the recent months is displayed below."

            custom_payload = _build_regime_matplot_payload(chat_hmm) if (wants_break_view and chat_hmm) else None
            if custom_payload:
                fallback_summary += "\nCustom regime chart with break markers is displayed below."
            elif wants_break_view and chat_hmm is None and chat_hmm_error:
                fallback_summary += f"\nUnable to build a regime chart: {chat_hmm_error}."

            if openai_client is None:
                detail_note = "\n\nWeekly detail table is shown underneath for reference." if weekly_records else ""
                reply_content = fallback_summary + detail_note
            else:
                context_blob = {
                    "metal": chat_metal_label,
                    "latest_prices": chat_prices.tail(20).reset_index().rename(columns={"index": "Date"}).to_dict("records"),
                    "weekly": weekly_records,
                    "requested_chart": wants_chart,
                    "requested_regime_chart": bool(custom_payload),
                    "source_notice": "Use only SFA dashboard data; do not invent or import external figures.",
                    "data_frequency": "Daily data are end-of-day closes; weekly tables aggregate those closes by trading week.",
                    "technical_summary": chat_metrics_summary,
                    "technical_snapshot": (
                        chat_metrics[["Price", "MA_20", "MA_60", "Vol_20", "Momentum_20", "Price_vs_MA20"]]
                        .tail(20)
                        .reset_index()
                        .rename(columns={"index": "Date"})
                        .to_dict("records")
                    ),
                    "monitoring_snapshot": chat_snapshot,
                    "monitoring_snapshot_summary": chat_snapshot_summary,
                }
                if ma_windows:
                    context_blob["requested_ma_windows"] = ma_windows
                    context_blob["custom_ma_summary"] = ma_summary
                if chat_hmm:
                    context_blob["current_regime"] = chat_hmm.get("current_label")
                    context_blob["regime_confidence"] = chat_hmm.get("current_confidence")
                    context_blob["last_break"] = (
                        chat_hmm.get("last_break").isoformat()
                        if chat_hmm.get("last_break") is not None
                        else None
                    )
                    context_blob["break_days"] = [
                        pd.Timestamp(day).isoformat() for day in chat_hmm.get("break_days", [])
                    ]
                if chat_hmm_error and not custom_payload:
                    context_blob["hmm_error"] = chat_hmm_error
                system_prompt = (
                    "You are an expert precious-metals analyst. Respond with a concise paragraph summarising notable moves, "
                    "referencing the supplied data. If a chart is requested, acknowledge it and describe the trend. "
                    "Do not invent external data."
                )
                response_text = _call_openai(
                    openai_client,
                    chat_model,
                    system_prompt,
                    f"Context: {context_blob}\n\nQuestion: {user_prompt}",
                )
                reply_content = response_text if response_text is not None else fallback_summary

            reply = {
                "role": "assistant",
                "title": f"Aiden — {chat_metal_label}",
                "content": reply_content,
                "table": weekly_records,
                "chart": chart_records,
                "custom_chart": custom_payload,
                "ma_chart": ma_chart_payload,
                "metal_label": chat_metal_label,
            }

            st.session_state[chat_history_key].append(reply)
            with st.chat_message("assistant"):
                st.markdown(f"**{reply['title']}**")
                st.markdown(reply["content"])
                if reply["table"]:
                    _render_table(reply["table"])
                if reply.get("chart"):
                    _render_chat_chart(reply["chart"], reply.get("metal_label", metal_label))
                if reply.get("custom_chart"):
                    _render_regime_matplot(reply["custom_chart"], reply.get("metal_label", metal_label))
                if reply.get("ma_chart"):
                    _render_ma_chat_chart(reply["ma_chart"], reply.get("metal_label", metal_label))


if __name__ == "__main__":
    main()
