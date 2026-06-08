"""
LRP Run Analyzer
----------------
A small marathon-coaching helper with two parts:

  1. Analyze a run from a .fit file you upload (no Garmin login needed):
     distance, time, pace, average/max heart rate, HR drift, and a chart.

  2. Analyze a free-text run note (French / English / Spanish) into
     structured fields (feeling, effort, soreness) using Hugging Face
     Transformers.

Built with Gradio + Transformers. Runs on CPU (free Space tier).
Part of a personal marathon-coaching project.
"""

import datetime as dt

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# Part 1: FIT file analysis
# ---------------------------------------------------------------------------

import fitdecode


def _laps_to_df(path: str) -> pd.DataFrame:
    """Read the per-second 'record' messages from a .fit file into a DataFrame."""
    rows = []
    with fitdecode.FitReader(path) as fit:
        for frame in fit:
            if (
                frame.frame_type == fitdecode.FIT_FRAME_DATA
                and frame.name == "record"
            ):
                def g(name):
                    return frame.get_value(name) if frame.has_field(name) else None

                rows.append(
                    {
                        "timestamp": g("timestamp"),
                        "distance": g("distance"),          # meters, cumulative
                        "heart_rate": g("heart_rate"),      # bpm
                        "speed": g("enhanced_speed") or g("speed"),  # m/s
                    }
                )
    df = pd.DataFrame(rows)
    return df.dropna(subset=["timestamp"]).reset_index(drop=True)


def _fmt_pace(min_per_km: float) -> str:
    if not min_per_km or min_per_km <= 0:
        return "n/a"
    m = int(min_per_km)
    s = int(round((min_per_km - m) * 60))
    if s == 60:
        m, s = m + 1, 0
    return f"{m}:{s:02d} /km"


def analyze_fit(file_obj):
    if file_obj is None:
        return {"error": "Please upload a .fit file."}, None

    df = _laps_to_df(file_obj.name)
    if df.empty:
        return {"error": "No usable records found in this file."}, None

    # Time and distance
    duration_s = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds()
    dist_km = (df["distance"].dropna().iloc[-1] or 0) / 1000 if df["distance"].notna().any() else 0

    avg_pace = (duration_s / 60) / dist_km if dist_km else 0  # min/km

    # Heart rate
    hr = df["heart_rate"].dropna()
    avg_hr = float(hr.mean()) if not hr.empty else None
    max_hr = float(hr.max()) if not hr.empty else None

    # HR drift: average HR of 2nd half vs 1st half (by time)
    hr_drift_pct = None
    if len(hr) > 10:
        half = len(df) // 2
        first = df["heart_rate"].iloc[:half].dropna().mean()
        second = df["heart_rate"].iloc[half:].dropna().mean()
        if first and first > 0:
            hr_drift_pct = round((second - first) / first * 100, 1)

    metrics = {
        "distance_km": round(dist_km, 2),
        "duration": str(dt.timedelta(seconds=int(duration_s))),
        "avg_pace": _fmt_pace(avg_pace),
        "avg_hr": round(avg_hr) if avg_hr else "n/a",
        "max_hr": round(max_hr) if max_hr else "n/a",
        "hr_drift_pct": hr_drift_pct if hr_drift_pct is not None else "n/a",
        "note": "Positive HR drift on an easy run can signal fatigue or heat.",
    }

    # Chart: heart rate over distance
    fig = None
    if df["distance"].notna().any() and not hr.empty:
        plot_df = pd.DataFrame(
            {
                "km": (df["distance"] / 1000).round(2),
                "heart_rate": df["heart_rate"],
            }
        ).dropna()
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(plot_df["km"], plot_df["heart_rate"], linewidth=1)
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("HR (bpm)")
        ax.set_title("Heart rate over distance")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

    return metrics, fig


# ---------------------------------------------------------------------------
# Part 2: text note analysis (Hugging Face Transformers)
# ---------------------------------------------------------------------------

from transformers import pipeline

SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
ZEROSHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

_sentiment = None
_zeroshot = None

EFFORT_LABELS = ["easy run", "tempo run", "hard workout", "long run", "recovery run"]
SORENESS_LABELS = ["no soreness", "mild soreness", "significant pain"]


def _load_text_models():
    """Lazy-load so the FIT tab works even before the models finish downloading."""
    global _sentiment, _zeroshot
    if _sentiment is None:
        _sentiment = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
    if _zeroshot is None:
        _zeroshot = pipeline("zero-shot-classification", model=ZEROSHOT_MODEL)


def analyze_note(note: str):
    note = (note or "").strip()
    if not note:
        return {"error": "Please enter a run note."}
    _load_text_models()
    feel = _sentiment(note)[0]
    effort = _zeroshot(note, EFFORT_LABELS)
    soreness = _zeroshot(note, SORENESS_LABELS)
    return {
        "feeling": feel["label"].lower(),
        "feeling_confidence": round(float(feel["score"]), 2),
        "effort": effort["labels"][0],
        "effort_confidence": round(float(effort["scores"][0]), 2),
        "soreness": soreness["labels"][0],
        "soreness_confidence": round(float(soreness["scores"][0]), 2),
    }


NOTE_EXAMPLES = [
    ["10k facile avec LRP ce matin, jambes un peu raides mais bonne sensation"],
    ["Tempo run, last 3k were brutal but no pain, really happy with the pace"],
    ["Tirada larga de 28k, muy cansada al final y molestia en la rodilla"],
]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="LRP Run Analyzer") as demo:
    gr.Markdown(
        "# LRP Run Analyzer\n"
        "A personal marathon-coaching helper. Analyze a run from a `.fit` file, "
        "or turn a free-text run note into structured fields. "
        "Built with Gradio and Hugging Face Transformers."
    )

    with gr.Tab("Analyze a run (.fit)"):
        gr.Markdown("Upload a `.fit` file exported from your watch. No account needed.")
        fit_in = gr.File(label="FIT file", file_types=[".fit"])
        fit_btn = gr.Button("Analyze run")
        fit_metrics = gr.JSON(label="Run summary")
        fit_chart = gr.Plot(label="Heart rate over distance")
        fit_btn.click(analyze_fit, inputs=fit_in, outputs=[fit_metrics, fit_chart])

    with gr.Tab("Analyze a note (text)"):
        gr.Markdown("Type a run note in French, English or Spanish.")
        note_in = gr.Textbox(lines=3, label="Run note",
                             placeholder="e.g. 10k easy with the club, legs a bit sore")
        note_btn = gr.Button("Analyze note")
        note_out = gr.JSON(label="Structured fields")
        gr.Examples(NOTE_EXAMPLES, inputs=note_in)
        note_btn.click(analyze_note, inputs=note_in, outputs=note_out)


if __name__ == "__main__":
    demo.launch()
