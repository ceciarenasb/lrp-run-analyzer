---
title: LRP Run-Note Analyzer
emoji: 🏃‍♀️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
---

# LRP Run Analyzer

A personal marathon-coaching helper with two parts:

1. **Analyze a run from a `.fit` file** you upload (no Garmin login needed):
   distance, time, pace, average and max heart rate, HR drift, and a chart.
2. **Analyze a free-text run note** (French, English or Spanish) into structured
   fields: feeling, perceived effort, and soreness level.

Built with Gradio and Hugging Face Transformers. Runs on CPU.

## Why

This is part of a personal marathon-coaching project. Runs produce two kinds of
data: the numbers from the watch (a `.fit` file) and a messy note like:

> "10k facile avec LRP ce matin, jambes un peu raides mais bonne sensation"

The app turns both into something a training log can store and trend.

## How it works

- **FIT analysis**: parses the per-second records with `fitdecode`, computes
  summary metrics and HR drift (second-half vs first-half average HR), and charts
  heart rate over distance.
- **Feeling**: multilingual sentiment with `cardiffnlp/twitter-xlm-roberta-base-sentiment`
- **Effort and soreness**: zero-shot classification with `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`,
  using short candidate labels so the model generalises across the three languages.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```
