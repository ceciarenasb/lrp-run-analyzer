# LRP Run-Note Analyzer — project context

## What this is
A small, self-contained demo built with Gradio and Hugging Face Transformers.
Two tabs:
  1. FIT analysis: upload a .fit file, get distance/time/pace/HR/HR-drift + chart.
  2. Note analysis: turn a free-text run note (FR/EN/ES) into structured fields
     (feeling, effort, soreness) with Transformers.

It is carved out of a larger personal marathon-coaching project.
This repo exists to (a) be genuinely useful to the coach and (b) serve as a
public portfolio piece deployed on a Hugging Face Space.

## Stack
- Python 3.10+
- fitdecode + pandas (FIT parsing and metrics)
- transformers (sentiment + zero-shot classification pipelines)
- gradio (UI, Blocks with tabs)
- Models (multilingual, run on free CPU):
  - sentiment: cardiffnlp/twitter-xlm-roberta-base-sentiment
  - zero-shot: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli

## Files
- app.py — the Gradio app and the analyze() logic
- requirements.txt — pinned deps
- README.md — includes the Hugging Face Space YAML front matter

## How to run locally
    pip install -r requirements.txt
    python app.py

## Goals / constraints
- Stay free: CPU only, no paid hardware, no API keys.
- Keep it small and readable.
- Multilingual is a hard requirement (notes come in FR/EN/ES).

## Deployment targets
1. GitHub — public repo as the code portfolio.
2. Hugging Face Space (Gradio SDK, CPU basic) — the live demo link.
   A Space is its own git repo on huggingface.co; push the same files there.

## Things I might want help with
- Verifying the transformers pipeline calls and label design.
- Improving zero-shot labels so they generalise across the three languages.
- Setting up both git remotes (GitHub + HF Space) and pushing.
- Writing a short "tricky part" note for a job application.
