---
title: Data Vacuum
emoji: 🌀
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 🌀 Data Vacuum

**Turns a plain-English prompt into a labelled training dataset, with no manual curation.**

## What it does

Niche training data often doesn't exist. Give Data Vacuum a research prompt and a set of labels, and it searches the web, scrapes and cleans the pages, labels every chunk of text, and hands back a dataset that's ready for fine-tuning.

## How it works

1. **Search:** Groq (Llama 3.1 8B) writes targeted search queries, and Tavily finds matching pages.
2. **Scrape:** headless Playwright and trafilatura pull the main text from each page.
3. **Clean:** the text is cleaned, deduplicated and split into chunks.
4. **Label:** DeBERTa-v3 classifies each chunk zero-shot into your labels, running on ONNX Runtime.
5. **Export:** the labelled dataset is saved as Parquet and CSV.

A FastAPI dashboard runs the pipeline and streams its live log as it works.

## Tech stack

Python · Groq · Tavily · Playwright · trafilatura · Hugging Face Transformers · ONNX Runtime · pandas · FastAPI · Docker

## Run it locally

```bash
pip install -r requirements.txt
playwright install chromium
```

Create a `.env` file:

```
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
```

**Web dashboard**

```bash
python app.py                  # http://localhost:7860
```

1. Enter a research prompt, for example *"Find negative reviews of AI assistants"*.
2. Enter comma-separated labels, for example `Positive,Negative,Neutral`.
3. Click **Run Pipeline** and watch the live log.
4. Download the labelled dataset when it finishes.

**Command line**

```bash
python main.py --prompt "Find negative reviews of AI assistants" --labels "Positive,Negative,Neutral"
```

## Deploy

The Dockerfile is set up for Hugging Face Spaces. See [DEPLOYMENT.md](DEPLOYMENT.md) for AWS App Runner and EC2.
