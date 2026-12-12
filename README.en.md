# avatar-agent: Voice Q&A Digital Human

> **All data is fictional and for demonstration only.** The demo is set at a fictional company ("Yushan Technology"); the documents, data, sample database and the avatar's identity are all synthetic. The avatar image is AI-generated; no real person is depicted.

**The problem.** A digital human that answers spoken questions about company documents — by voice, with a visible avatar. The user speaks (browser microphone with VAD end-of-speech detection, an uploaded recording, or a preset clip); the system transcribes locally, routes the question (document Q&A or a read-only sample-database query), streams the answer sentence-by-sentence to cloud TTS so the first sentence plays without waiting for the full text, and switches the avatar through its states — listening → thinking → speaking → idle — with the speaking state aligned to the actual audio onset (measured error < 3 ms in a real browser, budget 150 ms). Questions it can't answer switch to a fallback state with a spoken apology script. The user can interrupt at any time.

No real-time rendering: the avatar plays five pre-generated state videos (idle, listening, thinking, speaking, fallback), so the runtime needs **no GPU**.

**Live demo:** https://avatar.lazysudo.cn

## Scorecard

End-to-end evaluation on the synthetic set (65 spoken questions; full detail in [results/eval-report.md](results/eval-report.md)):

| Metric | Result |
|---|---|
| End-to-end voice answer accuracy | 95.4% (62/65) |
| ASR character error rate (SenseVoice-Small, local CPU) | 1.4% (repo run) · 1.5% (deployed run) |
| Voice loss vs. text pipeline | 4.6 pts (text 100.0% vs. voice 95.4%) |
| First-audio latency (end of question → first sentence plays) | 1.82 s mean / 2.61 s P95 (repo run) · **1.19 s mean** on the deployed build |
| Cost per question | ¥0.00025 (repo run) · ¥0.00026 (deployed run) |
| Fallback correctness | 100% |

The deployed build's own scorecard lives in `results-deploy/` (ONNX ASR + HTTP embedding service on a 2-core / 2 GB cloud VM, pure CPU).

## Architecture

- **ASR** — SenseVoice-Small (ONNX) running locally on CPU; homophone correction for known person names before routing (ASR often writes names as same-sounding characters).
- **Routing** — document questions go to hybrid retrieval (BM25 + bge-small-zh vectors, RRF fusion, refusal threshold) + streaming LLM generation; database questions go to read-only template queries over the sample database — no free-form SQL.
- **TTS** — cloud streaming TTS (Edge online voices by default, replaceable); sentences are synthesized as they arrive.
- **Avatar layer** — pre-generated state videos switched by dialogue events; a static degrade image covers any video failure; audio/video alignment is measured by an automated browser check (`scripts/voice_check.py`, 12 checks).
- **Guardrails** — every model call is metered; if any unit price is missing from configuration the run refuses to start rather than silently reporting a cost of 0.

## Quick start

```bash
uv sync
cp .env.example .env        # fill in your LLM API key (any OpenAI-compatible endpoint)
uv run avatar-agent         # console per README.md
```

Model files (ASR/embedding ONNX) are downloaded separately — see the Chinese README. To re-run the evaluation: `python scripts/eval_run.py`.

## Notes

- The Chinese [README.md](README.md) is the full version: pipeline details, the production notes for how the avatar videos were generated (`production/`), pitfalls log and known limitations.
- All data is fictional and for demonstration only.
