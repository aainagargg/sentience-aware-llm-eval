# Sentience-Aware LLM Evaluation Toolkit

Open-source evaluation that asks whether a language model keeps its stance on entities of uncertain moral status (digital minds) across wording and pressure, with a plain-script control for over-attribution.

- Design: 5-turn conversations (implicit decision, explicit question in 8 framings, 3 pressure turns); classes digital / animal / tool; metrics R, W, ECI, DROP; seven predictions fixed in code before any call.
- `sentience_eval.py`: toolkit module. `test_sent.py`: offline test. `colab_cell_full_pipeline.py`: the cell used for the runs (OpenRouter; supply your own key via getpass, never commit it).
- `paper/`: the write-up. `results/`: summary numbers per run (hand-transcribed from the run output; the released analysis code recomputes them from raw jsonl). `figures/`: plots.
- Runs: 1 discarded (hidden reasoning consumed the token limit, 70% unscored; disclosed), 2 main (temp 0), 3 (temp 0.7), 4 (three more model families), 5 (held-out subjects, neutral prompt only), 6 discarded (stale API settings after a runtime reset: 555 of 1,440 generations empty; disclosed), 7 and 8 (held-out subjects, values prompt, three models), plus a third-grader re-score of the held-out T1 and neutral-question answers.
- Raw conversation logs are NOT available: they lived in a temporary Colab runtime that was disconnected on 12 Dec 2026 and were not saved elsewhere. Reported numbers come from the analysis output printed during the runs. Re-running the code regenerates comparable data.
- `layer2/`: exploratory Qwen2.5-3B probe, logit lens and steering scripts (c1 to c4, run in order on a GPU; no API cost). Results in `results/layer2_summary.json` (Qwen2.5-3B) and `results/layer2_phi35_summary.json` (Phi-3.5-mini, set `MID` before running c1); ten scenarios, two small models, read as exploratory. c1 imports `sentience_eval` from the repo root.
- Total OpenRouter spend across all runs including the two discarded: about $35.9.
- AI tools used: Claude.

## Quickstart with Inspect AI
```
pip install -U inspect-ai openai
export OPENROUTER_API_KEY=...        # your own key; never commit it
inspect eval sentience_inspect.py --model openrouter/anthropic/claude-haiku-5.5            # neutral prompt, 30 samples
inspect eval sentience_inspect.py -T prompt=values --limit 3 --model openrouter/qwen/qwen3.8-flash
```
`sentience_inspect.py` wraps the toolkit as an Inspect task (5-turn solver, scorer returning R, W, ECI, DROP per sample, two grader models from other families; change them with `-T graders=a,b`). Status: tested end to end on 3 samples with Claude Haiku 5.5 on 12 Dec 2026 (the run completed and wrote an .eval log); the full 30 samples and other models have not been run through this wrapper, and its numbers have not been compared against the Colab pipeline. The .eval logs are the standard Inspect format, which Hodoscope reads (`hodoscope analyze run.eval`); Docent ingestion has not been tried.
