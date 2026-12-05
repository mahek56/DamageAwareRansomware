# DamageAware team kit

Question: at the same false-alarm rate, how many file modifications have happened when each detector first alerts?

## Setup (lead, once)
1. Create the git repo and copy this kit into it. Put EN2025 raw reports in `data/raw/` (read-only, not in git).
2. `pip install -r requirements.txt`
3. `PYTHONPATH=src python scripts/make_stub_data.py --scores` then `PYTHONPATH=src pytest -q`. Must pass.
4. Paste `.agent/rules/damageaware.md` into Antigravity rules (and keep AGENTS.md at repo root). Check the exact rules location in Antigravity docs.
5. Each member creates a branch named after their role, e.g. `r1-data`.

## How each member starts (every new chat)
Paste the start prompt in `docs/LLM_START_PROMPT.md`, with the role number filled in. It points the LLM at four small files. Do not paste anything else.

## Order of work
See `docs/ROLES.md`. Short version: R1 builds real data. R2 to R6 start right now on stub data in the same format. When R1 delivers real data, everyone switches one config line.

## Rules in one breath
Own only your files. Never edit docs/DECISIONS.md or docs/INTERFACES.md yourself, raise a change request in docs/STATUS.md. Finish every task by writing a handoff entry in docs/STATUS.md and committing.

## Results UI (React) and API (FastAPI)
Needs the evaluator outputs in `results/` and `data/processed`.
```
PYTHONPATH=src .venv/bin/uvicorn damageaware.api.app:app --port 8000     # API plus the built UI at http://127.0.0.1:8000 (upload endpoint: POST /api/analyze)
cd frontend && ~/.nvm/versions/node/v22.22.2/bin/npm run build             # rebuild the UI after edits
```
Hot-reload development: run the API as above, then `npm run dev` in `frontend/` (http://localhost:5173, proxies `/api`). If `node` or `npm` print `_load_nvm` errors in your shell, call them by absolute path as above. Tabs: Live demo (upload a CAPE report.json or try a sample from demo_reports/), Trace explorer (stored test traces), Stats (results, RQ2, dataset audit). Four detectors: bag-of-APIs, GRU, XRan-style CNN, causal Transformer; `scripts/run_model.py --model {bag,gru,cnn,transformer} --seed K` saves weights to results/models and scores to results/scores, and `scripts/evaluate.py --models bag gru cnn transformer` builds the tables. Uploads are size-capped (DAMAGEAWARE_MAX_UPLOAD_MB, default 250) and the server listens on 127.0.0.1 only.

