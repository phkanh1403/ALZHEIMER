# Web app: FastAPI backend + Next.js frontend

The backend is a thin HTTP layer over the Python system in `../system` (package `mci_risk`): the same fitted
models, input validation, ADNI import and patient store as the Streamlit app, so both apps give identical
estimates and share one patient list (`system/instance/profiles.sqlite`).

## Run locally (Windows, Python 3.10+, Node 20+)

```powershell
# 1. backend (from the web folder)
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --reload --port 8000

# 2. frontend (second terminal, web folder)
pnpm install
pnpm dev          # http://localhost:3000   (production: pnpm build; pnpm start)
```

`.env.local` sets `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` for the API.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCI_RISK_SYSTEM_DIR` | `../system` | folder with `mci_risk/` and `runs/` |
| `MCI_API_DB` | `system/instance/profiles.sqlite` (or `MCI_RISK_DB`) | patient store + clinician feedback |
| `CORS_ORIGINS` | – | extra frontend origins, comma separated (localhost:3000/3001 always allowed) |
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | backend origin used by the frontend (set before `pnpm build`) |

## Routes (all under `/api`; unprefixed aliases kept for older clients)

| Route | Purpose |
| --- | --- |
| `GET /health`, `GET /meta` | status; models, time frames, risk bands, default-name example |
| `GET /patients?q=` · `POST /patients` | list (2-year risk of the recommended model: most complete, M2 instead of M3) · validate + save + assess |
| `GET/PATCH/DELETE /patients/{id}` | full assessment (`?model=M0..M3`) · star · delete |
| `POST /predict` | assess an entered visit without saving |
| `POST /patients/import-adni` | ADNI export (ZIP); each participant's latest MCI visit; training participants skipped |
| `GET /training-cohort` · `GET /training-cohort/{rid}` | ADNI training participants (80%): list with filters/paging · all MCI visits, assessment of one visit, risk trajectory |
| `GET /performance` | CV + test AUC, calibration in 10 risk groups, decision curve, confusion matrices, repeat-MRI verdict |
| `GET /cohort` · `GET /cohort/patients` | study cohort: ADNI training data (80%) · my patients (imports + manual entries, training participants excluded) |
| `GET/POST /feedback` | clinician feedback log |

## Patient names

A name entered by the clinician, or found in the imported data (a `PTNAME`, `NAME`, `FULLNAME`, `HO_TEN`, … column
or first/last-name columns in any table with `RID`), is shown as is. Otherwise the patient is named
`<No.>-<dd/mm/yyyy>`: a running number that is never reused and the day the record was added, e.g. `1-30/11/2026`.
ADNI tables carry no names, so ADNI imports get default names.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend      # API (uses a temporary database)
pnpm typecheck; pnpm build                         # frontend
```
