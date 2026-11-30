# FastAPI backend

Start the API from the Next.js project root:

```powershell
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.api:app --reload --host 0.0.0.0 --port 8000
```

For Render or Railway, use the start command
`python -m uvicorn backend.api:app --host 0.0.0.0 --port $PORT`; the host must bind to `0.0.0.0` and the
provider's `PORT` must be used. The default local port is `8000`.

The API requires the `mci_risk` package and model result files. Set `MCI_RISK_SYSTEM_DIR` to the deployed
directory containing both `mci_risk/` and `runs/` if it is not at the default location. The current default
expects the neighboring `ALZHEIMER-main (1)/ALZHEIMER-main/Alzheimer/system` folder, so deploy that directory
with the backend or configure the variable to the location where it is included.

Set `CORS_ORIGINS` to a comma-separated list of deployed frontend origins, for example
`https://your-app.vercel.app`. Localhost ports `3000` and `3001` remain enabled. `MCI_API_DB` overrides the
SQLite database path; the default is inside `backend/instance/`.

On Vercel, set `NEXT_PUBLIC_API_URL` to the public origin of this FastAPI service (without a trailing `/api`)
before building/deploying. If using the Streamlit launch button, also set `NEXT_PUBLIC_STREAMLIT_URL` to its
public origin. The local `.env.local` is git-ignored and is not uploaded automatically. API paths support both
`/api/...` and unprefixed aliases. Open `/docs` on the deployed API to inspect its routes.

For local development, open `http://127.0.0.1:8000/docs` to inspect the routes.
