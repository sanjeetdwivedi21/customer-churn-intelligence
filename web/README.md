# Customer Churn Intelligence: web dashboard (Next.js)

Port of the Streamlit dashboard. The Python code does not change: the Next.js app draws the UI
and calls the FastAPI service (`api/`), which reuses `dashboard/charts.py` and `src/`.

```
Vercel (web/)  ──fetch──▶  FastAPI (api/)  ──▶  src/ + dashboard/charts.py + saved model outputs
```

## Run locally
```bash
# 1. API (from the repo root)
python -m uvicorn api.main:app --port 8000
# 2. Web
cd web && cp .env.example .env.local && npm install && npm run dev      # http://localhost:3000
```

## Deploy
1. **API** (needs shap/xgboost, too big for Vercel functions). On Render: *New > Blueprint*, pick the repo;
   `render.yaml` sets everything (it runs the existing Dockerfile and starts the API with
   `python -m api.serve`). Doing it by hand instead: *New > Web Service > Docker*, set *Docker Command*
   to `python -m api.serve` and *Health Check Path* to `/health`. Add `CORS_ORIGIN_REGEX=https://.*[.]vercel[.]app`.
   Railway and Fly can use the same Dockerfile and start command.
2. **Web**: import the repo in Vercel, set *Root Directory* to `web`, and set
   `NEXT_PUBLIC_API_URL=https://<your-api-host>` (no trailing slash; redeploy after changing it).
3. Later, tighten CORS: set `CORS_ORIGINS=https://<your-app>.vercel.app` and remove `CORS_ORIGIN_REGEX`.

The Dockerfile is the project's original, unchanged: its default build is still the Streamlit app.

## Sign-in
The API can require a login. It is switched on by setting these on the **API** host (Render), not on Vercel:

| Variable | Meaning |
|---|---|
| `AUTH_USERS` | who may sign in, as `name:password` pairs separated by commas, e.g. `avinash:Pa55word!,client:Another-Pass1`. Avoid commas in passwords. If empty, sign-in is OFF and the API is open. |
| `AUTH_SECRET` | a long random string that signs sessions. Set it, or everyone is signed out whenever the server restarts. |
| `AUTH_TOKEN_HOURS` | how long a sign-in lasts (default 8) |

Everything except `/health` and the login itself needs a valid session, including the API's own `/docs` and
`/predict`, so nobody can skip the login screen by calling the API directly. Five wrong passwords for a name
locks that name for five minutes. Passwords can also be stored hashed: run `python -m api.auth_hash alice`
(plain Python, no packages) and put the `alice:pbkdf2_sha256$...` line it prints in `AUTH_USERS`.
After changing these variables Render redeploys by itself. The dashboard shows the sign-in screen
only when the API asks for it, so local development without `AUTH_USERS` needs no login.

## Layout on small windows
The sidebar can be hidden with the button at the top left. Below 1100 px (a half-screen window, a tablet or a
phone) it hides by itself and opens as a drawer. The page lays out by the room it actually has, so tiles and
charts reflow and text sizes scale with the available width.

## AI Retention Advisor and the LLM key
The page shows the rule-based plan by default and works with no key at all. The **Generate with LLM**
button asks a model for a plan, and it runs on the API server, so the key is never sent to the browser.
Set these on the **API** host (not on Vercel):

| Variable | Purpose |
|---|---|
| `NVIDIA_API_KEY` or `ANTHROPIC_API_KEY` | enables the LLM button (without one it explains that and keeps the rule-based plan) |
| `LLM_PROVIDER` | optional: `nvidia` or `anthropic`, if both keys are set |
| `LLM_MAX_PER_MINUTE` | optional spending guard, default `10` LLM calls per minute across all visitors |

Successful LLM plans are cached per customer, so repeat presses cost nothing. Failed calls are not
cached. Anyone who can open the dashboard can press the button, so keep the per-minute limit low, or
put the dashboard behind a login, if you do not want strangers using your LLM quota.

## Port status
All 15 pages are ported: Executive Overview, Customer Analytics, Subgroups, Churn Prediction, Explainable AI,
AI Retention Advisor, What-if, Campaign, Upload & Score, Model Comparison, Survival & Value, Model Card,
Personas, Reports and Monitoring. The Streamlit app is unchanged and still works.

## Uploads (Upload & Score, Monitoring)
Files are read and scored in memory and never written to disk. The API keeps the last 3 uploads for
30 minutes so the page can show customer detail and downloads without re-sending the file, then
forgets them. Limits: 8 MB and 10,000 rows per file. Because that store lives in the API process,
**run the API as a single worker** (the default `uvicorn` command and the Docker `api` target do).
With several workers, an upload could be sent to a worker that does not have it and the page would
say the upload expired.

Adding a page = one endpoint in `api/dashboard_routes.py` + one `web/app/<slug>/page.tsx`
(replace the placeholder in `app/[slug]/`). Chart functions are reused as they are.

## Matching the live Streamlit look
The web CSS was tuned against a screen recording of the deployed app (about 112% browser zoom):
section headers use Streamlit's lighter heading style, text without an explicit font uses Source Sans
like Streamlit does (headings stay Plus Jakarta Sans, numbers IBM Plex Mono), and spacing matches
to within a few pixels. The Streamlit top bar (Fork / GitHub / menu) is not reproduced.

## Chart styling note
Streamlit's `show()` polishes charts inside a `try/except`. On plotly 7.x it fails part-way
(`itemwidth=24` is now invalid), so only the first half of the polish applies. `api/figstyle.py`
runs the same code the same way, so the web charts match what the Streamlit app shows today.
Set `CHART_POLISH=1` on the API to apply the full intended polish instead.
