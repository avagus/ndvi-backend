# NDVI Change Backend (FastAPI)

This repo contains a minimal backend that fetches Sentinel‑2 L2A from Microsoft Planetary Computer, computes NDVI change inside an AOI, and serves a colorized PNG overlay + bounds.

## Run locally

```bash
python -m venv .venv_ndvi
# Windows:
.venv_ndvi\Scripts\activate
# macOS/Linux:
source .venv_ndvi/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# Open http://127.0.0.1:8000/docs
```

## Endpoint
POST /ndvi-change

The server saves overlays to `app/static` and serves them at `/static/<file>.png`.

## GitHub
Create a new repo and upload the contents of this folder (don’t nest under another directory).
