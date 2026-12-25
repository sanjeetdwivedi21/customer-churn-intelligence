"""Start the API on the port the host gives us (Render, Railway and Fly set PORT).

    python -m api.serve

One worker on purpose: uploads are kept in this process's memory (see api/dashboard_upload.py).
"""
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
