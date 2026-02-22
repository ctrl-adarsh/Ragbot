"""
Entry point — run with:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
or:
    python main.py
"""

import logging
import uvicorn
from app.api.routes import app
from app.core.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=False,
    )
