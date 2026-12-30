import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.admin import router as admin_router
from app.auth import User, current_user
from app.chat import router as chat_router
from app.config import settings
from app.db import get_db
from app.feedback import router as feedback_router
from app.papers import router as papers_router

# Chat content is never passed to a logger anywhere in the app (NFR-04); access logs carry only paths.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def check_production_config() -> None:
    """Refuse to start half-configured: with dev login off, real auth and a real encryption key are mandatory."""
    if settings.dev_login:
        logging.getLogger(__name__).warning("DEV_LOGIN is on: X-Dev-User is accepted. Never run production like this.")
        return
    missing = [name for name in ("jwt_jwks_url", "message_key", "gemini_api_key") if not getattr(settings, name)]
    if missing:
        raise RuntimeError(f"DEV_LOGIN is off but these settings are empty: {', '.join(missing).upper()}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_production_config()
    yield


app = FastAPI(title="Health Education Chatbot", lifespan=lifespan)
if settings.cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins.split(","),
                       allow_methods=["*"], allow_headers=["*"])
for router in (papers_router, admin_router, chat_router, feedback_router):
    app.include_router(router)

# Demo UI served by the API itself; the product UI lives in the clinic app's frontend. It only works with DEV_LOGIN.
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.get("/me")
def me(user: User = Depends(current_user)):
    return user
