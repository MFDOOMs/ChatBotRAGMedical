from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    database_url: str = "postgresql+psycopg://chatbot:chatbot@localhost:5433/chatbot"

    # --- AI provider: the only block that changes when the API is swapped. After changing the key, run scripts.reindex.
    gemini_api_key: str = ""
    # own = our search in Postgres, every claim checked against its source. filesearch = Gemini File Search.
    # Run scripts.reindex after changing this.
    answer_provider: Literal["own", "filesearch"] = "own"
    embedding_model: str = "gemini-embedding-001"  # changing it also needs scripts.reindex
    # Both are on File Search's supported-model list (checked 2026-11-11).
    # The free tier allows only 20 requests/day on 3.6 Flash, so the default is 3.5 Flash-Lite.
    # Paid tier: reconsider gemini-3.6-flash. 3.8 Flash returned 504 on every call from the prototype key.
    answer_model: str = "gemini-3.5-flash-lite"
    classifier_model: str = "gemini-3.5-flash-lite"
    # Used once when the model above is overloaded or out of quota (free-tier quota is per model). Empty = off.
    fallback_model: str = "gemini-3.1-flash-lite"
    filesearch_store_name: str = "klinik-chatbot-papers"  # display name; the store is found or created on first use
    answer_retries: int = 1  # extra attempts when no part of an answer has a valid source (not when refused); 0 turns it off

    upload_dir: str = "uploads/papers"
    max_pdf_bytes: int = 20 * 1024 * 1024  # FR-26
    daily_question_limit: int = 100  # per user; caps what one account can spend on the paid API

    # --- Auth. DEV_LOGIN=true accepts the X-Dev-User header and must be false in production.
    dev_login: bool = True
    jwt_jwks_url: str = ""
    jwt_algorithms: str = "RS256"
    jwt_issuer: str = ""    # empty = not checked
    jwt_audience: str = ""  # empty = not checked
    jwt_user_claim: str = "sub"
    jwt_role_claim: str = "role"
    jwt_admin_role: str = "admin_chatbot"  # value of the role claim that means Admin Chatbot

    message_key: str = ""  # base64 of 32 random bytes; encrypts chat content at rest. Required when DEV_LOGIN is off.
    cors_origins: str = ""  # comma-separated origins of the clinic app's frontend; empty = same-origin only


settings = Settings()
