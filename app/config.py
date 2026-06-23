"""Application settings, loaded from environment / .env (see .env.example)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # OpenRouter (chat + vision)
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    model_smart: str = "google/gemini-3.1-pro-preview"
    model_cheap: str = "google/gemini-3.5-flash"
    model_vision: str = "google/gemini-3.5-flash"
    # Cap on output tokens per completion. Without this, OpenRouter pre-authorizes
    # the model's FULL default max output (~65k for Gemini) against the account
    # balance and 402s when the balance can't cover it. Our completions are small
    # structured-JSON extractions / short replies, so a few thousand is ample.
    model_max_tokens: int = 8192

    # Advisory-LLM determinism + liveness (#9). temperature=0 keeps the "typed
    # evidence" feeding the deterministic engine reproducible across re-runs (the
    # §2 reproducibility story); the client timeout converts a hung provider into
    # an exception the worker/validator fail-closed paths already catch, instead of
    # an indefinite worker-thread / request hang.
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 30.0

    # OpenAI (embeddings only)
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"

    # RAG / policy
    policy_path: str = "sample-policy.md"
    chroma_dir: str = "data/chroma"
    rag_abstain_threshold: float = 0.50  # §4.5 τ = 0.50
    policy_version: str = "2026-01"      # §4.6/§4.7 single canonical policy version

    # Conversational event store (v2 re-engineering): per-claim append-only log root.
    claims_event_root: str = "data/claims"

    # Upload hygiene (#4) — bound a single image's byte size and the number of
    # images one claim can accumulate, so a crafted/abusive upload can't OOM the
    # worker or grow a claim without bound. The byte cap is enforced with a BOUNDED
    # read (a lying Content-Length cannot bypass it). 8 MiB is generous vs. the
    # valid fixtures in data/images/* (largest ≈ 1.7 MB).
    max_upload_bytes: int = 8 * 1024 * 1024
    max_images_per_claim: int = 6

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
