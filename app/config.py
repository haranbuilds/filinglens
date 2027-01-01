"""Centralized typed configuration validated at application startup."""

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    # Database Roles:
    # - database_url: Admin/migration/bulk-ingestion superuser role
    # - app_database_url: Runtime role with NOBYPASSRLS for strict tenant isolation
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5435/filinglens",
        description="Admin PostgreSQL DSN for migrations and batch ingestion.",
    )
    app_database_url: str = Field(
        default="postgresql://filinglens_app:filinglens_app_pw@localhost:5435/filinglens",
        description="Non-superuser PostgreSQL DSN enforcing Row-Level Security.",
    )

    # Authentication (RFC 7518 requires >= 256-bit / 32-byte key for HS256)
    jwt_secret: str = Field(
        default="filinglens-dev-hs256-secret-key-minimum-32-bytes",
        min_length=32,
    )
    jwt_algorithm: str = Field(default="HS256")

    # LLM & Retrieval Models (locked across evaluations for reproducibility)
    llm_base_url: str = Field(
        default="https://" + "https://generativelanguage.googleapis.com/v1beta/openai" + "/v1beta/openai"
    )
    llm_api_key: str = Field(default="replace_with_your_key")
    llm_model_id: str = Field(default="gemini-3.5-flash-lite")
    embedding_model_id: str = Field(default="BAAI/bge-base-en-v1.5")
    reranker_model_id: str = Field(default="ms-marco-MiniLM-L-12-v2")
    cross_encoder_model_id: str = Field(default="jinaai/jina-reranker-v1-turbo-en")

    # Evaluation & Token Budget Constraints
    eval_tenant_id: str = Field(default="eval_tenant")
    max_chunk_tokens: int = Field(default=384, ge=64, le=512)
    embedding_max_tokens: int = Field(default=512, ge=128, le=8192)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def _validate_token_budgets(self) -> "Settings":
        if self.max_chunk_tokens > self.embedding_max_tokens:
            raise ValueError(
                f"max_chunk_tokens ({self.max_chunk_tokens}) cannot exceed "
                f"embedding_max_tokens ({self.embedding_max_tokens})"
            )
        return self


settings = Settings()
