from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    database_url: str = "postgresql://postgres:postgres@localhost:5435/filinglens"
    app_database_url: str = "postgresql://filinglens_app:filinglens_app_pw@localhost:5435/filinglens"
    jwt_secret: str = "filinglens-dev-hs256-secret-key-minimum-32-bytes"
    jwt_algorithm: str = "HS256"
    llm_base_url: str = "https://googleapis.com"
    llm_api_key: str = "replace_with_your_key"
    llm_model_id: str = "gemini-3.5-flash-lite"
    embedding_model_id: str = "BAAI/bge-base-en-v1.5"
    reranker_model_id: str = "ms-marco-MiniLM-L-12-v2"
    eval_tenant_id: str = "eval_tenant"
    max_chunk_tokens: int = 384
    embedding_max_tokens: int = 512

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
