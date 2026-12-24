from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    database_url: str = "postgresql://postgres:postgres@localhost:5435/filinglens"
    llm_base_url: str = "https://groq.com"
    llm_api_key: str = "gsk_replace_with_your_key"
    llm_model_id: str = "llama-3.3-70b-versatile"
    embedding_model_id: str = "BAAI/bge-base-en-v1.5"
    reranker_model_id: str = "ms-marco-MiniLM-L-12-v2"
    eval_tenant_id: str = "eval_tenant"
    max_chunk_tokens: int = 384
    embedding_max_tokens: int = 512

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
