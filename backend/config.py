from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = Field(default="development", alias="APP_ENV")
    mongodb_uri: str = Field(default="", alias="MONGODB_URI")
    mongodb_db: str = Field(default="vendorhub", alias="MONGODB_DB")

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    serper_api_key: str = Field(default="", alias="SERPER_API_KEY")
    jina_api_key: str = Field(default="", alias="JINA_API_KEY")

    gemini_model_query: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL_QUERY")
    gemini_model_extraction: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL_EXTRACTION")
    gemini_model_reasoning: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL_REASONING")
    gemini_model_embedding: str = Field(default="text-embedding-004", alias="GEMINI_MODEL_EMBEDDING")

    max_discovery_queries: int = Field(default=32, alias="MAX_DISCOVERY_QUERIES")
    discovery_max_rounds: int = Field(default=3, alias="DISCOVERY_MAX_ROUNDS")
    discovery_saturation_min_new: int = Field(default=8, alias="DISCOVERY_SATURATION_MIN_NEW")
    discovery_saturation_rate: float = Field(default=0.12, alias="DISCOVERY_SATURATION_RATE")
    discovery_rerank_top: int = Field(default=60, alias="DISCOVERY_RERANK_TOP")
    listicle_harvest_pages: int = Field(default=8, alias="LISTICLE_HARVEST_PAGES")
    enable_embeddings: bool = Field(default=True, alias="ENABLE_EMBEDDINGS")
    search_pages_per_query: int = Field(default=3, alias="SEARCH_PAGES_PER_QUERY")
    search_results_per_page: int = Field(default=10, alias="SEARCH_RESULTS_PER_PAGE")
    max_vendor_scrape_pages: int = Field(default=12, alias="MAX_VENDOR_SCRAPE_PAGES")
    http_timeout_seconds: float = Field(default=20, alias="HTTP_TIMEOUT_SECONDS")
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")
    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173", alias="CORS_ORIGINS")

    @field_validator(
        "app_env",
        "mongodb_uri",
        "mongodb_db",
        "gemini_api_key",
        "serper_api_key",
        "jina_api_key",
        "gemini_model_query",
        "gemini_model_extraction",
        "gemini_model_reasoning",
        "gemini_model_embedding",
        "api_base_url",
        "cors_origins",
        mode="before",
    )
    @classmethod
    def strip_env_strings(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("mongodb_uri", mode="after")
    @classmethod
    def normalize_mongodb_uri(cls, value: str) -> str:
        if not value:
            return value
        # A raw "@" inside a MongoDB password must be encoded as "%40".
        # The provided URI pattern often arrives as "...password@@cluster...".
        if value.startswith(("mongodb://", "mongodb+srv://")) and "@@" in value and "%40@" not in value:
            return value.replace("@@", "%40@", 1)
        return value

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def has_search_config(self) -> bool:
        return bool(self.gemini_api_key and self.serper_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
