# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")

    app_name: str = "PeoplePrime HR help"
    # Runs with no accounts or keys: keyword search in memory, and answers quoted from the policy.
    demo_mode: bool = True

    # Each role signs in with its own key. An empty key turns that role off.
    employee_access_key: str = ""
    hr_access_key: str = ""

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    provider_timeout_seconds: float = 20

    pinecone_api_key: str = ""
    pinecone_index_name: str = "fde-hr-policy-rag"
    pinecone_namespace: str = "company-hr-kb"
    top_k: int = 4
    max_retries: int = 1

    # Public holiday lookups. Only the country and year are ever sent, never the question.
    public_lookup_enabled: bool = False
    tavily_api_key: str = ""

    max_upload_mb: int = 10
    data_dir: Path = BASE_DIR / "data" / "runtime"
    sample_kb_dir: Path = BASE_DIR / "data" / "sample_kb"
    hr_contact: str = "hr@peopleprime.example"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "copilot.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
