"""Application settings loaded from environment variables and `.env`."""

from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for the Student Project Proposal Evaluator."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider Configuration
    LLM_PROVIDER: Literal["gemini", "openai", "ollama", "groq"] = Field(
        default="gemini",
        description="Active LLM backend provider: gemini, openai, ollama, or groq.",
    )
    LLM_MODEL: str = Field(
        default="gemini/gemini-3.5-flash-lite",
        description="Model identifier passed to CrewAI / LiteLLM.",
    )
    GEMINI_API_KEY: Optional[str] = Field(
        default=None,
        description="Google Gemini API key.",
    )
    OPENAI_API_KEY: Optional[str] = Field(
        default=None,
        description="OpenAI API key.",
    )
    GROQ_API_KEY: Optional[str] = Field(
        default=None,
        description="Groq API key.",
    )
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="Base URL for local Ollama server.",
    )

    # Multi-Agent Service Endpoints
    A2A_BUDGET_AGENT_URL: str = Field(
        default="http://127.0.0.1:8001",
        description="Base URL for the A2A Budget Agent service.",
    )
    ORCHESTRATOR_URL: str = Field(
        default="http://127.0.0.1:8000",
        description="Base URL for the LangGraph Orchestrator service.",
    )
    N8N_RESULT_WEBHOOK_URL: str = Field(
        default="http://localhost:5678/webhook/proposal-approved",
        description="Webhook URL for downstream n8n notification on approval.",
    )

    # Persistence & Vector Store Paths
    SQLITE_CHECKPOINT_DB: str = Field(
        default="data/langgraph_checkpoints.db",
        description="SQLite file path for LangGraph checkpoints.",
    )
    CHROMA_DB_DIR: str = Field(
        default="data/chroma_index",
        description="Directory for persistent ChromaDB vector index.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
