import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load .env if present
load_dotenv()


@dataclass
class AppSettings:
    gcp_project_id: str
    bigquery_dataset: str | None
    bigquery_location: str | None
    ollama_base_url: str
    ollama_model_name: str
    max_rows: int


def get_settings() -> AppSettings:
    return AppSettings(
        gcp_project_id=os.getenv("BIGQUERY_PROJECT_ID", "your-project-id"),
        bigquery_dataset=os.getenv("BIGQUERY_DATASET", None),
        bigquery_location=os.getenv("BIGQUERY_LOCATION", None),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model_name=os.getenv("OLLAMA_MODEL_NAME", "qwen2.5-coder:3b"),
        max_rows=int(os.getenv("MAX_ROWS", "200")),
    )
