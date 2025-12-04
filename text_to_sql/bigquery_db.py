from sqlalchemy import create_engine
from llama_index.core import SQLDatabase

from .config import AppSettings


def create_bigquery_engine(settings: AppSettings):
    """
    Create a SQLAlchemy engine for BigQuery.

    Requires:
      - sqlalchemy-bigquery installed
      - GOOGLE_APPLICATION_CREDENTIALS env var pointing to a key JSON
    """
    if settings.bigquery_dataset:
        uri = f"bigquery://{settings.gcp_project_id}/{settings.bigquery_dataset}"
    else:
        uri = f"bigquery://{settings.gcp_project_id}"

    engine = create_engine(uri)
    return engine


def create_sql_database(settings: AppSettings) -> SQLDatabase:
    engine = create_bigquery_engine(settings)
    sql_database = SQLDatabase(engine)
    return sql_database
