from typing import Tuple

from llama_index.core.indices.struct_store.sql_query import (
    SQLTableRetrieverQueryEngine,
)
from llama_index.core import Settings, SQLDatabase

from .config import AppSettings
from .bigquery_db import create_sql_database
from .schema_metadata import build_table_schemas_auto, build_table_object_index
from .llm_ollama import configure_llm_and_embeddings, get_llm
from llama_index.core.prompts import PromptTemplate

TEXT_TO_SQL_PROMPT = PromptTemplate(
    """
You are an expert BigQuery SQL generator.

You will be given:
- A natural language question.
- One or more BigQuery table schemas.

Your job is to output **only a valid BigQuery SQL query** that answers the question.

STRICT RULES:
- Output **only SQL code**, nothing else.
- Do NOT include any of the following:
  - Explanations
  - Comments
  - The word "plaintext"
  - Markdown code fences like ``` or ```sql
  - Natural language before or after the query
- Do NOT wrap the query in quotes.
- Do NOT add a trailing semicolon if the engine doesn’t require it (BigQuery accepts both with and without).

Assume:
- Standard SQL in BigQuery (NOT legacy SQL).
- If the question is ambiguous, make a reasonable assumption and still produce a valid query.

Now, based on the table schema and the user question, output ONLY the SQL query.
"""
)


def build_query_engine(settings):
    configure_llm_and_embeddings(settings)

    sql_database = create_sql_database(settings)
    table_schemas = build_table_schemas_auto(sql_database)
    obj_index = build_table_object_index(sql_database, table_schemas)

    llm = Settings.llm  # set in configure_llm_and_embeddings

    query_engine = SQLTableRetrieverQueryEngine(
        sql_database=sql_database,
        table_retriever=obj_index.as_retriever(similarity_top_k=2),
        llm=llm,
        synthesize_response=False,            # <--- IMPORTANT: no NL explanation
        text_to_sql_prompt=TEXT_TO_SQL_PROMPT # <--- use our SQL-only prompt
    )

    return query_engine, table_schemas
