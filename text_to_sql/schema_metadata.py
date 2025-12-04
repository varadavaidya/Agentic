from typing import List

from llama_index.core import VectorStoreIndex, SQLDatabase
from llama_index.core.objects import (
    SQLTableSchema,
    SQLTableNodeMapping,
    ObjectIndex,
)


def build_table_schemas_auto(sql_database: SQLDatabase) -> list[SQLTableSchema]:
    """
    Auto-discover all tables in the dataset and create basic schemas.

    Later you can replace / extend this with rich per-table descriptions
    for better performance.
    """
    table_names = sql_database.get_usable_table_names()
    table_schemas: List[SQLTableSchema] = []

    for name in table_names:
        schema = SQLTableSchema(
            table_name=name,
            context_str=(
                f"BigQuery table `{name}` in the configured dataset. "
                "Contains structured NBFC/business data."
            ),
        )
        table_schemas.append(schema)

    if not table_schemas:
        raise RuntimeError(
            "No tables found in the BigQuery dataset. "
            "Check BIGQUERY_PROJECT_ID and BIGQUERY_DATASET."
        )

    return table_schemas


def build_table_object_index(
    sql_database: SQLDatabase,
    table_schemas: list[SQLTableSchema],
) -> ObjectIndex:
    """
    Build an ObjectIndex over table schemas using embeddings
    so we can retrieve only relevant tables for each question.
    """
    table_node_mapping = SQLTableNodeMapping(sql_database)
    obj_index = ObjectIndex.from_objects(
        table_schemas,
        table_node_mapping,
        VectorStoreIndex,  # uses Settings.embed_model
    )
    return obj_index
