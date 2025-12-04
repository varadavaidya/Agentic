import re
import traceback
from typing import Optional, Tuple, List, Dict

import pandas as pd
import streamlit as st
from google.cloud import bigquery
from llama_index.core import Settings

from text_to_sql.config import get_settings
from text_to_sql.bigquery_db import create_sql_database
from text_to_sql.llm_ollama import configure_llm_and_embeddings, get_llm


# -----------------------------
# 1. Cache: settings, LLM, schema text
# -----------------------------
@st.cache_resource(show_spinner=True)
def load_resources():
    """
    Initialize:
      - AppSettings (env-driven)
      - LLM via Ollama (in Settings.llm)
      - SQLDatabase for schema introspection
      - A plain-text schema description for the LLM

    Returns:
        (settings, llm, schema_text)
    """
    settings = get_settings()

    # Configure global LlamaIndex settings (LLM + embeddings)
    configure_llm_and_embeddings(settings)

    # We use SQLDatabase only to introspect table schemas, NOT to execute queries
    sql_database = create_sql_database(settings)

    # Build a textual schema description for all usable tables
    try:
        table_names = sql_database.get_usable_table_names()
    except Exception as e:
        raise RuntimeError(f"Failed to introspect tables from BigQuery via SQLDatabase: {e}")

    if not table_names:
        raise RuntimeError(
            "No tables found in the BigQuery dataset. "
            "Check BIGQUERY_PROJECT_ID and BIGQUERY_DATASET."
        )

    schema_chunks: List[str] = []
    for table in table_names:
        try:
            # get_single_table_info gives a nice human-readable schema description
            info = sql_database.get_single_table_info(table)
            schema_chunks.append(info)
        except Exception as e:
            schema_chunks.append(f"-- Failed to read schema for table {table}: {e}")

    schema_text = "\n\n".join(schema_chunks)

    # Use the globally configured LLM if available, else a direct instance
    llm = Settings.llm or get_llm(settings)

    return settings, llm, schema_text


# -----------------------------
# 2. Helper: clean raw SQL string
# -----------------------------
def clean_sql(raw_sql: str) -> str:
    """
    Clean the raw SQL string coming back from the LLM.

    - Strips whitespace
    - Removes ```sql ... ``` fences
    - Removes a single pair of surrounding quotes (", ')
    - Drops leading junk lines (e.g. "plaintext") before the first SELECT/WITH
    """
    if not raw_sql:
        return ""

    sql = raw_sql.strip()

    # Remove Markdown code fences, e.g. ```sql ... ```
    if sql.startswith("```"):
        # Remove leading ```sql or ``` and trailing ```
        sql = re.sub(r"^```[a-zA-Z]*\n?", "", sql)
        sql = re.sub(r"\n?```$", "", sql)
        sql = sql.strip()

    # Remove a single outer pair of quotes
    if len(sql) >= 2 and sql[0] == sql[-1] and sql[0] in ['"', "'"]:
        sql = sql[1:-1].strip()

    # Split into non-empty lines and drop junk before SQL
    lines = [ln for ln in sql.splitlines() if ln.strip()]
    if not lines:
        return ""

    start_idx = 0
    for i, ln in enumerate(lines):
        low = ln.strip().lower()
        if low.startswith("select") or low.startswith("with"):
            start_idx = i
            break

    sql = "\n".join(lines[start_idx:]).strip()
    return sql


# -----------------------------
# 3. Helper: BigQuery execution
# -----------------------------
def run_sql_query(sql: str, settings) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Execute the given SQL query on BigQuery using google-cloud-bigquery.

    Args:
        sql: Raw SQL string from the LLM.
        settings: AppSettings.

    Returns:
        (df, error_message)
        df = pandas DataFrame if success, else None
        error_message = None if success, else human-readable string
    """
    cleaned = clean_sql(sql)

    if not cleaned:
        return None, "No valid SQL was generated to execute."

    # Guard: ensure it actually looks like SQL
    lowered = cleaned.lower().lstrip()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        return None, (
            "The text-to-SQL engine did not produce a valid SQL query. "
            f"Got:\n{cleaned[:200]}..."
        )

    try:
        client = bigquery.Client(project=settings.gcp_project_id)

        default_dataset = (
            f"{settings.gcp_project_id}.{settings.bigquery_dataset}"
            if settings.bigquery_dataset
            else None
        )

        job_config = bigquery.QueryJobConfig(
            default_dataset=default_dataset,
            use_legacy_sql=False,
        )

        # Debug info in UI
        st.write("**Cleaned SQL being sent to BigQuery:**")
        st.code(cleaned, language="sql")

        job = client.query(cleaned, job_config=job_config)
        rows = list(job)
        df = pd.DataFrame([dict(r) for r in rows])

        return df, None

    except Exception as e:
        tb = traceback.format_exc()
        error_msg = f"Error running SQL on BigQuery: {e}"
        st.error(error_msg)
        with st.expander("Show traceback (debug)"):
            st.code(tb, language="text")
        return None, error_msg


# -----------------------------
# 4. Helper: LLM text-to-SQL
# -----------------------------
def generate_sql_with_llm(
    question: str,
    schema_text: str,
    llm,
    history: Optional[List[Dict]] = None,
) -> str:
    """
    Use the LLM directly (via Ollama) to generate a BigQuery SQL query.

    The prompt is designed so that the model outputs ONLY SQL,
    but can still use short conversation context from previous turns.
    """
    # Build a compact conversation context from history (if any)
    history = history or []
    recent = history[-3:]  # last 3 turns to keep prompt small

    convo_chunks = []
    for item in recent:
        q = item.get("question", "")
        expl = item.get("explanation", "")
        convo_chunks.append(
            f"- Previous question: {q}\n"
            f"  Model explanation: {expl[:300]}..."
        )

    convo_text = "\n".join(convo_chunks) if convo_chunks else "None."

    prompt = f"""
You are an expert BigQuery SQL generator.

You have access to:
- A set of BigQuery table schemas.
- A short summary of the previous conversation.
- The user's latest question.

Your job is to output ONLY a valid BigQuery SQL query that answers the LATEST question,
optionally using context from the previous turns.

CONVERSATION SO FAR (summary):
{convo_text}

STRICT RULES:
- You MUST answer only the latest user question.
- Output ONLY SQL code, nothing else.
- Do NOT include:
  - Explanations
  - Comments
  - The word "plaintext"
  - Any natural language before or after the query
  - Markdown code fences like ``` or ```sql
- Do NOT wrap the query in quotes.
- Use standard SQL compatible with BigQuery (no legacy SQL).

Here are the available tables and their schemas:

{schema_text}

Now, write a single SQL query that answers the following latest question:

Latest Question: {question}

SQL query:
""".strip()

    response = llm.complete(prompt)
    text = getattr(response, "text", str(response))
    return text.strip()



# -----------------------------
# 5. Helper: LLM explanation of results
# -----------------------------
def generate_llm_explanation(
    question: str,
    sql: str,
    df: Optional[pd.DataFrame],
) -> str:
    """
    Use the same LLM (configured in Settings.llm) to explain the SQL result.
    """
    llm = Settings.llm
    if llm is None:
        return "LLM is not configured (Settings.llm is None). Cannot generate explanation."

    preview_rows = ""
    if df is not None and not df.empty:
        # Use CSV to avoid extra dependencies
        preview_rows = df.head(5).to_csv(index=False)

    prompt_parts: List[str] = [
        "You are a helpful data analyst.",
        "",
        "The user asked this question in natural language:",
        question,
        "",
        "You (or another model) generated and executed the following SQL query on BigQuery:",
        sql,
    ]

    if preview_rows:
        prompt_parts.extend(
            [
                "",
                "Here is a preview of the first few rows of the result as CSV:",
                preview_rows,
            ]
        )
    else:
        prompt_parts.append(
            "\nThe query returned no rows or an empty result set."
        )

    prompt_parts.append(
        "\nIn clear, non-technical language, explain what the result means for the user. "
        "Highlight key patterns, counts, or any insights that would be interesting."
    )

    prompt = "\n".join(prompt_parts)

    try:
        response = llm.complete(prompt)
        text = getattr(response, "text", str(response))
        return text.strip()
    except Exception as e:
        tb = traceback.format_exc()
        st.error(f"Error while generating explanation with LLM: {e}")
        with st.expander("Show LLM traceback (debug)"):
            st.code(tb, language="text")
        return "Failed to generate LLM explanation due to an internal error."


# -----------------------------
# 6. Dataset & Table Explorer
# -----------------------------
def render_dataset_explorer(settings) -> None:
    """
    Render a simple BigQuery dataset & table explorer inside Streamlit.
    """
    st.subheader("🗂️ Dataset & Table Explorer")

    if not settings.bigquery_dataset:
        st.info(
            "BIGQUERY_DATASET is not set. "
            "Please configure it in your environment / .env file."
        )
        return

    try:
        client = bigquery.Client(project=settings.gcp_project_id)
        tables = list(client.list_tables(settings.bigquery_dataset))

        if not tables:
            st.warning(
                f"No tables found in dataset `{settings.gcp_project_id}.{settings.bigquery_dataset}`."
            )
            return

        table_ids = [t.table_id for t in tables]
        selected_table = st.selectbox(
            "Select a table to view its schema:",
            table_ids,
        )

        table_ref = f"{settings.gcp_project_id}.{settings.bigquery_dataset}.{selected_table}"
        table_obj = client.get_table(table_ref)

        st.markdown(f"**Full Table ID:** `{table_ref}`")

        schema_rows: List[Dict[str, str]] = []
        for col in table_obj.schema:
            schema_rows.append(
                {
                    "name": col.name,
                    "type": col.field_type,
                    "mode": col.mode,
                    "description": col.description or "",
                }
            )

        st.markdown("**Columns:**")
        st.dataframe(pd.DataFrame(schema_rows))

    except Exception as e:
        tb = traceback.format_exc()
        st.error(f"Error while exploring dataset: {e}")
        with st.expander("Show traceback (debug)"):
            st.code(tb, language="text")


# -----------------------------
# 7. Main UI
# -----------------------------
def main():
    st.set_page_config(page_title="BigQuery Text-to-SQL Agent", layout="wide")

    st.title("🧠 BigQuery Text-to-SQL Agent (Ollama + BigQuery)")
    st.caption(
        "Ask questions in natural language, generate SQL for your BigQuery dataset, "
        "run it, and get an LLM-generated explanation of the results."
    )

    # Load resources once
    with st.spinner("Initializing settings, LLM, and schema..."):
        settings, llm, schema_text = load_resources()

    # Sidebar: settings & explorer toggle
    with st.sidebar:
        st.header("Connection Settings")
        st.markdown(f"**GCP Project:** `{settings.gcp_project_id}`")
        if settings.bigquery_dataset:
            st.markdown(f"**Dataset:** `{settings.bigquery_dataset}`")
        else:
            st.markdown("**Dataset:** *(not set)*")

        st.markdown(f"**Location:** `{settings.bigquery_location or 'default'}`")
        st.markdown(f"**Ollama URL:** `{settings.ollama_base_url}`")
        st.markdown(f"**LLM Model:** `{settings.ollama_model_name}`")

        st.markdown("---")
        show_explorer = st.checkbox("Show Dataset & Table Explorer", value=False)

    if show_explorer:
        render_dataset_explorer(settings)
        st.markdown("---")

    st.subheader("💬 Ask a question in natural language")

    if "history" not in st.session_state:
        st.session_state["history"] = []

    user_question = st.text_area(
        "Your question:",
        placeholder="e.g., Show me the total loan amount per city for the last 30 days.",
        height=100,
    )

    run_button = st.button("Generate SQL and Run on BigQuery")

    if run_button:
        if not user_question.strip():
            st.warning("Please enter a question before running.")
            return

        try:
            # 1️⃣ Generate SQL using LLM and schema
            st.markdown("### 1️⃣ Generated SQL")
            with st.spinner("Generating SQL from your question..."):
                raw_sql = generate_sql_with_llm(
                user_question,
                schema_text,
                llm,
                history=st.session_state["history"],
                )


            st.write("**Raw SQL from LLM (before cleaning):**")
            st.code(raw_sql, language="sql")

            # 2️⃣ Execute on BigQuery
            st.markdown("### 2️⃣ Running SQL on BigQuery")
            df, error_msg = run_sql_query(raw_sql, settings)

            if error_msg:
                st.warning(error_msg)
                return

            if df is None:
                st.warning("No results returned (df is None).")
                return

            st.success(f"Query returned {len(df)} rows.")
            st.markdown("**Result preview (first 100 rows):**")
            st.dataframe(df.head(100))

            # 3️⃣ LLM Explanation of result
            st.markdown("### 3️⃣ LLM Explanation of the Result")
            with st.spinner("Generating natural language explanation..."):
                cleaned = clean_sql(raw_sql)
                explanation = generate_llm_explanation(user_question, cleaned, df)

            st.write(explanation)

            # Save to in-session history
            st.session_state["history"].append(
                {
                    "question": user_question,
                    "raw_sql": raw_sql,
                    "cleaned_sql": cleaned,
                    "rows": len(df),
                    "explanation": explanation,
                }
            )

        except Exception as e:
            tb = traceback.format_exc()
            st.error(f"Unexpected error while processing your request: {e}")
            with st.expander("Show traceback (debug)"):
                st.code(tb, language="text")

    # History
    if st.session_state["history"]:
        st.markdown("---")
        st.subheader("🕒 Conversation History (this session)")

        for i, item in enumerate(reversed(st.session_state["history"]), start=1):
            with st.expander(f"Q{i}: {item['question'][:80]}..."):
                st.markdown("**Question:**")
                st.write(item["question"])

                st.markdown("**Raw SQL from LLM:**")
                st.code(item["raw_sql"], language="sql")

                st.markdown("**Cleaned SQL executed on BigQuery:**")
                st.code(item["cleaned_sql"], language="sql")

                st.markdown(f"**Rows returned:** {item['rows']}")
                st.markdown("**LLM Explanation:**")
                st.write(item["explanation"])


if __name__ == "__main__":
    main()
