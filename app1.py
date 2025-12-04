import pandas as pd
import streamlit as st

from text_to_sql.config import get_settings
from text_to_sql.query_engine import build_query_engine


# ---------- 1. Build / cache query engine ----------

@st.cache_resource(show_spinner=True)
def init_query_engine():
    """
    Cached initialization of:
      - App settings
      - LlamaIndex SQL query engine
      - SQLDatabase (for metadata/debug)
    """
    settings = get_settings()
    query_engine, sql_database = build_query_engine(settings)
    return query_engine, sql_database, settings


# ---------- 2. Conversation utilities ----------

def init_session_state():
    """
    Initialize session state keys we use for chat history.
    """
    if "history" not in st.session_state:
        # Each item:
        # {
        #   "question": str,
        #   "answer": str,
        #   "sql": str | None,
        #   "result_preview": list | None,
        #   "table_context": str | None,
        # }
        st.session_state["history"] = []


def build_conversational_query(
    history: list[dict],
    new_question: str,
    max_turns: int = 5,
) -> str:
    """
    Build a conversational query string that includes a compressed view
    of the last `max_turns` Q&A pairs plus the latest user question.

    This gets passed to `query_engine.query(...)`, so the LLM can use
    previous context to resolve pronouns like "that" / "these loans" etc.
    """
    if not history:
        # First turn: just use the raw question
        return new_question.strip()

    # Take only the most recent N turns to avoid blowing up context
    recent = history[-max_turns:]

    convo_lines = [
        "You are a text-to-SQL assistant working over a BigQuery database.",
        "You will see a short conversation history and a latest user question.",
        "Use the history ONLY to resolve references (e.g. 'that result', 'same cities as before'),",
        "but always generate SQL that answers the latest question based on the database."
    ]

    convo_lines.append("\nConversation so far:")

    for item in recent:
        q = item.get("question", "").strip()
        a = item.get("answer", "").strip()
        if q:
            convo_lines.append(f"User: {q}")
        if a:
            convo_lines.append(f"Assistant: {a}")

    convo_lines.append("\nNow answer the latest user question.")
    convo_lines.append(f"Latest user question: {new_question.strip()}")

    return "\n".join(convo_lines)


def render_history():
    """
    Render the chat history (questions, answers, SQL, result previews)
    from st.session_state["history"].
    """
    history = st.session_state.get("history", [])
    if not history:
        return

    st.subheader("🕒 Previous questions in this session")

    # Show in chronological order
    for idx, item in enumerate(history, start=1):
        st.markdown(f"**Q{idx}:** {item['question']}")
        st.markdown(f"**A{idx}:** {item['answer']}")

        if item.get("sql"):
            with st.expander(f"Show SQL for Q{idx}", expanded=False):
                st.code(item["sql"], language="sql")

        if item.get("result_preview") is not None:
            with st.expander(f"Show result preview for Q{idx}", expanded=False):
                try:
                    rows = item["result_preview"]
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True)
                except Exception:
                    st.write(item["result_preview"])

        if item.get("table_context"):
            with st.expander(f"Tables / schema used for Q{idx}", expanded=False):
                st.code(item["table_context"])


# ---------- 3. Streamlit main ----------

def main():
    st.set_page_config(
        page_title="BigQuery Text-to-SQL (Ollama + Qwen)",
        page_icon="",
        layout="wide",
    )

    init_session_state()

    st.title("BigQuery Text-to-SQL with Ollama (Qwen 2.5 Coder)")
    st.caption(
        "This app keeps your chat history for this browser session and uses it as context "
        "so you can ask follow-up questions like 'now only for Mumbai' or 'with the same filters as before'."
    )

    # Sidebar: show config
    with st.sidebar:
        st.markdown("---")
        if st.button("🧹 Clear chat history"):
            st.session_state["history"] = []
            st.success("Chat history cleared for this session.")

    # Init engine (cached)
    try:
        query_engine, sql_database, settings = init_query_engine()
    except Exception as e:
        st.error(f"Error initializing query engine: {e}")
        st.stop()

    # Show previous chats (above input)
    render_history()

    st.markdown("---")

    # Main input area
    question = st.text_area(
        "💬 Ask a question about your BigQuery data (supports follow-ups)",
        placeholder=(
            "Example:\n"
            "1) What is the total disbursed loan amount by city in 2024?\n"
            "2) Now show the same, but only for Mumbai."
        ),
        height=120,
    )

    run_button = st.button("Run query", type="primary")

    if run_button:
        if not question.strip():
            st.warning("Please enter a question.")
            st.stop()

        # Build conversational query so LLM can use previous turns
        conversational_query = build_conversational_query(
            st.session_state["history"],
            question,
            max_turns=5,  # you can tune this
        )

        with st.spinner("Thinking, generating SQL, and querying BigQuery..."):
            try:
                response = query_engine.query(conversational_query)
            except Exception as e:
                st.error(f"Error while running query: {e}")
                st.stop()

        # Extract pieces
        answer_str = str(response)
        sql = response.metadata.get("sql_query")
        result = response.metadata.get("result")
        table_context = response.metadata.get("table_context_str")

        # Show latest turn at the top
        st.subheader("✅ Latest answer")
        st.write(answer_str)

        if sql:
            st.subheader("📜 Generated SQL (latest)")
            st.code(sql, language="sql")

        if result is not None:
            st.subheader("📊 SQL Result (latest, preview)")
            try:
                rows = result
                if isinstance(rows, list):
                    rows = rows[: settings.max_rows]
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.write("Raw result:")
                st.write(result)
                st.info(f"(Could not convert to DataFrame cleanly: {e})")

        if table_context:
            st.subheader("🧩 Tables / schema used (latest)")
            st.code(table_context)

        # Save to history so future turns can use it
        history_item = {
            "question": question.strip(),
            "answer": answer_str,
            "sql": sql,
            # store a trimmed preview so history doesn't explode
            "result_preview": (
                result[: settings.max_rows] if isinstance(result, list) else result
            ),
            "table_context": table_context,
        }
        st.session_state["history"].append(history_item)


if __name__ == "__main__":
    main()
