import re
import sqlite3
from contextlib import closing
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langchain_ollama import ChatOllama

from database import DB_PATH, create_database
from documents import create_vector_database, is_empty, vectorstore

MAX_SQL_ATTEMPTS = 3

llm = ChatOllama(model="llama3.2:1b", temperature=0)

class AgentState(TypedDict, total=False):
    question: str
    route: str          # "sql", "rag" or "both"
    context: str
    sql: str            # the query that ran
    rows: list          # its result
    sources: list       # policy sections used
    answer: str

POLICY_WORDS = [
    "policy", "policies", "leave", "work from home", "wfh",
    "remote", "remotely", "attendance", "working hours", "office hours",
]
# Clearly about the employees table, even when the question also mentions a policy.
DATA_WORDS = [
    "salary", "salaries", "department", "departments", "experience",
    "experienced", "earn", "earns", "highest", "lowest", "average",
    "how many employees", "list employees", "list all employees",
]
# These appear in both kinds of question, so they count only when no policy word is present.
GENERAL_WORDS = ["employee", "employees", "count", "total", "database", "how many"]

def has_any(question: str, words: list) -> bool:
    return any(re.search(rf"\b{re.escape(word)}\b", question) for word in words)

def router_node(state: AgentState):
    """Choose SQL for employee data, RAG for policies, or both."""
    question = state["question"].lower()
    policy = has_any(question, POLICY_WORDS)
    data = has_any(question, DATA_WORDS)

    if policy and data:
        route = "both"
    elif policy:
        route = "rag"
    elif data or has_any(question, GENERAL_WORDS):
        route = "sql"
    else:
        route = "rag"
    return {"route": route}

def split_question(question: str):
    """Split a two-part question into its data part and its policy part."""
    parts = [part.strip() for part in re.split(r",|;|\?|\band\b", question, flags=re.I) if part.strip()]
    policy = [part for part in parts if has_any(part.lower(), POLICY_WORDS)]
    data = [part for part in parts if part not in policy]
    return " and ".join(data) or question, " and ".join(policy) or question

def run_read_only_sql(sql_query: str) -> list:
    """Run one SELECT on a read-only connection."""
    if not re.match(r"^\s*SELECT\b", sql_query, flags=re.I):
        raise ValueError("The generated query was not a SELECT statement.")
    if ";" in sql_query.rstrip("; \n"):
        raise ValueError("Only one SQL statement is allowed.")

    with closing(sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only = ON")
        cursor = conn.execute(sql_query)
        columns = [item[0] for item in cursor.description or []]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

def query_database(question: str):
    """Ask the LLM for SQL. If the query fails, show it the error and let it try again."""
    prompt = f"""
Convert the question into one SQLite SELECT query.
Use only this table:
employees(id INTEGER, name TEXT, department TEXT, salary INTEGER, experience INTEGER)
department is one of 'IT', 'HR', 'Finance'. experience is in years.

Examples:
Question: How many employees are in HR?
SELECT COUNT(*) AS total FROM employees WHERE department = 'HR'
Question: Average salary in each department
SELECT department, AVG(salary) AS average_salary FROM employees GROUP BY department
Question: Who has the highest salary?
SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 1

Return only SQL, without Markdown fences.
Question: {question}
"""
    feedback = ""
    for attempt in range(1, MAX_SQL_ATTEMPTS + 1):
        text = llm.invoke(prompt + feedback).content.strip()
        sql_query = re.sub(r"^```(?:sql)?\s*|\s*```$", "", text, flags=re.I).strip()
        try:
            return sql_query, run_read_only_sql(sql_query)
        except (sqlite3.Error, ValueError) as exc:
            if attempt == MAX_SQL_ATTEMPTS:
                raise ValueError(
                    f"No working SQL after {attempt} attempts. Last error: {exc}. "
                    "Try asking in a simpler way."
                ) from exc
            feedback = (
                f"\nYour last query was:\n{sql_query}\nIt failed with: {exc}\n"
                "Return a corrected SELECT query only.\n"
            )

def retrieval_node(state: AgentState):
    """Collect context from the database, the policy documents, or both."""
    question, route = state["question"], state["route"]
    context, update = [], {"sql": "", "rows": [], "sources": []}
    data_part, policy_part = split_question(question) if route == "both" else (question, question)

    if route in ("sql", "both"):
        update["sql"], update["rows"] = query_database(data_part)
        context.append(f"Employee database result:\n{update['rows']}")

    if route in ("rag", "both"):
        results = vectorstore.similarity_search(policy_part, k=2)
        context.append("Company policies:\n" + "\n\n".join(doc.page_content for doc in results))
        update["sources"] = [
            f"{doc.metadata.get('title', 'Policy')} ({doc.metadata.get('source', 'unknown file')})"
            for doc in results
        ]

    update["context"] = "\n\n".join(context)
    return update

def responder_node(state: AgentState):
    prompt = f"""
You are a helpful company assistant.
Answer the question using only the supplied context.
If the context does not contain the answer, say the information is unavailable.
Do not invent facts.

Context:
{state["context"]}

Question:
{state["question"]}
"""
    return {"answer": llm.invoke(prompt).content}

def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("router", router_node)
    workflow.add_node("retriever", retrieval_node)
    workflow.add_node("responder", responder_node)

    workflow.add_edge(START, "router")
    workflow.add_edge("router", "retriever")
    workflow.add_edge("retriever", "responder")
    workflow.add_edge("responder", END)
    return workflow.compile()

app = build_graph()

def setup():
    """Create the employee database and policy store if they are missing."""
    if not DB_PATH.exists():
        create_database()
    if is_empty():
        create_vector_database()

def ask(question: str) -> AgentState:
    return app.invoke({"question": question})

def explain_error(exc: Exception) -> str:
    text = str(exc)
    if "connect" in text.lower():
        return "Can't reach Ollama. Start the Ollama app (or run: ollama serve) and try again."
    if "not found" in text.lower() and "model" in text.lower():
        return "An Ollama model is missing. Run: ollama pull llama3.2:1b  and  ollama pull nomic-embed-text"
    return f"Error: {text}"

if __name__ == "__main__":
    print("LangGraph RAG + SQL application")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("Ask a question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            setup()
            result = ask(question)
        except Exception as exc:
            print(f"\n{explain_error(exc)}\n")
            continue

        print(f"\nRoute: {result['route'].upper()}")
        if result["sql"]:
            print("SQL:", result["sql"])
            print("SQL result:", result["rows"])
        if result["sources"]:
            print("Sources:", ", ".join(result["sources"]))
        print("\nAnswer:")
        print(result["answer"])
        print("-" * 60)
