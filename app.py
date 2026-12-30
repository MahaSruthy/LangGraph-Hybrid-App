"""Web chat for the same graph. Run with: streamlit run app.py"""
import streamlit as st

from main import ask, explain_error, setup

EXAMPLES = [
    "What is the average salary in each department?",
    "How many days can employees work from home?",
    "Who has the highest salary, and what is the leave policy?",
]

st.set_page_config(page_title="Company Assistant", page_icon="💬")
st.title("Company Assistant")
st.caption("Ask about employees or company policies.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Try a question")
    clicked = next((text for text in EXAMPLES if st.button(text)), None)
    if st.button("Clear chat"):
        st.session_state.messages = []

def show(message):
    with st.chat_message(message["role"]):
        st.write(message["text"])
        result = message.get("result")
        if result:
            with st.expander(f"How this was answered: {result['route'].upper()}"):
                if result["sql"]:
                    st.code(result["sql"], language="sql")
                    st.dataframe(result["rows"], hide_index=True)
                for source in result["sources"]:
                    st.write("Source:", source)

for message in st.session_state.messages:
    show(message)

question = st.chat_input("Ask a question") or clicked
if question:
    user = {"role": "user", "text": question}
    show(user)
    try:
        with st.spinner("Thinking..."):
            setup()
            result = ask(question)
        reply = {"role": "assistant", "text": result["answer"], "result": result}
    except Exception as exc:
        reply = {"role": "assistant", "text": explain_error(exc)}
    show(reply)
    st.session_state.messages += [user, reply]
