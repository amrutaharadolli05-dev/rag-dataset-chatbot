"""Step 9: Streamlit chat interface."""
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.chatbot import RAGChatbot  # noqa: E402

st.set_page_config(page_title="College FAQ RAG Chatbot", page_icon="🎓")
st.title("🎓 College FAQ Chatbot")
st.caption("Answers come only from the supplied dataset. If it isn't there, I'll say so.")


@st.cache_resource(show_spinner="Loading embeddings and index...")
def get_bot() -> RAGChatbot:
    return RAGChatbot()


bot = get_bot()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Options")
    show_sources = st.checkbox("Show retrieved sources", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("**Try:** What is the admission eligibility for Computer Science?  \n"
                "**Paraphrase:** Does the institution help students find jobs?  \n"
                "**Unsupported:** What is the hostel fee?")


def render_sources(sources):
    with st.expander("Retrieved sources"):
        for s in sources:
            st.markdown(f"**Record #{s['source_id']}** (similarity {s['score']:.2f})  \n"
                        f"Q: {s['question']}  \nA: {s['answer']}")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if show_sources and m.get("sources"):
            render_sources(m["sources"])

if prompt := st.chat_input("Ask a question about the college..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = bot.ask(prompt)
            st.markdown(result["answer"])
            if show_sources and result["sources"]:
                render_sources(result["sources"])
            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
            )
        except Exception as e:  # API / retrieval failures
            st.error(f"Something went wrong: {e}")
