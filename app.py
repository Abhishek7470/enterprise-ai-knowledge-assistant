"""Streamlit UI. It only talks to the API."""
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"


def api(method, path, **kwargs):
    if "token" in st.session_state:
        kwargs["headers"] = {"Authorization": f"Bearer {st.session_state.token}"}
    try:
        response = requests.request(method, API_URL + path, timeout=600, **kwargs)
    except requests.ConnectionError:
        st.error("The API is not running. Start it with: uvicorn api:app")
        st.stop()
    if response.status_code == 401 and "token" in st.session_state:
        st.session_state.clear()
        st.rerun()
    if not response.ok:
        st.error(response.json().get("detail", response.text) if "json" in
                 response.headers.get("content-type", "") else response.text)
        st.stop()
    return response.json()


def show(message):
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("searched_for"):
            st.caption(f"Searched for: {message['searched_for']}")
        if message.get("sources"):
            with st.expander("Sources searched"):
                for source in message["sources"]:
                    st.markdown(f"**{source['file']}, page {source['page']}**")
                    st.text(source["text"])


st.title("Enterprise AI Knowledge Assistant")
st.session_state.setdefault("messages", [])

if "token" not in st.session_state:
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            result = api("post", "/login", json={"username": username, "password": password})
            st.session_state.update(token=result["token"], role=result["role"])
            st.rerun()
    st.stop()

with st.sidebar:
    st.header("Documents")
    st.caption(f"Logged in as {st.session_state.role}")
    if st.button("Log out"):
        st.session_state.clear()
        st.rerun()
    if st.session_state.role == "admin":
        uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
        if st.button("Index documents"):
            with st.spinner("Indexing..."):
                for upload in uploads:
                    api("post", "/upload", files={"file": (upload.name, upload.getvalue())})
                stats = api("post", "/index")
            st.success(
                f"Indexed: {stats['added']} | Unchanged: {stats['skipped']} | Removed: {stats['removed']}"
            )
            for failure in stats["failed"]:
                st.warning(failure)
    if st.button("Clear chat"):
        st.session_state.messages = []
    for name in api("get", "/documents"):
        st.write(f"- {name}")

for message in st.session_state.messages:
    show(message)

question = st.chat_input("Ask a question about your documents")

if question:
    history = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    user = {"role": "user", "content": question}
    show(user)
    with st.spinner("Thinking..."):
        result = api("post", "/ask", json={"question": question, "history": history[-3:]})
    reply = {
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "searched_for": result["searched_for"] if history else None,
    }
    show(reply)
    st.session_state.messages += [user, reply]
