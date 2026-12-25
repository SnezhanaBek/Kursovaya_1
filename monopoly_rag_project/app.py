import streamlit as st
from rag_chain import create_bot

st.set_page_config(page_title="Правила «Монополии» — RAG", page_icon="🎲")
st.title("Справочный чат-бот по правилам «Монополии»")
st.caption(
    "Ответы формируются по локально индексированной инструкции. "
    "Проверяйте редакцию и страницы источника."
)

@st.cache_resource
def load_bot():
    return create_bot()

try:
    bot = load_bot()
except Exception as exc:
    st.error(f"Не удалось загрузить индекс или модель: {exc}")
    st.info("Проверьте наличие PDF, выполните python ingest.py и запустите Ollama.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["text"])
        if item.get("sources"):
            with st.expander("Источники"):
                for source in item["sources"]:
                    st.write(
                        f"Страница {source['page']} · {source['chunk_id']} "
                        f"· distance={source['distance']}"
                    )
                    st.caption(source["text"])

question = st.chat_input("Задайте вопрос по правилам")
if question:
    st.session_state.history.append({"role": "user", "text": question})
    with st.chat_message("assistant"):
        with st.spinner("Поиск по инструкции и подготовка ответа…"):
            try:
                result = bot.answer(question)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Источники"):
                        for source in result["sources"]:
                            st.write(
                                f"Страница {source['page']} · "
                                f"{source['chunk_id']} · "
                                f"distance={source['distance']}"
                            )
                            st.caption(source["text"])
                st.session_state.history.append({
                    "role": "assistant",
                    "text": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as exc:
                st.error(f"Техническая ошибка: {exc}")
                st.session_state.history.append({
                    "role": "assistant",
                    "text": f"Техническая ошибка: {exc}",
                    "sources": [],
                })
