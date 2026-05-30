import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import streamlit as st

st.set_page_config(
    page_title="FinReports Intelligence",
    page_icon="📊",
    layout="wide",
)

# ── Helpers ────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_embedding_model():
    """Load once at startup, shared across all sessions and requests."""
    from finreports.rag.embeddings import _get_model
    return _get_model()

@st.cache_resource
def load_faiss_index():
    """Load FAISS index once at startup."""
    from finreports.rag.vector_store import load_index
    return load_index()


@st.cache_resource
def load_reranker():
    """Load cross-encoder reranker once at startup."""
    from finreports.rag.reranker import _get_reranker
    return _get_reranker()


# Прогреваем при старте — все модели загружаются один раз
load_embedding_model()
load_faiss_index()
load_reranker()


@st.cache_data(ttl=60)
def get_tickers():
    from finreports.database import get_session, init_db
    init_db()
    from finreports.models import DocumentRegistry
    with get_session() as session:
        rows = session.query(DocumentRegistry.ticker).distinct().all()
    return sorted(r[0] for r in rows)


@st.cache_data(ttl=60)
def get_documents(ticker: str):
    from finreports.database import get_session
    from finreports.models import DocumentRegistry
    with get_session() as session:
        docs = (
            session.query(DocumentRegistry)
            .filter(DocumentRegistry.ticker == ticker)
            .order_by(DocumentRegistry.available_from)
            .all()
        )
        return [
            {
                "document_id": d.document_id,
                "fiscal_period": d.fiscal_period,
                "fiscal_year": d.fiscal_year,
                "available_from": d.available_from,
            }
            for d in docs
        ]


@st.cache_data(ttl=60)
def get_features(ticker: str, as_of_date: date):
    from finreports.features.build_features import build_features_for_ticker
    return build_features_for_ticker(ticker, as_of_date)


def fmt_num(v):
    if v is None:
        return "—"
    if abs(v) >= 1_000_000:
        return f"{v/1_000_000:,.1f} млрд"
    if abs(v) >= 1_000:
        return f"{v/1_000:,.0f} млн"
    return f"{v:,.0f} тыс."


def fmt_pct(v):
    if v is None:
        return "—"
    return f"{v*100:.2f}%"


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📊 FinReports Intelligence")
    st.caption("RAG по финансовой отчётности")
    st.divider()

    tickers = get_tickers()
    if not tickers:
        st.error("Нет документов в БД. Запустите pipeline.")
        st.stop()

    ticker = st.selectbox("Компания", tickers)

    as_of_date = st.date_input(
        "Дата анализа",
        value=date.today(),
        min_value=date(2020, 1, 1),
        max_value=date.today(),
    )

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        api_key = st.text_input("API ключ", type="password")
    else:
        st.success("API ключ загружен из env")

    os.environ["OPENAI_API_KEY"] = api_key

    st.divider()

    docs = get_documents(ticker)
    available = [d for d in docs if d["available_from"] <= as_of_date]
    future = [d for d in docs if d["available_from"] > as_of_date]

    st.markdown("**Доступные отчёты:**")
    for d in available:
        st.success(f"✓ {d['fiscal_year']} {d['fiscal_period']}")
    for d in future:
        st.error(f"✗ {d['fiscal_year']} {d['fiscal_period']} (ещё не вышел)")

    if st.button("🗑 Очистить чат", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Финансовые показатели ──────────────────────────────────────────────────────

st.header(f"📈 {ticker}")
st.caption(f"as_of_date: **{as_of_date}** — доступно отчётов: **{len(available)}**")

features = get_features(ticker, as_of_date)
if features:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Выручка", fmt_num(features.get("revenue")))
    c2.metric("Чистая прибыль", fmt_num(features.get("net_income")))
    c3.metric("Активы", fmt_num(features.get("total_assets")))
    c4.metric("Net margin", fmt_pct(features.get("net_margin")))
    c5.metric("Equity ratio", fmt_pct(features.get("equity_ratio")))
    c6.metric("ROE", fmt_pct(features.get("roe")))

st.divider()

# ── Чат ───────────────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# Быстрые вопросы
st.markdown("**Быстрые вопросы:**")
q_cols = st.columns(3)
quick = [
    "Каково финансовое положение компании?",
    "Как изменилась выручка по сравнению с прошлым годом?",
    "Какова долговая нагрузка компании?",
]
clicked_quick = None
for col, q in zip(q_cols, quick):
    if col.button(q, use_container_width=True):
        clicked_quick = q

# История сообщений
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("citations"):
            with st.expander(f"📄 Источники ({len(msg['citations'])})"):
                for c in msg["citations"]:
                    st.markdown(f"**[{c['ref']}]** `{c['document_id']}` стр. {c['page']} (score={c['score']:.3f})")
                    st.caption(c["text_preview"])

# Поле ввода
user_input = st.chat_input("Задайте вопрос по отчётности...")

# Используем быстрый вопрос или ввод
question = clicked_quick or user_input

if question:
    if not api_key:
        st.error("Нет API ключа.")
        st.stop()
    if not available:
        st.error("Нет доступных документов на выбранную дату.")
        st.stop()

    # Показываем вопрос пользователя
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Получаем ответ
    with st.chat_message("assistant"):
        with st.spinner("Ищу в отчётах..."):
            try:
                from finreports.rag.answer import ask as rag_ask
                result = rag_ask(question, ticker=ticker, as_of_date=as_of_date)

                answer = result["answer"]
                citations = result.get("citations", [])

                st.markdown(answer)

                if citations:
                    with st.expander(f"📄 Источники ({len(citations)})"):
                        for c in citations:
                            st.markdown(f"**[{c['ref']}]** `{c['document_id']}` стр. {c['page']} (score={c['score']:.3f})")
                            st.caption(c["text_preview"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                })

            except Exception as e:
                import traceback
                err = traceback.format_exc()
                st.error(f"Ошибка: {e}")
                st.code(err)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Ошибка: {e}",
                    "citations": [],
                })
