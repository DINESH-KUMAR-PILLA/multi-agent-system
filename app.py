"""
Property Intelligence Platform — Streamlit UI

Run:
    streamlit run app.py

The UI wraps the same Coordinator, agents, and data layer as the CLI.
Session state (InMemoryStore, LongTermMemory, conversation_history) is
stored in st.session_state, giving each browser tab its own isolated session.
"""
import os
import sys

import streamlit as st

# ── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="Property Intelligence Platform",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Bootstrap path so imports work from project root ─────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Load .env file if present (so ANTHROPIC_API_KEY persists without re-entry)
_env_file = os.path.join(PROJECT_ROOT, ".env")
if os.path.exists(_env_file):
    with open(_env_file) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                _k, _v = _k.strip(), _v.strip()
                if _k and _v and _v != "your_api_key_here":
                    os.environ.setdefault(_k, _v)

import config
from agents.booking_agent import BookingAgent
from agents.property_search_agent import PropertySearchAgent
from agents.recommendation_agent import RecommendationAgent
from coordinator.agent_registry import AgentRegistry
from coordinator.coordinator import Coordinator
from db.connection import get_connection
from db.seed_data import seed
from db.users_repo import get_or_create_user, get_user
from llm.client import LLMClient
from memory.long_term import LongTermMemory
from memory.short_term import InMemoryStore
from notifications.notifier import NotificationService


# ── Styles ────────────────────────────────────────────────────────────────────
STYLES = """
<style>
/* ── Global ─────────────────────────────────── */
[data-testid="stAppViewContainer"] {
    background: #f8f9fb;
}
section[data-testid="stSidebar"] {
    background: #1a1f36;
    border-right: 1px solid #2d3561;
}
section[data-testid="stSidebar"] * {
    color: #e8ecf5 !important;
}
section[data-testid="stSidebar"] .stTextInput input {
    background: #2d3561 !important;
    color: #fff !important;
    border: 1px solid #4a5280 !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] .stButton button {
    background: #3b4fd4 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    width: 100%;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: #2d3fa8 !important;
}

/* ── Header ──────────────────────────────────── */
.platform-header {
    background: linear-gradient(135deg, #1a1f36 0%, #3b4fd4 100%);
    color: white;
    padding: 24px 32px;
    border-radius: 16px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
}
.platform-header h1 {
    margin: 0;
    font-size: 28px;
    font-weight: 700;
}
.platform-header p {
    margin: 4px 0 0;
    opacity: 0.8;
    font-size: 14px;
}

/* ── Chat messages ───────────────────────────── */
.chat-container {
    max-height: 520px;
    overflow-y: auto;
    padding: 8px 0;
}
.msg-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 12px;
}
.msg-user .bubble {
    background: #3b4fd4;
    color: white;
    padding: 12px 18px;
    border-radius: 18px 18px 4px 18px;
    max-width: 72%;
    font-size: 15px;
    line-height: 1.5;
}
.msg-assistant {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 12px;
    gap: 10px;
    align-items: flex-start;
}
.msg-assistant .avatar {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, #1a1f36, #3b4fd4);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    flex-shrink: 0;
}
.msg-assistant .bubble {
    background: white;
    color: #1a1f36;
    padding: 12px 18px;
    border-radius: 18px 18px 18px 4px;
    max-width: 80%;
    font-size: 15px;
    line-height: 1.6;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    border: 1px solid #eaecf4;
    white-space: pre-wrap;
}

/* ── Property cards ──────────────────────────── */
.prop-card {
    background: white;
    border: 1px solid #e8ecf4;
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    transition: box-shadow 0.2s;
}
.prop-card:hover {
    box-shadow: 0 4px 16px rgba(59,79,212,0.12);
    border-color: #b8c2f0;
}
.prop-card-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 8px;
}
.prop-title {
    font-size: 16px;
    font-weight: 700;
    color: #1a1f36;
}
.prop-price {
    font-size: 15px;
    font-weight: 700;
    color: #3b4fd4;
    white-space: nowrap;
}
.prop-address {
    font-size: 13px;
    color: #6b7280;
    margin-bottom: 8px;
}
.prop-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 8px;
}
.badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
}
.badge-blue   { background: #eef1fd; color: #3b4fd4; }
.badge-green  { background: #e6f7f0; color: #0a7c4e; }
.badge-grey   { background: #f3f4f6; color: #4b5563; }
.badge-orange { background: #fff4e5; color: #b45309; }
.prop-features {
    font-size: 12px;
    color: #9ca3af;
    margin-top: 6px;
}
.prop-id {
    font-size: 11px;
    color: #c4c9d8;
    font-family: monospace;
}

/* ── Booking card ────────────────────────────── */
.booking-card {
    background: linear-gradient(135deg, #e6f7f0 0%, #d1f0e3 100%);
    border: 1px solid #a7e8c8;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 12px;
}
.booking-card h4 {
    color: #0a7c4e;
    font-size: 16px;
    margin: 0 0 10px;
}
.booking-detail {
    display: flex;
    gap: 8px;
    align-items: center;
    font-size: 14px;
    color: #1a5c3a;
    margin-bottom: 4px;
}
.booking-ref {
    font-size: 11px;
    font-family: monospace;
    color: #4a9e72;
    margin-top: 8px;
}

/* ── Input area ──────────────────────────────── */
.stTextInput input {
    border-radius: 12px !important;
    border: 2px solid #e2e5f0 !important;
    padding: 12px 16px !important;
    font-size: 15px !important;
    background: white !important;
}
.stTextInput input:focus {
    border-color: #3b4fd4 !important;
    box-shadow: 0 0 0 3px rgba(59,79,212,0.1) !important;
}
.stButton > button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    height: 46px !important;
}
.stButton > button[kind="primary"] {
    background: #3b4fd4 !important;
    border: none !important;
}
.stButton > button[kind="primary"]:hover {
    background: #2d3fa8 !important;
}

/* ── Quick action chips ──────────────────────── */
.quick-chip {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 20px;
    background: #eef1fd;
    color: #3b4fd4;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    margin: 3px;
    border: 1px solid #d0d8f5;
}
.quick-chip:hover {
    background: #3b4fd4;
    color: white;
}

/* ── Divider ─────────────────────────────────── */
.section-divider {
    border: none;
    border-top: 1px solid #eaecf4;
    margin: 16px 0;
}

/* ── Status tag ──────────────────────────────── */
.status-online {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #e6f7f0;
    color: #0a7c4e;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
}
</style>
"""


# ── Helper renderers ──────────────────────────────────────────────────────────

def _pence_to_display(pence: int | None) -> str:
    if pence is None:
        return "—"
    val = pence / 100
    if val >= 1_000_000:
        return f"£{val/1_000_000:.1f}m"
    if val >= 1_000:
        return f"£{val:,.0f}"
    return f"£{val:.0f}"


def render_property_card(prop: dict, index: int = 0) -> str:
    title = prop.get("title", "Property")
    address = prop.get("address", "")
    city = prop.get("city", "")
    postcode = prop.get("postcode", "")
    bedrooms = prop.get("bedrooms", 0)
    bathrooms = prop.get("bathrooms", 1)
    ptype = prop.get("type", "property").title()
    price_pcm = prop.get("price_pcm")
    price_sale = prop.get("price_sale")
    features = prop.get("features", [])
    prop_id = prop.get("id", "")
    is_for_rent = prop.get("is_for_rent", False)
    is_for_sale = prop.get("is_for_sale", False)

    beds_icon = "🛏️"
    bath_icon = "🚿"
    price_display = _pence_to_display(price_pcm) + "/mo" if is_for_rent and price_pcm else ""
    sale_display = _pence_to_display(price_sale) if is_for_sale and price_sale else ""

    price_html = ""
    if price_display and sale_display:
        price_html = f'<div class="prop-price">{price_display} &nbsp;|&nbsp; {sale_display}</div>'
    elif price_display:
        price_html = f'<div class="prop-price">{price_display}</div>'
    elif sale_display:
        price_html = f'<div class="prop-price">{sale_display}</div>'

    type_badge = f'<span class="badge badge-blue">🏠 {ptype}</span>'
    bed_badge = f'<span class="badge badge-grey">{beds_icon} {bedrooms} bed</span>'
    bath_badge = f'<span class="badge badge-grey">{bath_icon} {bathrooms} bath</span>'
    rent_badge = '<span class="badge badge-green">For Rent</span>' if is_for_rent else ""
    sale_badge = '<span class="badge badge-orange">For Sale</span>' if is_for_sale else ""

    feature_text = ""
    if features:
        feature_text = (
            f'<div class="prop-features">✨ {" · ".join(features[:5])}</div>'
        )

    return f"""
<div class="prop-card">
  <div class="prop-card-header">
    <div>
      <div class="prop-title">#{index + 1} &nbsp; {title}</div>
      <div class="prop-address">📍 {address}, {city} {postcode}</div>
    </div>
    {price_html}
  </div>
  <div class="prop-badges">
    {type_badge}{bed_badge}{bath_badge}{rent_badge}{sale_badge}
  </div>
  {feature_text}
  <div class="prop-id">ID: {prop_id}</div>
</div>
"""


def render_booking_card(booking: dict, prop_title: str = "") -> str:
    status = booking.get("status", "confirmed").upper()
    date = booking.get("viewing_date", "")
    time = booking.get("viewing_time", "")
    bid = booking.get("id", "")
    prop_id = booking.get("property_id", "")

    status_icon = "✅" if status == "CONFIRMED" else ("❌" if status == "CANCELLED" else "🔄")

    return f"""
<div class="booking-card">
  <h4>{status_icon} Booking {status}</h4>
  <div class="booking-detail">📌 {prop_title or prop_id}</div>
  <div class="booking-detail">📅 {date} &nbsp; 🕐 {time}</div>
  <div class="booking-ref">Ref: {bid}</div>
</div>
"""


def render_user_message(text: str) -> str:
    return f'<div class="msg-user"><div class="bubble">{text}</div></div>'


def render_assistant_message(text: str) -> str:
    safe = text.replace("<", "&lt;").replace(">", "&gt;")
    return f"""
<div class="msg-assistant">
  <div class="avatar">🏠</div>
  <div class="bubble">{safe}</div>
</div>
"""


# ── Session init ──────────────────────────────────────────────────────────────

@st.cache_resource
def get_db_connection():
    conn = get_connection(config.DB_PATH)
    seed(conn)
    return conn


def init_coordinator(api_key: str):
    conn = get_db_connection()
    llm = LLMClient(model=config.MODEL, api_key=api_key)
    notifier = NotificationService(conn=conn)

    search_agent = PropertySearchAgent(llm=llm, conn=conn)
    booking_agent = BookingAgent(llm=llm, conn=conn)
    rec_agent = RecommendationAgent(llm=llm, conn=conn)

    registry = AgentRegistry()
    registry.register("property_search", search_agent)
    registry.register("booking", booking_agent)
    registry.register("recommendation", rec_agent)

    return Coordinator(llm=llm, registry=registry, conn=conn, notifier=notifier)


def reset_session():
    for key in ["messages", "session_store", "ltm", "conversation_history",
                "coordinator", "user_id", "user_profile", "welcomed"]:
        st.session_state.pop(key, None)


# ── Main app ──────────────────────────────────────────────────────────────────

def main():
    st.markdown(STYLES, unsafe_allow_html=True)

    # ── Sidebar ──────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🏠 Property Platform")
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ── API Key ──────────────────────────────────────────────────
        _env_key = os.environ.get("ANTHROPIC_API_KEY", "")
        api_key = st.text_input(
            "Anthropic API Key",
            value=_env_key,
            type="password",
            placeholder="sk-ant-...",
            help="Your Anthropic API key. Set ANTHROPIC_API_KEY env var to pre-fill permanently.",
        )
        if _env_key:
            st.caption("🔑 Key loaded from environment")

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ── User login ───────────────────────────────────────────────
        st.markdown("### 👤 Session")
        user_id_input = st.text_input(
            "User ID",
            value=st.session_state.get("user_id", ""),
            placeholder="e.g. alice, user_001",
        )
        name_input = st.text_input(
            "Display Name (new users)",
            placeholder="e.g. Alice",
        )

        col1, col2 = st.columns(2)
        with col1:
            start_btn = st.button("▶ Start", use_container_width=True, type="primary")
        with col2:
            reset_btn = st.button("↺ Reset", use_container_width=True)

        if reset_btn:
            reset_session()
            st.rerun()

        if start_btn:
            if not api_key:
                st.error("Please enter your Anthropic API key.")
            elif not user_id_input.strip():
                st.error("Please enter a User ID.")
            else:
                reset_session()
                st.session_state.user_id = user_id_input.strip()
                st.session_state.api_key = api_key
                # Persist key in env so it survives reruns
                os.environ["ANTHROPIC_API_KEY"] = api_key
                conn = get_db_connection()
                user = get_or_create_user(conn, user_id_input.strip(), name=name_input.strip())
                st.session_state.user_profile = user
                st.session_state.coordinator = init_coordinator(api_key)
                st.session_state.session_store = InMemoryStore(user_id_input.strip())
                st.session_state.ltm = LongTermMemory(conn, user_id_input.strip())
                st.session_state.conversation_history = []
                st.session_state.messages = []
                st.session_state.welcomed = False
                st.rerun()

        # ── Profile panel ─────────────────────────────────────────────
        if st.session_state.get("user_id"):
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
            st.markdown("### 📋 Profile")
            profile = st.session_state.get("user_profile", {})
            name = profile.get("name", st.session_state["user_id"])
            st.markdown(f"**{name}**")
            st.markdown(f'<span class="status-online">🟢 Online</span>', unsafe_allow_html=True)
            cities = profile.get("preferred_cities", [])
            if cities:
                st.markdown(f"📍 Preferred: {', '.join(cities)}")
            ptype = profile.get("preferred_type")
            if ptype:
                st.markdown(f"🏠 Type: {ptype.title()}")
            budget = profile.get("max_budget_pcm")
            if budget:
                st.markdown(f"💰 Budget: up to {_pence_to_display(budget)}/mo")

            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
            st.markdown("### 💡 Try asking")
            quick_prompts = [
                "Find 2-bed flats in London",
                "Houses in Manchester under £1,800/month",
                "What would you recommend?",
                "Show my bookings",
                "Anything new since my last search?",
            ]
            for prompt in quick_prompts:
                if st.button(prompt, key=f"quick_{prompt}", use_container_width=True):
                    st.session_state["_pending_message"] = prompt
                    st.rerun()

    # ── Main area ─────────────────────────────────────────────────────
    if not st.session_state.get("user_id"):
        # Landing / login prompt
        st.markdown("""
<div class="platform-header">
  <div style="font-size:48px">🏠</div>
  <div>
    <h1>Property Intelligence Platform</h1>
    <p>AI-powered UK real estate assistant · Powered by Claude</p>
  </div>
</div>
""", unsafe_allow_html=True)

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.info("🔍 **Smart Search**\nFind properties by location, budget, bedrooms, or describe what you're looking for in plain English.")
        with col_b:
            st.info("📅 **Easy Booking**\nSchedule, reschedule, or cancel property viewings — with conflict detection and instant confirmation.")
        with col_c:
            st.info("✨ **Personalised Picks**\nGet recommendations tailored to your search history and viewing patterns.")

        st.markdown("---")
        st.markdown("### Getting started")
        st.markdown(
            "1. Enter your **Anthropic API Key** in the sidebar\n"
            "2. Enter a **User ID** (e.g. `alice` or `user_001`)\n"
            "3. Click **▶ Start** to begin your session"
        )
        return

    # ── Active session ────────────────────────────────────────────────
    # Guard: coordinator may be missing after a page reload even if user_id persists.
    # Auto-reinitialize using the stored API key (env var or session).
    user_id: str = st.session_state["user_id"]

    if "coordinator" not in st.session_state:
        _api_key = st.session_state.get("api_key") or os.environ.get("ANTHROPIC_API_KEY", "")
        if not _api_key:
            # No key available — drop back to login screen
            reset_session()
            st.rerun()
        conn = get_db_connection()
        user = get_or_create_user(conn, user_id, name="")
        st.session_state.user_profile = user
        st.session_state.coordinator = init_coordinator(_api_key)
        st.session_state.session_store = InMemoryStore(user_id)
        st.session_state.ltm = LongTermMemory(conn, user_id)
        st.session_state.conversation_history = []
        st.session_state.messages = []
        st.session_state.welcomed = False

    coord: Coordinator = st.session_state["coordinator"]
    session_store: InMemoryStore = st.session_state.setdefault("session_store", InMemoryStore(user_id))
    conn2 = get_db_connection()
    ltm: LongTermMemory = st.session_state.setdefault("ltm", LongTermMemory(conn2, user_id))
    history: list = st.session_state.setdefault("conversation_history", [])
    messages: list = st.session_state.setdefault("messages", [])

    # Header
    profile = st.session_state.get("user_profile", {})
    name = profile.get("name", user_id)
    st.markdown(f"""
<div class="platform-header">
  <div style="font-size:44px">🏠</div>
  <div>
    <h1>Property Intelligence Platform</h1>
    <p>Signed in as <strong>{name}</strong> · UK Real Estate Assistant</p>
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Welcome message (once per session) ────────────────────────────
    if not st.session_state.get("welcomed"):
        with st.spinner("Connecting…"):
            try:
                welcome = coord.build_welcome_message(user_id)
                st.session_state.welcomed = True
            except Exception as _we:
                _we_str = str(_we)
                if "401" in _we_str or "authentication" in _we_str.lower() or "invalid" in _we_str.lower():
                    st.error(
                        "⚠️ **Invalid API key** — the Anthropic API returned a 401 authentication error. "
                        "Please:\n1. Go to [console.anthropic.com](https://console.anthropic.com) → API Keys\n"
                        "2. Create a new key\n3. Update the `.env` file and click **↺ Reset** then **▶ Start**"
                    )
                    st.stop()
                welcome = f"Welcome{', ' + name if name else ''}! How can I help you today?"
                st.session_state.welcomed = True
        messages.append({"role": "assistant", "text": welcome, "data": None})

    # ── Chat display ──────────────────────────────────────────────────
    chat_html = '<div class="chat-container">'
    for msg in messages:
        if msg["role"] == "user":
            chat_html += render_user_message(msg["text"])
        else:
            chat_html += render_assistant_message(msg["text"])
    chat_html += "</div>"
    st.markdown(chat_html, unsafe_allow_html=True)

    # ── Rich cards from last assistant message ─────────────────────────
    last_assistant = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
    if last_assistant and last_assistant.get("data"):
        _render_rich_cards(last_assistant["data"])

    st.markdown("---")

    # ── Process pending quick-action prompt (runs before form renders) ────
    pending = st.session_state.pop("_pending_message", None)
    if pending:
        _handle_user_turn(pending, coord, user_id, session_store, ltm, history, messages)
        st.rerun()

    # ── Book Viewing dialog (shown when user clicks a Book button on a card) ──
    booking_prop = st.session_state.get("_booking_prop")
    if booking_prop:
        prop_title = booking_prop.get("title", "this property")
        prop_id    = booking_prop.get("id", "")
        st.markdown(f"""
<div style="background:linear-gradient(135deg,#e6f7f0,#d1f0e3);border:1px solid #a7e8c8;
border-radius:14px;padding:18px 22px;margin-bottom:16px;">
<h4 style="color:#0a7c4e;margin:0 0 4px">📅 Book a Viewing</h4>
<p style="color:#1a5c3a;margin:0;font-size:14px"><strong>{prop_title}</strong> · ID: {prop_id}</p>
</div>""", unsafe_allow_html=True)

        with st.form(key="booking_dialog_form", clear_on_submit=True):
            bc1, bc2, bc3 = st.columns([2, 2, 1])
            with bc1:
                b_date = st.date_input("📅 Viewing date", min_value=__import__('datetime').date.today())
            with bc2:
                b_time = st.selectbox("🕐 Time slot", [
                    "09:00","09:30","10:00","10:30","11:00","11:30",
                    "12:00","12:30","13:00","13:30","14:00","14:30",
                    "15:00","15:30","16:00","16:30","17:00",
                ], index=4)
            with bc3:
                st.markdown("<br>", unsafe_allow_html=True)
                b_submit = st.form_submit_button("Confirm →", type="primary", use_container_width=True)
            b_cancel = st.form_submit_button("✕ Cancel", use_container_width=False)

        if b_submit:
            booking_msg = (
                f"Book a viewing for property {prop_id} on "
                f"{b_date.strftime('%Y-%m-%d')} at {b_time}"
            )
            st.session_state.pop("_booking_prop", None)
            _handle_user_turn(booking_msg, coord, user_id, session_store, ltm, history, messages)
            st.rerun()
        if b_cancel:
            st.session_state.pop("_booking_prop", None)
            st.rerun()

    # ── Input form ────────────────────────────────────────────────────
    # NOTE: Do NOT use value= on the text_input here. With clear_on_submit=True,
    # Streamlit reruns on submit and value= would reset the field to "" before
    # we can read what the user typed, causing user_input.strip() to always be "".
    with st.form(key="chat_form", clear_on_submit=True):
        col_input, col_send = st.columns([5, 1])
        with col_input:
            user_input = st.text_input(
                "Message",
                placeholder="e.g. Find me a 2-bed flat in Manchester under £1,500/month",
                label_visibility="collapsed",
            )
        with col_send:
            submitted = st.form_submit_button("Send →", use_container_width=True, type="primary")

    if submitted and user_input.strip():
        _handle_user_turn(
            user_input.strip(), coord, user_id, session_store, ltm, history, messages
        )
        st.rerun()


def _handle_user_turn(
    user_input: str,
    coord: Coordinator,
    user_id: str,
    session_store: InMemoryStore,
    ltm: LongTermMemory,
    history: list,
    messages: list,
) -> None:
    """Process one user turn and append results to messages."""
    messages.append({"role": "user", "text": user_input, "data": None})

    with st.spinner("Thinking…"):
        try:
            cr = coord.handle_rich(
                user_message=user_input,
                user_id=user_id,
                session_store=session_store,
                long_term_memory=ltm,
                conversation_history=history,
            )
            messages.append({
                "role": "assistant",
                "text": cr.text,
                "data": cr.agent_results,
                "intent": cr.intent,
            })
        except Exception as exc:
            err_msg = str(exc)
            if "401" in err_msg or "authentication" in err_msg.lower() or "invalid x-api-key" in err_msg.lower():
                friendly = (
                    "❌ **Invalid API key** — your Anthropic API key is returning a 401 error.\n\n"
                    "Please:\n"
                    "1. Go to **console.anthropic.com → API Keys** and create a new key\n"
                    "2. Update `/Downloads/QG_AI/.env` with the new key\n"
                    "3. Click **↺ Reset** → **▶ Start** to reconnect"
                )
            elif "model" in err_msg.lower() and ("not found" in err_msg.lower() or "404" in err_msg):
                friendly = f"❌ Model not available: {err_msg}"
            else:
                friendly = f"❌ Error: {err_msg}"
            messages.append({"role": "assistant", "text": friendly, "data": None})


def _render_rich_cards(agent_results: list) -> None:
    """Render structured cards from AgentResult data below the last message."""
    if not agent_results:
        return

    for result in agent_results:
        if not result.success:
            continue

        data = result.data or {}

        # ── Property search results ────────────────────────────────────
        if result.agent_name == "property_search":
            properties = data.get("properties", [])
            if properties:
                total = data.get("total_found", len(properties))
                relaxed = data.get("relaxed_search", False)
                label = f"🔍 {total} propert{'y' if total == 1 else 'ies'} found"
                if relaxed:
                    label += " (relaxed search)"
                with st.expander(label, expanded=True):
                    for i, prop in enumerate(properties[:8]):
                        st.markdown(render_property_card(prop, i), unsafe_allow_html=True)
                        # Book Viewing button for each property
                        if st.button(
                            f"📅 Book Viewing — {prop.get('title', 'this property')}",
                            key=f"book_btn_{prop.get('id', i)}",
                            use_container_width=True,
                        ):
                            st.session_state["_booking_prop"] = prop
                            st.rerun()

        # ── Booking result ─────────────────────────────────────────────
        elif result.agent_name == "booking":
            booking = data.get("booking")
            action = data.get("action", "")
            if booking and action in ("created", "rescheduled"):
                prop_data = data.get("property", {})
                prop_title = prop_data.get("title", booking.get("property_id", ""))
                st.markdown(render_booking_card(booking, prop_title), unsafe_allow_html=True)
            elif action == "list":
                bookings = data.get("bookings", [])
                if bookings:
                    with st.expander(f"📅 {len(bookings)} booking(s)", expanded=True):
                        conn = get_db_connection()
                        from db.properties_repo import get_property_by_id
                        for b in bookings:
                            prop = get_property_by_id(conn, b["property_id"])
                            title = prop["title"] if prop else b["property_id"]
                            st.markdown(render_booking_card(b, title), unsafe_allow_html=True)

        # ── Recommendation results ─────────────────────────────────────
        elif result.agent_name == "recommendation":
            recs = data.get("recommendations", [])
            reasoning = data.get("reasoning", "")
            if recs:
                with st.expander(f"✨ {len(recs)} recommendation(s) for you", expanded=True):
                    if reasoning:
                        st.info(f"💬 {reasoning}")
                    for i, prop in enumerate(recs[:5]):
                        st.markdown(render_property_card(prop, i), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
