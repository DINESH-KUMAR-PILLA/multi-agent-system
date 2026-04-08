"""
Data Explorer — browse all SQLite tables live.
Accessible from the Streamlit sidebar as a second page.
"""
import os
import sys

import streamlit as st

st.set_page_config(
    page_title="Data Explorer · Property Platform",
    page_icon="🗄️",
    layout="wide",
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Load .env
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
import sqlite3
import pandas as pd
from db.connection import get_connection
from db.seed_data import seed

# ── Styles ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #f8f9fb; }
section[data-testid="stSidebar"] { background: #1a1f36; }
section[data-testid="stSidebar"] * { color: #e8ecf5 !important; }
.metric-card {
    background: white; border-radius: 12px; padding: 18px 22px;
    border: 1px solid #eaecf4; box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    text-align: center;
}
.metric-number { font-size: 36px; font-weight: 800; color: #3b4fd4; }
.metric-label  { font-size: 13px; color: #6b7280; margin-top: 4px; }
.page-header {
    background: linear-gradient(135deg, #1a1f36 0%, #3b4fd4 100%);
    color: white; padding: 22px 32px; border-radius: 16px; margin-bottom: 24px;
}
</style>
""", unsafe_allow_html=True)


# ── DB connection ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_db():
    conn = get_connection(config.DB_PATH)
    seed(conn)
    return conn


conn = get_db()


def q(sql: str, params=()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <h1 style="margin:0;font-size:26px">🗄️ SQLite Data Explorer</h1>
  <p style="margin:4px 0 0;opacity:.8;font-size:14px">
    Live view of <strong>property_intelligence.db</strong> · All tables · Real-time
  </p>
</div>
""", unsafe_allow_html=True)

# ── Metrics row ────────────────────────────────────────────────────────────────
counts = {
    "Properties":      conn.execute("SELECT COUNT(*) FROM properties").fetchone()[0],
    "Users":           conn.execute("SELECT COUNT(*) FROM user_profiles").fetchone()[0],
    "Bookings":        conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0],
    "Search History":  conn.execute("SELECT COUNT(*) FROM search_history").fetchone()[0],
    "Memory Entries":  conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0],
    "Notifications":   conn.execute("SELECT COUNT(*) FROM notifications_log").fetchone()[0],
}

icons = ["🏠", "👤", "📅", "🔍", "🧠", "🔔"]
cols = st.columns(6)
for col, (label, count), icon in zip(cols, counts.items(), icons):
    col.markdown(f"""
<div class="metric-card">
  <div class="metric-number">{count}</div>
  <div class="metric-label">{icon} {label}</div>
</div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🗄️ Data Explorer")
    st.markdown("---")
    table_choice = st.radio(
        "Select Table",
        ["🏠 Properties", "👤 Users", "📅 Bookings",
         "🔍 Search History", "🧠 Long-Term Memory", "🔔 Notifications"],
        index=0,
    )
    st.markdown("---")
    st.caption(f"DB: `{config.DB_PATH}`")
    if st.button("🔄 Refresh", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()

# ── Table views ────────────────────────────────────────────────────────────────

if table_choice == "🏠 Properties":
    st.subheader("🏠 Properties")

    # Filters
    fc1, fc2, fc3, fc4 = st.columns(4)
    cities = ["All"] + [r[0] for r in conn.execute(
        "SELECT DISTINCT city FROM properties ORDER BY city").fetchall()]
    city_f   = fc1.selectbox("City", cities)
    type_f   = fc2.selectbox("Type", ["All", "flat", "house", "studio", "bungalow"])
    beds_f   = fc3.selectbox("Bedrooms", ["All", "0", "1", "2", "3", "4", "5+"])
    avail_f  = fc4.selectbox("Status", ["All", "For Rent", "For Sale", "Both"])

    sql = "SELECT id, title, city, postcode, bedrooms, bathrooms, type, price_pcm, price_sale, is_for_rent, is_for_sale, status FROM properties WHERE 1=1"
    args = []
    if city_f  != "All": sql += " AND city=?";        args.append(city_f)
    if type_f  != "All": sql += " AND type=?";        args.append(type_f)
    if beds_f  != "All" and beds_f != "5+":
        sql += " AND bedrooms=?"; args.append(int(beds_f))
    elif beds_f == "5+":
        sql += " AND bedrooms>=5"
    if avail_f == "For Rent":  sql += " AND is_for_rent=1"
    if avail_f == "For Sale":  sql += " AND is_for_sale=1"
    if avail_f == "Both":       sql += " AND is_for_rent=1 AND is_for_sale=1"
    sql += " ORDER BY city, price_pcm"

    df = q(sql, args)
    df["price_pcm"]   = df["price_pcm"].apply(lambda x: f"£{x/100:,.0f}/mo" if x else "—")
    df["price_sale"]  = df["price_sale"].apply(lambda x: f"£{x/100:,.0f}"   if x else "—")
    df["is_for_rent"] = df["is_for_rent"].apply(lambda x: "✅" if x else "")
    df["is_for_sale"] = df["is_for_sale"].apply(lambda x: "✅" if x else "")

    df.columns = ["ID", "Title", "City", "Postcode", "Beds", "Baths",
                  "Type", "Rent/mo", "Sale Price", "For Rent", "For Sale", "Status"]
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(f"{len(df)} propert{'y' if len(df)==1 else 'ies'} shown")

    # Property detail
    st.markdown("---")
    st.markdown("#### 🔎 View Full Property Detail")
    prop_ids = [r[0] for r in conn.execute("SELECT id, title FROM properties ORDER BY city").fetchall()]
    prop_labels = {r[0]: f"{r[0]} — {r[1]}" for r in conn.execute("SELECT id, title FROM properties ORDER BY city").fetchall()}
    sel_id = st.selectbox("Select property", prop_ids, format_func=lambda x: prop_labels[x])
    if sel_id:
        row = conn.execute("SELECT * FROM properties WHERE id=?", (sel_id,)).fetchone()
        cols_names = [d[0] for d in conn.execute("SELECT * FROM properties WHERE id=?", (sel_id,)).description]
        detail_df = pd.DataFrame([dict(zip(cols_names, row))])
        st.dataframe(detail_df.T.rename(columns={0: "Value"}), use_container_width=True)


elif table_choice == "👤 Users":
    st.subheader("👤 User Profiles")
    df = q("SELECT id, name, email, preferred_type, max_budget_pcm, created_at, updated_at FROM user_profiles ORDER BY created_at DESC")
    df["max_budget_pcm"] = df["max_budget_pcm"].apply(lambda x: f"£{x/100:,.0f}/mo" if x else "—")
    df.columns = ["User ID", "Name", "Email", "Pref. Type", "Max Budget", "Created", "Updated"]
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(f"{len(df)} user(s)")

    # Preferred cities per user
    st.markdown("---")
    st.markdown("#### 🏙️ Preferred Cities")
    cities_data = []
    for row in conn.execute("SELECT id, name, preferred_cities FROM user_profiles").fetchall():
        import json
        cities = json.loads(row[2]) if row[2] else []
        cities_data.append({"User": row[1] or row[0], "Preferred Cities": ", ".join(cities) or "—"})
    st.dataframe(pd.DataFrame(cities_data), use_container_width=True, hide_index=True)


elif table_choice == "📅 Bookings":
    st.subheader("📅 Bookings")

    status_f = st.selectbox("Filter by status", ["All", "confirmed", "cancelled", "completed"])
    sql = """
        SELECT b.id, b.user_id, p.title as property, b.viewing_date, b.viewing_time,
               b.status, b.created_at
        FROM bookings b
        LEFT JOIN properties p ON b.property_id = p.id
    """
    if status_f != "All":
        sql += f" WHERE b.status='{status_f}'"
    sql += " ORDER BY b.viewing_date DESC, b.viewing_time DESC"

    df = q(sql)
    if not df.empty:
        df["id"] = df["id"].str[:12] + "…"
        status_icons = {"confirmed": "✅ confirmed", "cancelled": "❌ cancelled", "completed": "🏁 completed"}
        df["status"] = df["status"].apply(lambda x: status_icons.get(x, x))
        df.columns = ["Booking Ref", "User", "Property", "Date", "Time", "Status", "Created"]
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{len(df)} booking(s)")
    else:
        st.info("No bookings found.")

    # Stats
    st.markdown("---")
    st.markdown("#### 📊 Booking Stats")
    sc1, sc2, sc3 = st.columns(3)
    confirmed = conn.execute("SELECT COUNT(*) FROM bookings WHERE status='confirmed'").fetchone()[0]
    cancelled = conn.execute("SELECT COUNT(*) FROM bookings WHERE status='cancelled'").fetchone()[0]
    total     = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
    sc1.metric("Total Bookings",    total)
    sc2.metric("Confirmed",         confirmed)
    sc3.metric("Cancelled",         cancelled)


elif table_choice == "🔍 Search History":
    st.subheader("🔍 Search History")

    user_ids = ["All"] + [r[0] for r in conn.execute(
        "SELECT DISTINCT user_id FROM search_history ORDER BY user_id").fetchall()]
    user_f = st.selectbox("Filter by user", user_ids)

    sql = "SELECT id, user_id, query_raw, result_count, created_at FROM search_history"
    if user_f != "All":
        sql += f" WHERE user_id='{user_f}'"
    sql += " ORDER BY created_at DESC LIMIT 100"

    df = q(sql)
    if not df.empty:
        df["id"] = df["id"].str[:10] + "…"
        df.columns = ["ID", "User", "Query", "Results", "Searched At"]
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{len(df)} search(es)")

        # Most searched queries
        st.markdown("---")
        st.markdown("#### 🔥 Top Queries")
        top_q = q("SELECT query_raw, COUNT(*) as count FROM search_history GROUP BY query_raw ORDER BY count DESC LIMIT 10")
        top_q.columns = ["Query", "Times Searched"]
        st.dataframe(top_q, use_container_width=True, hide_index=True)
    else:
        st.info("No search history yet.")


elif table_choice == "🧠 Long-Term Memory":
    st.subheader("🧠 Long-Term Memory")

    df = q("""
        SELECT user_id, agent, key, value, source, updated_at
        FROM long_term_memory ORDER BY updated_at DESC
    """)
    if not df.empty:
        df.columns = ["User", "Agent", "Key", "Value", "Source", "Updated"]
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{len(df)} memory entries across {df['User'].nunique()} user(s)")
    else:
        st.info("No memory entries yet.")


elif table_choice == "🔔 Notifications":
    st.subheader("🔔 Notifications Log")

    df = q("""
        SELECT user_id, type, property_title, viewing_date, viewing_time,
               booking_id, sent_at
        FROM notifications_log ORDER BY sent_at DESC LIMIT 100
    """)
    if not df.empty:
        type_icons = {"confirmation": "✅", "cancellation": "❌", "reschedule": "🔄"}
        df["type"] = df["type"].apply(lambda x: f"{type_icons.get(x,'📬')} {x}")
        df["booking_id"] = df["booking_id"].apply(lambda x: x[:10]+"…" if x else "—")
        df.columns = ["User", "Type", "Property", "Date", "Time", "Booking Ref", "Sent At"]
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{len(df)} notification(s) sent")
    else:
        st.info("No notifications sent yet.")

# ── Raw SQL console ────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("🖥️ Raw SQL Console", expanded=False):
    st.markdown("Run any read-only `SELECT` query against the live database:")
    raw_sql = st.text_area(
        "SQL",
        value="SELECT * FROM properties WHERE city='London' ORDER BY price_pcm LIMIT 5;",
        height=80,
        label_visibility="collapsed",
    )
    if st.button("▶ Run Query", type="primary"):
        try:
            if not raw_sql.strip().upper().startswith("SELECT"):
                st.error("Only SELECT queries are allowed in the console.")
            else:
                result_df = q(raw_sql)
                st.dataframe(result_df, use_container_width=True, hide_index=True)
                st.success(f"{len(result_df)} row(s) returned")
        except Exception as e:
            st.error(f"Query error: {e}")
