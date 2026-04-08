import sqlite3


def run_migrations(conn: sqlite3.Connection) -> None:
    """Create all tables if they don't exist. Safe to call on every startup."""
    cursor = conn.cursor()

    cursor.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;

        CREATE TABLE IF NOT EXISTS properties (
            id          TEXT PRIMARY KEY,
            title       TEXT NOT NULL,
            address     TEXT NOT NULL,
            city        TEXT NOT NULL,
            postcode    TEXT NOT NULL,
            type        TEXT NOT NULL CHECK(type IN ('flat','house','studio','bungalow')),
            bedrooms    INTEGER NOT NULL,
            bathrooms   INTEGER NOT NULL,
            price_pcm   INTEGER NOT NULL,
            price_sale  INTEGER,
            is_for_sale INTEGER NOT NULL DEFAULT 0,
            is_for_rent INTEGER NOT NULL DEFAULT 1,
            description TEXT NOT NULL DEFAULT '',
            features    TEXT NOT NULL DEFAULT '[]',
            status      TEXT NOT NULL DEFAULT 'available'
                            CHECK(status IN ('available','under_offer','let','sold')),
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS bookings (
            id                  TEXT PRIMARY KEY,
            property_id         TEXT NOT NULL,
            user_id             TEXT NOT NULL,
            status              TEXT NOT NULL DEFAULT 'confirmed'
                                    CHECK(status IN ('pending','confirmed','cancelled','completed')),
            viewing_date        TEXT NOT NULL,
            viewing_time        TEXT NOT NULL,
            notes               TEXT,
            confirmed_at        TEXT,
            cancelled_at        TEXT,
            cancellation_reason TEXT,
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL,
            FOREIGN KEY (property_id) REFERENCES properties(id)
        );
        CREATE INDEX IF NOT EXISTS idx_bookings_user ON bookings(user_id);
        CREATE INDEX IF NOT EXISTS idx_bookings_property_date
            ON bookings(property_id, viewing_date);

        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id             TEXT PRIMARY KEY,
            name                TEXT NOT NULL,
            email               TEXT NOT NULL,
            preferred_cities    TEXT NOT NULL DEFAULT '[]',
            preferred_type      TEXT,
            min_bedrooms        INTEGER,
            max_budget_pcm      INTEGER,
            max_budget_sale     INTEGER,
            lifestyle_tags      TEXT NOT NULL DEFAULT '[]',
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS search_history (
            id              TEXT PRIMARY KEY,
            user_id         TEXT NOT NULL,
            query_raw       TEXT NOT NULL,
            filters_json    TEXT NOT NULL DEFAULT '{}',
            result_ids      TEXT NOT NULL DEFAULT '[]',
            result_count    INTEGER NOT NULL DEFAULT 0,
            searched_at     TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_search_user ON search_history(user_id, searched_at);

        CREATE TABLE IF NOT EXISTS long_term_memory (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL,
            agent       TEXT NOT NULL,
            key         TEXT NOT NULL,
            value       TEXT NOT NULL,
            source      TEXT NOT NULL CHECK(source IN ('explicit','inferred')),
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_ltm_user_agent
            ON long_term_memory(user_id, agent);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_ltm_unique_key
            ON long_term_memory(user_id, agent, key);

        CREATE TABLE IF NOT EXISTS notifications_log (
            id              TEXT PRIMARY KEY,
            user_id         TEXT NOT NULL,
            type            TEXT NOT NULL,
            payload_json    TEXT NOT NULL,
            sent_at         TEXT NOT NULL
        );
    """)

    conn.commit()
