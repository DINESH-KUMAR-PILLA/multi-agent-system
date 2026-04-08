import os

# LLM
MODEL = "claude-sonnet-4-6"
MAX_TOKENS_DEFAULT = 1024
MAX_TOKENS_SYNTHESIS = 512

# Database
DB_PATH = os.environ.get("DB_PATH", "property_intelligence.db")

# Notifications
NOTIFICATIONS_LOG = "notifications.log"

# Memory
MAX_SEARCH_HISTORY_FOR_RECOMMENDATION = 10
CITY_PREFERENCE_INFERENCE_THRESHOLD = 3  # searches in same city before inferring preference

# Booking
VIEWING_SLOT_DURATION_MINUTES = 30
