import os

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

DB_URI = os.getenv("POSTGRES_URI")
OWNER_GOOGLE_SUB = os.getenv("OWNER_GOOGLE_SUB", "").strip()
MEMORY_ENABLED = os.getenv("MEMORY_ENABLED", "").strip().lower() in {"1", "true"}

CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-5.4-mini")        # Replies and tool calls
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "gpt-5.4")  # Rolling conversation summary
TITLE_MODEL = os.getenv("TITLE_MODEL", "gpt-4o-mini")      # Sidebar title for a new chat

SUMMARY_TRIGGER = int(os.getenv("SUMMARY_TRIGGER", "12"))   # summarize earlier turns if the unsummarized message count exceeds Trigger.
