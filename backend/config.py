import os

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

DB_URI = os.getenv("POSTGRES_URI")
CHAT_MODEL = "gpt-5.4-mini"
