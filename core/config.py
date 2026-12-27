
import os
from pathlib import Path
from dotenv import load_dotenv



BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PROJECT_NAME = "InfoMiner"
PROJECT_VERSION = "1.0.0"

# ----------------------------------
# DIRECTORIES
# ----------------------------------

DATA_DIR = BASE_DIR / "data"

UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"

DATABASE_PATH = DATA_DIR / "infominer.db"

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

MAX_UPLOAD_SIZE = 500 * 1024 * 1024  # 500 MB

# ----------------------------------
# AUTHENTICATION
# ----------------------------------

SESSION_SECRET_KEY = os.getenv("SESSION_SECRET_KEY")

if not SESSION_SECRET_KEY:
    raise RuntimeError(
        "SESSION_SECRET_KEY is missing. Add it to your .env file."
    )

SESSION_COOKIE_NAME = "infominer_session"

SESSION_MAX_AGE = 60 * 60 * 24 * 7  # 7 days

SESSION_HTTPS_ONLY = os.getenv(
    "SESSION_HTTPS_ONLY", "false"
).lower() == "true"

# ----------------------------------
# GUEST MODE
# ----------------------------------

GUEST_SESSION_MAX_AGE = 60 * 60 * 24  # 24 hours

# ----------------------------------
# DIRECTORY INITIALIZATION
# ----------------------------------

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
