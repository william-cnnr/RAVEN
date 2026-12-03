
from datetime import datetime, timezone
from pathlib import Path
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# ============================================================
# API ROUTERS
# ============================================================

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.memory import router as memory_router
from app.api.voice import router as voice_router
from app.api.filesystem import router as filesystem_router
from app.api.approvals import router as approvals_router

# ============================================================
# SERVICES
# ============================================================

from app.services.memory_service import initialize_database
from app.services.auth_service import initialize_auth_database

# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(
    filename=LOG_DIR / "raven.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    encoding="utf-8",
)

logger = logging.getLogger("RAVEN")

# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="RAVEN Core",
    description=(
        "Central backend for the RAVEN AI Assistant, "
        "including Owner Authentication, Chat, Memory, Voice, "
        "File System, Permission Manager, and Audit Log."
    ),
    version="0.3.0",
)

# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# API ROUTERS
# ============================================================

# Owner Authentication
app.include_router(
    auth_router,
    prefix="/api/v1",
    tags=["RAVEN Authentication"],
)

# AI Chat
app.include_router(
    chat_router,
    prefix="/api/v1",
    tags=["AI Chat"],
)

# Memory
app.include_router(
    memory_router,
    prefix="/api/v1",
    tags=["RAVEN Memory"],
)

# Voice
app.include_router(
    voice_router,
    prefix="/api/v1/voice",
    tags=["RAVEN Voice"],
)

# File System
app.include_router(
    filesystem_router,
    prefix="/api/v1",
    tags=["RAVEN File System"],
)

# Security and Approvals
app.include_router(
    approvals_router,
    prefix="/api/v1",
    tags=["RAVEN Security & Approvals"],
)

# ============================================================
# STARTUP EVENT
# ============================================================

@app.on_event("startup")
async def startup_event():
    try:
        # Initialize Memory database
        initialize_database()

        # Initialize Security V2 and Authentication database
        # This also initializes the underlying security database.
        initialize_auth_database()

        logger.info("RAVEN Core started.")
        logger.info("RAVEN Memory database initialized.")
        logger.info("RAVEN Authentication initialized.")
        logger.info("RAVEN Security V2 initialized.")
        logger.info("RAVEN Voice router initialized.")
        logger.info("RAVEN File System router initialized.")
        logger.info("RAVEN Permission Manager initialized.")
        logger.info("RAVEN Audit Log initialized.")

        print("=" * 45)
        print("          RAVEN CORE ONLINE")
        print("=" * 45)
        print("[ONLINE] RAVEN CORE")
        print("[ONLINE] RAVEN OWNER AUTHENTICATION")
        print("[ONLINE] RAVEN MEMORY")
        print("[ONLINE] RAVEN VOICE")
        print("[ONLINE] RAVEN FILE SYSTEM")
        print("[ONLINE] RAVEN SECURITY V2")
        print("[ONLINE] RAVEN PERMISSION MANAGER")
        print("[ONLINE] RAVEN AUDIT LOG")
        print("=" * 45)

    except Exception:
        logger.exception("RAVEN startup initialization failed.")
        raise

# ============================================================
# SHUTDOWN EVENT
# ============================================================

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("RAVEN Core shutting down.")
    print("RAVEN CORE SHUTTING DOWN")

# ============================================================
# HOME
# ============================================================

@app.get("/")
async def home():
    return {
        "name": "RAVEN",
        "module": "RAVEN Core",
        "version": "0.3.0",
        "message": "Always Aware. Always Ready.",
        "status": "online",
        "capabilities": [
            "Owner Authentication",
            "AI Chat",
            "Long-term Memory",
            "Voice Assistant",
            "File System Access",
            "Permission Manager",
            "Audit Log",
        ],
    }

# ============================================================
# CORE HEALTH
# ============================================================

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "RAVEN Core",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

# ============================================================
# PUBLIC SYSTEM STATUS
# ============================================================

@app.get("/api/v1/status")
async def raven_status():
    """
    Public status endpoint.

    Kept public because the RAVEN startup script and
    Flutter desktop dashboard use this endpoint.

    Sensitive internal configuration is not exposed.
    """

    return {
        "system": "RAVEN",
        "core": "online",
        "ai_engine": "hybrid",
        "voice_engine": "kokoro",
        "memory": "online",
        "filesystem": "registered",
        "security": "permission_manager",
        "audit_log": "online",
        "version": "0.3.0",
    }
