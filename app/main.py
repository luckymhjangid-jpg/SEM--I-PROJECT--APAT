from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import logging
import os
from pathlib import Path
from contextlib import contextmanager, closing
from threading import Lock
from time import monotonic
import hmac
import io
from PIL import Image
from fastapi import Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

import secrets
import smtplib
from typing import Optional

import bcrypt  # For password hashing
from dotenv import load_dotenv  # Loads key-value variables from .env file
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
import mysql.connector  # To connect to MySQL Workbench
from pydantic import BaseModel, Field, EmailStr  # Validates expected JSON inputs

from detection_module import compute_deep_attribution, run_ai_detection, trigger_background_warmup
from ingestion_module import MAX_FILE_SIZE_BYTES, process_ingested_image


# Load .env configuration
load_dotenv()

def signing_key(directory):
    configured = os.getenv("JWT_SECRET_KEY", "").strip()
    if len(configured.encode()) >= 32 and configured != "dev-secret-key-change-this-32-chars":
        return configured
    logging.warning("Using persistent per-account APAT signing key. Configure JWT_SECRET_KEY for shared installations.")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "jwt.key"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w") as out:
            out.write(secrets.token_urlsafe(48))
    key = path.read_text().strip()
    if len(key) < 32:
        raise RuntimeError("Invalid APAT signing key")
    return key


JWT_SECRET_KEY = signing_key(Path(os.getenv("LOCALAPPDATA") or Path.home()) / ".apat")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
if JWT_ALGORITHM not in {"HS256", "HS384", "HS512"}:
    raise RuntimeError("Invalid signing algorithm")
JWT_EXPIRE_HOURS = max(1, int(os.getenv("JWT_EXPIRE_HOURS", "12")))
ACCESS_COOKIE_NAME = "apat_access_token"
APP_DIR = Path(__file__).resolve().parent
MAX_CACHE_IMAGES = 50

security = HTTPBearer(auto_error=False)

MAX_CACHE_BYTES = 128 * 1024 * 1024
CACHE_TTL = 1800
MAX_PIXELS = 30_000_000
SCAN_RAM_CACHE: dict[int, tuple[float, bytes]] = {}
SCAN_PROGRESS: dict[int, dict] = {}
state_lock = Lock()
upload_lock = Lock()
inference_lock = Lock()
reset_codes = {}
rates = {}


def limited(key, limit, seconds=60):
    now = monotonic()
    with state_lock:
        until, count = rates.get(key, (0, 0))
        if until <= now:
            if len(rates) >= 4096:
                for old in [k for k, v in rates.items() if v[0] <= now]:
                    del rates[old]
                if len(rates) >= 4096:
                    return True
            until, count = now + seconds, 0
        if count >= limit:
            return True
        rates[key] = until, count + 1
        return False


class RequestLimits:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        req = Request(scope)
        path = scope["path"].removeprefix(scope.get("root_path", "")).rstrip("/")
        upload = path == "/ingest/file"
        bucket = "scan" if path.startswith("/detect/") else "upload" if upload else "auth"
        host = req.client.host if req.client else "unknown"
        if limited(("ip", host, bucket), 20):
            return await JSONResponse({"detail": "Too many requests"}, 429)(scope, receive, send)
        remaining = MAX_FILE_SIZE_BYTES + 65536 if upload else 16384
        size = req.headers.get("content-length", "0")
        if not size.isdecimal() or len(size) > 16 or int(size) > remaining:
            return await JSONResponse({"detail": "Request too large"}, 413)(scope, receive, send)

        async def bounded_receive():
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413, "Request too large")
            return message

        await self.app(scope, bounded_receive, send)


app = FastAPI(title="A-PAT AI Image Forensics")
app.add_middleware(RequestLimits)
origins = [o.strip() for o in os.getenv("APAT_CORS_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000,http://localhost:5500,http://127.0.0.1:5500,null"
).split(",") if o.strip() and "*" not in o]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    return JSONResponse({"detail": "Invalid request"}, 422)


@app.exception_handler(Exception)
async def internal_error(request, exc):
    return JSONResponse({"detail": "Internal server error"}, 500)


def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER", "root"),
        password=os.environ["DB_PASSWORD"],
        connection_timeout=5,
        database=os.getenv("DB_NAME", "APAT_DB"),
    )


@contextmanager
def database():
    with closing(get_db_connection()) as conn, closing(conn.cursor()) as cursor:
        yield conn, cursor


def cached_image(scan_id, image_bytes=None):
    with state_lock:
        now = monotonic()
        while SCAN_RAM_CACHE:
            oldest = next(iter(SCAN_RAM_CACHE))
            if SCAN_RAM_CACHE[oldest][0] > now:
                break
            del SCAN_RAM_CACHE[oldest]
        previous = SCAN_RAM_CACHE.get(scan_id)
        if image_bytes is not None:
            SCAN_RAM_CACHE.pop(scan_id, None)
            SCAN_RAM_CACHE[scan_id] = now + CACHE_TTL, image_bytes
            while (len(SCAN_RAM_CACHE) > MAX_CACHE_IMAGES or
                   sum(len(data) for _, data in SCAN_RAM_CACHE.values()) > MAX_CACHE_BYTES):
                del SCAN_RAM_CACHE[next(iter(SCAN_RAM_CACHE))]
        return previous[1] if previous else None


# Send the 6-digit password reset code to the user's email
def send_otp_email(receiver_email: str, otp: str):
    sender_email = os.getenv("SENDER_EMAIL")
    app_password = os.getenv("SENDER_APP_PASSWORD")

    if not sender_email or not app_password:
        raise HTTPException(
            status_code=500,
            detail="Email service unavailable.",
        )

    msg = EmailMessage()
    msg["Subject"] = "APAT Password Reset Code"
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg.set_content(f"Your APAT password reset OTP is: {otp}")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as server:
        server.login(sender_email, app_password)
        server.send_message(msg)


# Create a signed JWT login token (defaults to 12 hours, configurable via JWT_EXPIRE_HOURS)
def create_access_token(user_id: int, username: str):
    expire = datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRE_HOURS)
    payload = {
        "sub": str(user_id),  # JWT expects user_id as a string
        "username": username,
        "exp": expire,
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


# Read and verify the JWT from HttpOnly cookie or Bearer Authorization header
def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
):
    # Opaque origins include sandboxed frames. The file frontend uses Bearer only.
    token = None if request.headers.get("origin") == "null" else request.cookies.get(ACCESS_COOKIE_NAME)
    if not token and credentials is not None:
        token = credentials.credentials
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM],
                             options={"require": ["exp", "sub", "username"]})
        if (not isinstance(payload["username"], str) or not isinstance(payload["exp"], int)
                or not 0 < int(payload["sub"]) < 2**63):
            raise ValueError
        return {
            "user_id": int(payload["sub"]),
            "username": payload["username"],
        }
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except (jwt.InvalidTokenError, ValueError, TypeError, OverflowError):
        raise HTTPException(status_code=401, detail="Invalid token")


# JSON request schemas
class RegisterData(BaseModel):
    username: str = Field(max_length=255)
    email: EmailStr
    password: str
    confirm_password: str


class LoginData(BaseModel):
    email: EmailStr
    password: str


class ForgotPasswordData(BaseModel):
    email: EmailStr


class ResetPasswordData(BaseModel):
    email: EmailStr
    code: str = Field(pattern=r"^[0-9]{6}$")
    new_password: str


@app.get("/")
def serve_index():
    return FileResponse(APP_DIR / "test.html", media_type="text/html")


@app.get("/test.html")
def serve_html():
    return FileResponse(APP_DIR / "test.html", media_type="text/html")


@app.get("/test.css")
def serve_css():
    return FileResponse(APP_DIR / "test.css", media_type="text/css")


@app.get("/script.js")
def serve_js():
    return FileResponse(APP_DIR / "script.js", media_type="application/javascript")


@app.get("/api/health")
def home():
    return {"message": "Welcome to APAT!"}


@app.post("/register")
def register(user: RegisterData):
    username = user.username.strip()
    email = user.email.strip()

    if not username or not email or not user.password.strip():
        raise HTTPException(status_code=400, detail="All fields are required")
    if len(user.password.encode("utf-8")) > 72:
        raise HTTPException(status_code=400, detail="Password must be 72 bytes or fewer")
    if user.password != user.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match")

    with database() as (conn, cursor):
        cursor.execute("SELECT ID FROM USERS WHERE EMAIL = %s", (email,))
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="Email already registered")

        cursor.execute("SELECT ID FROM USERS WHERE USERNAME = %s", (username,))
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="Username already taken")

        # Hash password with random bcrypt salt and store as text
        hashed_password = bcrypt.hashpw(
            user.password.encode("utf-8"), bcrypt.gensalt()
        ).decode("utf-8")

        cursor.execute(
            "INSERT INTO USERS (USERNAME, EMAIL, PASSWORD_HASH) VALUES (%s, %s, %s)",
            (username, email, hashed_password),
        )
        conn.commit()
        return {"message": f"Account created successfully for {username}"}


@app.post("/login")
def login(user: LoginData, request: Request, response: Response):
    with database() as (conn, cursor):
        cursor.execute(
            "SELECT ID, USERNAME, PASSWORD_HASH FROM USERS WHERE EMAIL = %s",
            (user.email.strip(),),
        )
        result = cursor.fetchone()

    # Check 72-byte bcrypt limit so long passwords return 401 instead of crashing
    if (
        result
        and len(user.password.encode("utf-8")) <= 72
        and bcrypt.checkpw(user.password.encode("utf-8"), result[2].encode("utf-8"))
    ):
        user_id = result[0]
        user_name = result[1]
        token = create_access_token(user_id, user_name)
        if request.headers.get("origin") != "null":
            response.set_cookie(
                key=ACCESS_COOKIE_NAME,
                value=token,
                httponly=True,
                samesite="lax",
                secure=(request.url.scheme == "https"),
                path="/",
            )
        payload = {
            "message": f"Welcome back {user_name}! Login successful.",
            "auth_mode": "cookie",
        }
        # Preserve Bearer fallback only for direct file:// openings where browsers block cookies
        if request.headers.get("origin") == "null":
            payload["access_token"] = token
            payload["token_type"] = "bearer"
        return payload

    raise HTTPException(status_code=401, detail="Invalid email or password")


@app.post("/logout")
def logout(response: Response):
    response.delete_cookie(key=ACCESS_COOKIE_NAME, path="/", samesite="lax", httponly=True)
    return {"message": "Logged out"}


def code_digest(uid, code):
    return hmac.digest(JWT_SECRET_KEY.encode(), f"reset:{uid}:{code}".encode(), "sha256")


@app.post("/forgot-password")
def forgot_password(user: ForgotPasswordData):
    reply = {"message": "OTP sent to your email"}
    with database() as (_, cursor):
        cursor.execute("SELECT ID FROM USERS WHERE EMAIL = %s", (user.email,))
        row = cursor.fetchone()
        if not row:
            return reply
        uid = row[0]
        cursor.execute("SELECT ID, USERNAME, EMAIL FROM USERS WHERE ID = %s", (uid,))
        address = cursor.fetchone()[2]
    if limited(("reset", uid), 3, 300):
        return reply
    otp = str(100000 + secrets.randbelow(900000))
    digest = code_digest(uid, otp)
    with state_lock:
        now = monotonic()
        for old in [k for k, v in reset_codes.items() if v[1] <= now]:
            del reset_codes[old]
        if len(reset_codes) >= 1024:
            return reply
        reset_codes[uid] = digest, now + 300, 5
    try:
        send_otp_email(address, otp)
    except Exception:
        with state_lock:
            if reset_codes.get(uid, (None,))[0] == digest:
                del reset_codes[uid]
        logging.error("Reset email delivery failed")
    return reply


@app.post("/reset-password")
def reset_password(user: ResetPasswordData):
    if not user.new_password.strip() or len(user.new_password.encode()) > 72:
        raise HTTPException(400, "Invalid new password")
    with database() as (conn, cursor):
        cursor.execute("SELECT ID FROM USERS WHERE EMAIL = %s", (user.email,))
        row = cursor.fetchone()
        uid = row[0] if row else None
        with state_lock:
            entry = reset_codes.pop(uid, None)
            if not entry or entry[1] <= monotonic():
                raise HTTPException(400, "Invalid or expired OTP")
            digest, expiry, attempts = entry
            if not hmac.compare_digest(digest, code_digest(uid, user.code)):
                if attempts > 1:
                    reset_codes[uid] = digest, expiry, attempts - 1
                raise HTTPException(400, "Invalid or expired OTP")
        new_hash = bcrypt.hashpw(user.new_password.encode(), bcrypt.gensalt()).decode()
        cursor.execute(
            "UPDATE USERS SET PASSWORD_HASH = %s, RESET_CODE = NULL, RESET_EXPIRES_AT = NULL WHERE EMAIL = %s",
            (new_hash, user.email),
        )
        conn.commit()
        return {"message": "Password reset successful"}


@app.get("/profile")
def get_profile(current_user: dict = Depends(get_current_user)):
    with database() as (conn, cursor):
        cursor.execute(
            "SELECT ID, USERNAME, EMAIL FROM USERS WHERE ID = %s",
            (current_user["user_id"],),
        )
        result = cursor.fetchone()
        if not result:
            raise HTTPException(status_code=404, detail="User not found")

        return {
            "id": result[0],
            "username": result[1],
            "email": result[2],
        }


@app.post("/ingest/file")
def ingest_file(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    user_id = int(current_user["user_id"])

    # Read at most 10 MB + 1 byte so oversized files are rejected safely
    with upload_lock:
        try:
            image_bytes = file.file.read(MAX_FILE_SIZE_BYTES + 1)
        finally:
            file.file.close()
        return store_upload(image_bytes, file, current_user, user_id)


def store_upload(image_bytes, file, current_user, user_id):
    if not 0 < len(image_bytes) <= MAX_FILE_SIZE_BYTES:
        raise HTTPException(400, "Image must be nonempty and at most 10 MB")
    try:
        with Image.open(io.BytesIO(image_bytes), formats=["JPEG", "PNG", "WEBP"]) as img:
            if img.width * img.height > MAX_PIXELS or max(img.size) > 16384:
                raise HTTPException(400, "Image dimensions exceed limits")
            if img.get_format_mimetype() != file.content_type:
                raise HTTPException(400, "Image type mismatch")
            img.load()
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Invalid image") from None
    metadata = process_ingested_image(
        image_bytes=image_bytes,
        content_type=file.content_type or "",
        filename=file.filename or "",
    )

    with database() as (conn, cursor):
        cursor.execute(
            "SELECT SCAN_ID FROM SCANS WHERE USER_ID = %s AND SHA256_HASH = %s",
            (user_id, metadata["sha256_hash"]),
        )
        existing_scan = cursor.fetchone()

        if existing_scan:
            existing_scan_id = existing_scan[0]
            already_in_ram = cached_image(existing_scan_id, image_bytes) is not None
            trigger_background_warmup()
            return {
                "message": "Image already uploaded" if already_in_ram else "Image verified, hashed, and ingested successfully.",
                "scan_id": existing_scan_id,
                "ingested_by": current_user["username"],
                "metadata": metadata,
            }

        cursor.execute(
            """
            INSERT INTO SCANS (USER_ID, SHA256_HASH, FILENAME, IMAGE_FORMAT, DIMENSIONS, FILE_SIZE_KB)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                user_id,
                metadata["sha256_hash"],
                metadata["filename"],
                metadata["format"],
                metadata["dimensions"],
                metadata["size_kb"],
            ),
        )
        conn.commit()
        scan_id = cursor.lastrowid
        cached_image(scan_id, image_bytes)
        trigger_background_warmup()

        return {
            "message": "Image verified, hashed, and ingested successfully.",
            "scan_id": scan_id,
            "ingested_by": current_user["username"],
            "metadata": metadata,
        }


def require_owner(scan_id, current_user):
    if not 0 < scan_id < 2**63:
        raise HTTPException(404, "Scan not found")
    with database() as (_, cursor):
        cursor.execute(
            "SELECT SCAN_ID FROM SCANS WHERE SCAN_ID = %s AND USER_ID = %s",
            (scan_id, current_user["user_id"]),
        )
        if not cursor.fetchone():
            raise HTTPException(404, "Scan not found")


@app.get("/detect/{scan_id}/status")
def get_detect_status(scan_id: int, current_user: dict = Depends(get_current_user)):
    with state_lock:
        info = SCAN_PROGRESS.get(scan_id)
    if not info:
        require_owner(scan_id, current_user)
        return {"active": False, "step": 0, "title": "", "detail": ""}
    if info["user_id"] != current_user["user_id"]:
        raise HTTPException(404, "Scan not found")
    return {k: v for k, v in info.items() if k != "user_id"}


def run_scan(scan_id, current_user, operation, title, detail, **options):
    require_owner(scan_id, current_user)
    image_bytes = cached_image(scan_id)
    if not image_bytes:
        raise HTTPException(400, "Image bytes are no longer in RAM. Please re-upload the image to run detection.")

    def progress(step, title, detail):
        return dict(user_id=current_user["user_id"], active=True, step=step, title=title, detail=detail)

    def on_progress(step, title, detail):
        with state_lock:
            SCAN_PROGRESS[scan_id] = progress(step, title, detail)

    with state_lock:
        if scan_id in SCAN_PROGRESS:
            raise HTTPException(409, "Scan already running")
        if len(SCAN_PROGRESS) >= 2:
            raise HTTPException(429, "Scan capacity reached")
        SCAN_PROGRESS[scan_id] = progress(1, title, detail)
    try:
        # Keep the full API operation together. A concurrent cache fill can
        # otherwise enter attribution while still holding the detector semaphore.
        with inference_lock:
            result = operation(image_bytes, progress_cb=on_progress, **options)
        return {"scan_id": scan_id, **result}
    except Exception:
        logging.error("Scan failed for ID %s", scan_id)
        raise HTTPException(500, "Scan failed") from None
    finally:
        with state_lock:
            SCAN_PROGRESS.pop(scan_id, None)


@app.post("/detect/{scan_id}")
def detect_image(
    scan_id: int,
    include_attribution: bool = False,
    current_user: dict = Depends(get_current_user),
):
    return run_scan(scan_id, current_user, run_ai_detection,
                    "Starting Forensic Pipeline", "Preparing RAM buffer...",
                    include_attribution=include_attribution)


@app.post("/detect/{scan_id}/attribution")
def detect_attribution(
    scan_id: int,
    ensemble_ai_likelihood: Optional[float] = Query(None, ge=0, le=1, allow_inf_nan=False),
    current_user: dict = Depends(get_current_user),
):
    return run_scan(scan_id, current_user, compute_deep_attribution,
                    "Running Deep Attribution", "Preparing 3x3 SwinV2 occlusion analysis...",
                    ensemble_ai_likelihood=ensemble_ai_likelihood)
