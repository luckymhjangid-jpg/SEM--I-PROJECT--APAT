from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import os
import random
import smtplib

import bcrypt  # For password hashing
from dotenv import load_dotenv  # Loads key-value variables from .env file
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
import mysql.connector  # To connect to MySQL Workbench
from pydantic import BaseModel, EmailStr  # Validates expected JSON inputs

from detection_module import run_ai_detection, trigger_background_warmup
from ingestion_module import MAX_FILE_SIZE_BYTES, process_ingested_image


# Load .env configuration
load_dotenv()

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-secret-key-change-this-32-chars")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
MAX_CACHE_IMAGES = 50

security = HTTPBearer()

# Stores uploaded image bytes strictly in RAM (never saved to hard drive)
SCAN_RAM_CACHE: dict[int, bytes] = {}
SCAN_PROGRESS: dict[int, dict] = {}

app = FastAPI(title="A-PAT AI Image Forensics")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", "root"),
        database=os.getenv("DB_NAME", "APAT_DB"),
    )


def save_image_in_ram(scan_id: int, image_bytes: bytes):
    """Save image bytes in RAM and remove the oldest one if cache is full."""
    if scan_id in SCAN_RAM_CACHE:
        del SCAN_RAM_CACHE[scan_id]
    SCAN_RAM_CACHE[scan_id] = image_bytes
    if len(SCAN_RAM_CACHE) > MAX_CACHE_IMAGES:
        oldest_scan_id = next(iter(SCAN_RAM_CACHE))
        del SCAN_RAM_CACHE[oldest_scan_id]


# Send the 6-digit password reset code to the user's email
def send_otp_email(receiver_email: str, otp: str):
    sender_email = os.getenv("SENDER_EMAIL")
    app_password = os.getenv("SENDER_APP_PASSWORD")

    if not sender_email or not app_password:
        raise HTTPException(
            status_code=500,
            detail="Email service is not set in .env (SENDER_EMAIL / SENDER_APP_PASSWORD).",
        )

    msg = EmailMessage()
    msg["Subject"] = "APAT Password Reset Code"
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg.set_content(f"Your APAT password reset OTP is: {otp}")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender_email, app_password)
        server.send_message(msg)


# Create a signed JWT login token valid for 30 days
def create_access_token(user_id: int, username: str):
    expire = datetime.now(timezone.utc) + timedelta(days=30)
    payload = {
        "sub": str(user_id),  # JWT expects user_id as a string
        "username": username,
        "exp": expire,
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


# Read and verify the Bearer JWT token from request headers
def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return {
            "user_id": int(payload["sub"]),
            "username": payload["username"],
        }
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


# JSON request schemas
class RegisterData(BaseModel):
    username: str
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
    code: str
    new_password: str


@app.get("/")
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

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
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
    finally:
        cursor.close()
        conn.close()


@app.post("/login")
def login(user: LoginData):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT ID, USERNAME, PASSWORD_HASH FROM USERS WHERE EMAIL = %s",
            (user.email.strip(),),
        )
        result = cursor.fetchone()
    finally:
        cursor.close()
        conn.close()

    # Check 72-byte bcrypt limit so long passwords return 401 instead of crashing
    if (
        result
        and len(user.password.encode("utf-8")) <= 72
        and bcrypt.checkpw(user.password.encode("utf-8"), result[2].encode("utf-8"))
    ):
        user_id = result[0]
        user_name = result[1]
        token = create_access_token(user_id, user_name)
        return {
            "message": f"Welcome back {user_name}! Login successful.",
            "access_token": token,
            "token_type": "bearer",
        }

    raise HTTPException(status_code=401, detail="Invalid email or password")


@app.post("/forgot-password")
def forgot_password(user: ForgotPasswordData):
    email = user.email.strip()
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT ID FROM USERS WHERE EMAIL = %s", (email,))
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail="Email not found")

        otp = str(random.randint(100000, 999999))
        expires_at = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=5)

        cursor.execute(
            "UPDATE USERS SET RESET_CODE = %s, RESET_EXPIRES_AT = %s WHERE EMAIL = %s",
            (otp, expires_at, email),
        )
        conn.commit()

        send_otp_email(email, otp)
        return {"message": "OTP sent to your email"}
    finally:
        cursor.close()
        conn.close()


@app.post("/reset-password")
def reset_password(user: ResetPasswordData):
    email = user.email.strip()
    if not user.new_password.strip():
        raise HTTPException(status_code=400, detail="New password is required")
    if len(user.new_password.encode("utf-8")) > 72:
        raise HTTPException(status_code=400, detail="Password must be 72 bytes or fewer")

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT RESET_CODE, RESET_EXPIRES_AT FROM USERS WHERE EMAIL = %s",
            (email,),
        )
        result = cursor.fetchone()
        if result is None:
            raise HTTPException(status_code=404, detail="Email not found")

        if result[0] is None or result[0] != user.code.strip():
            raise HTTPException(status_code=400, detail="Invalid OTP")

        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        if result[1] is None or now_utc > result[1]:
            cursor.execute(
                "UPDATE USERS SET RESET_CODE = NULL, RESET_EXPIRES_AT = NULL WHERE EMAIL = %s",
                (email,),
            )
            conn.commit()
            raise HTTPException(status_code=400, detail="OTP has expired. Please request a new one.")

        new_hash = bcrypt.hashpw(
            user.new_password.encode("utf-8"), bcrypt.gensalt()
        ).decode("utf-8")

        cursor.execute(
            "UPDATE USERS SET PASSWORD_HASH = %s, RESET_CODE = NULL, RESET_EXPIRES_AT = NULL WHERE EMAIL = %s",
            (new_hash, email),
        )
        conn.commit()
        return {"message": "Password reset successful"}
    finally:
        cursor.close()
        conn.close()


@app.get("/profile")
def get_profile(current_user: dict = Depends(get_current_user)):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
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
    finally:
        cursor.close()
        conn.close()


@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    user_id = int(current_user["user_id"])

    # Read at most 10 MB + 1 byte so oversized files are rejected safely
    image_bytes = await file.read(MAX_FILE_SIZE_BYTES + 1)
    metadata = process_ingested_image(
        image_bytes=image_bytes,
        content_type=file.content_type or "",
        filename=file.filename or "",
    )

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT SCAN_ID FROM SCANS WHERE USER_ID = %s AND SHA256_HASH = %s",
            (user_id, metadata["sha256_hash"]),
        )
        existing_scan = cursor.fetchone()

        if existing_scan:
            existing_scan_id = existing_scan[0]
            already_in_ram = existing_scan_id in SCAN_RAM_CACHE
            save_image_in_ram(existing_scan_id, image_bytes)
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
        save_image_in_ram(scan_id, image_bytes)
        trigger_background_warmup()

        return {
            "message": "Image verified, hashed, and ingested successfully.",
            "scan_id": scan_id,
            "ingested_by": current_user["username"],
            "metadata": metadata,
        }
    finally:
        cursor.close()
        conn.close()


@app.get("/detect/{scan_id}/status")
def get_detect_status(scan_id: int, current_user: dict = Depends(get_current_user)):
    info = SCAN_PROGRESS.get(scan_id)
    if not info:
        return {"active": False, "step": 0, "title": "", "detail": ""}
    if info.get("user_id") != int(current_user["user_id"]):
        raise HTTPException(status_code=403, detail="Access denied")
    return {
        "active": bool(info.get("active", True)),
        "step": int(info.get("step", 1)),
        "title": info.get("title", ""),
        "detail": info.get("detail", ""),
    }


@app.post("/detect/{scan_id}")
def detect_image(scan_id: int, current_user: dict = Depends(get_current_user)):
    user_id = int(current_user["user_id"])
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT SCAN_ID FROM SCANS WHERE SCAN_ID = %s AND USER_ID = %s",
            (scan_id, user_id),
        )
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail="Scan not found")
    finally:
        cursor.close()
        conn.close()

    image_bytes = SCAN_RAM_CACHE.get(scan_id)
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Image bytes are no longer in RAM. Please re-upload the image to run detection.",
        )

    SCAN_PROGRESS[scan_id] = {
        "user_id": user_id,
        "active": True,
        "step": 1,
        "title": "Starting Forensic Pipeline",
        "detail": "Preparing RAM buffer...",
    }

    def on_progress(step: int, title: str, detail: str):
        SCAN_PROGRESS[scan_id] = {
            "user_id": user_id,
            "active": True,
            "step": step,
            "title": title,
            "detail": detail,
        }

    try:
        result = run_ai_detection(image_bytes, progress_cb=on_progress)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI detection failed: {type(exc).__name__}: {exc}")
    finally:
        SCAN_PROGRESS.pop(scan_id, None)
    return {
        "scan_id": scan_id,
        **result,
    }