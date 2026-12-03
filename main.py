"""
Vehicle inspection API (single file, FastAPI + SQLModel)

Run:  uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
First admin (locally, never over HTTP):  python main.py create-admin

Access model
  - Form submitters have NO accounts. They can only WRITE, and every submission is
    assigned to an admin through `admin_id`.
  - Admins log in with password + a 6-digit code sent to their email (2 steps).
  - An admin can only READ the inspections assigned to their own admin_id.

Endpoints
  POST /api/vehicle-inspections          PUBLIC  write only (body includes admin_id)
  POST /upload-video                     PUBLIC  mp4 or mov (iPhone), size limited
  POST /api/auth/login                   PUBLIC  step 1: email + password -> code emailed
  POST /api/auth/verify                  PUBLIC  step 2: email + code -> 1-hour bearer token
  POST /api/auth/logout                  ADMIN
  GET  /api/auth/me                      ADMIN
  GET  /api/vehicle-inspections          ADMIN   own records only
  GET  /api/vehicle-inspections/{id}     ADMIN   own records only
  POST /create_admin                     ADMIN   add another admin
  POST /update_password                  ADMIN   change YOUR password
"""
import hashlib
import hmac
import json
import logging
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Annotated, Dict, List, Literal, Optional, Tuple

import boto3
from dotenv import load_dotenv
from fastapi import (BackgroundTasks, Depends, FastAPI, File, HTTPException, Query,
                     Request, UploadFile)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import StringConstraints, field_validator
from sqlalchemy import JSON, Column, Text
from sqlmodel import Field, Session, SQLModel, create_engine, func, select
from starlette.exceptions import HTTPException as StarletteHTTPException

load_dotenv()
logger = logging.getLogger("uvicorn.error")

# ---------------- config ----------------
DB_PATH = os.getenv("DB_PATH", "inspections.db")
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DB_PATH}"
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = "postgresql://" + DATABASE_URL[len("postgres://"):]

TOKEN_TTL = timedelta(hours=1)
OTP_TTL = timedelta(minutes=10)
OTP_MAX_ATTEMPTS = 5
# TEMPORARY switch: set REQUIRE_EMAIL_CODE=0 in .env to let admins sign in with email + password only.
# Default is on (2-step login). Leave it on in production.
REQUIRE_EMAIL_CODE = os.getenv("REQUIRE_EMAIL_CODE", "1") != "0"
MAX_FAILED_LOGINS = 5          # per email + IP
LOCKOUT_SECONDS = 15 * 60
MAX_VIDEO_BYTES = 100 * 1024 * 1024

# comma separated list, e.g. "http://203.0.113.10,https://form.example.com". Empty = no cross-origin access.
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]

RESEND_API_KEY = os.getenv("RESEND_API_KEY")
MAIL_FROM = os.getenv("MAIL_FROM")                  # e.g. "Lyn-Edge <noreply@yourdomain.com>" (domain verified in Resend)
DEV_PRINT_OTP = os.getenv("DEV_PRINT_OTP") == "1"   # local testing only: logs codes when Resend is not set

R2_ACCOUNT_ID = os.getenv("R2_ACCOUNT_ID")
R2_ACCESS_KEY_ID = os.getenv("R2_ACCESS_KEY_ID")
R2_SECRET_ACCESS_KEY = os.getenv("R2_SECRET_ACCESS_KEY")
R2_BUCKET_NAME = os.getenv("R2_BUCKET_NAME")
R2_PUBLIC_URL = os.getenv("R2_PUBLIC_URL")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    pool_pre_ping=True,
)

PNG_PREFIX = "data:image/png;base64,"
IsoDate = Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]
OptionalIsoDate = Annotated[str, StringConstraints(pattern=r"^(\d{4}-\d{2}-\d{2})?$")]
VehicleStatus = Literal[
    "Fit for use",
    "Fit after minor repairs",
    "Do not use until safety defects are corrected",
]


def now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------- database tables ----------------
class Admin(SQLModel, table=True):
    __tablename__ = "admins"

    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(index=True, unique=True, max_length=254)
    password_hash: str
    token: Optional[str] = Field(default=None, index=True)   # sha256 of the current session token
    token_expires_at: Optional[str] = None
    otp_hash: Optional[str] = None                           # hash of the pending email code
    otp_expires_at: Optional[str] = None
    otp_attempts: int = 0
    created_at: str = Field(default_factory=lambda: now().isoformat())


class CarFormData(SQLModel, table=True):
    __tablename__ = "car_form_data"

    id: Optional[int] = Field(default=None, primary_key=True)
    admin_id: Optional[int] = Field(default=None, foreign_key="admins.id", index=True)  # owner of this record

    territory_name: str
    inspection_date: str
    field_supervisor_name: str
    vehicle_user_driver: str
    vehicle_registration_no: str
    vehicle_make_model: str
    odometer_km: int

    items: List[dict] = Field(sa_column=Column(JSON, nullable=False))
    good_count: int
    needs_attention_count: int

    corrective_actions: Optional[List[dict]] = Field(default_factory=list, sa_column=Column(JSON))
    overall_vehicle_status: str
    driver_acknowledgement_name: str
    driver_acknowledgement_signature: str = Field(sa_column=Column(Text, nullable=False))
    supervisor_final_comments: Optional[str] = None
    supervisor_final_signature: str = Field(sa_column=Column(Text, nullable=False))
    overall_remarks: Optional[str] = None
    video_url: Optional[str] = None
    submitted_at: Optional[str] = None
    created_at: str


def create_db_and_tables():
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


@asynccontextmanager
async def lifespan(_: FastAPI):
    create_db_and_tables()
    yield


# Swagger docs are off unless ENABLE_DOCS=1 is set in .env (protect /docs with a password in nginx)
_docs_on = os.getenv("ENABLE_DOCS") == "1"
app = FastAPI(
    title="Vehicle Inspection API",
    lifespan=lifespan,
    docs_url="/docs" if _docs_on else None,
    redoc_url=None,
    openapi_url="/openapi.json" if _docs_on else None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
bearer = HTTPBearer(auto_error=False)


# ---------------- request schemas ----------------
class Item(SQLModel):
    id: str = Field(max_length=10)
    section: str = Field(max_length=5)
    section_title: str = Field(max_length=200)
    item: str = Field(max_length=500)
    status: Literal["Good", "Needs Attention"]
    remarks: str = Field(default="", max_length=2000)


class Summary(SQLModel):
    good: int
    needs_attention: int


class CorrectiveAction(SQLModel):
    defect: str = Field(default="", max_length=1000)
    priority: Literal["", "Urgent", "Normal"] = ""
    action_owner: str = Field(default="", max_length=200)
    target_date: OptionalIsoDate = ""
    completed_verified_by: str = Field(default="", max_length=300)


class InspectionCreate(SQLModel):
    admin_id: int = Field(ge=1)                          # which admin this inspection is assigned to
    territory_name: str = Field(min_length=1, max_length=200)
    inspection_date: IsoDate
    field_supervisor_name: str = Field(min_length=1, max_length=200)
    vehicle_user_driver: str = Field(min_length=1, max_length=200)
    vehicle_registration_no: str = Field(min_length=1, max_length=50)
    vehicle_make_model: str = Field(min_length=1, max_length=200)
    odometer_km: int = Field(ge=0, le=10_000_000)
    items: List[Item] = Field(min_length=1, max_length=200)
    summary: Optional[Summary] = None
    corrective_actions: List[CorrectiveAction] = Field(default_factory=list, max_length=100)
    overall_vehicle_status: VehicleStatus
    driver_acknowledgement_name: str = Field(min_length=1, max_length=200)
    driver_acknowledgement_signature: str = Field(max_length=700_000)
    supervisor_final_comments: str = Field(default="", max_length=5000)
    supervisor_final_signature: str = Field(max_length=700_000)
    overall_remarks: str = Field(default="", max_length=5000)
    submitted_at: Optional[str] = Field(default=None, max_length=40)
    video_url: Optional[str] = Field(default=None, max_length=500)

    @field_validator("driver_acknowledgement_signature", "supervisor_final_signature")
    @classmethod
    def must_be_png(cls, v: str) -> str:
        if not v.startswith(PNG_PREFIX) or len(v) <= len(PNG_PREFIX):
            raise ValueError("must be a PNG data URL")
        return v

    @field_validator("video_url")
    @classmethod
    def video_url_is_ours(cls, v: Optional[str]) -> Optional[str]:
        # only accept links that point at our own storage, so the admin table never links to arbitrary sites
        if v and not (R2_PUBLIC_URL and v.startswith(R2_PUBLIC_URL.rstrip("/") + "/")):
            raise ValueError("invalid video_url")
        return v or None


class LoginRequest(SQLModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class VerifyRequest(SQLModel):
    email: str = Field(min_length=3, max_length=254)
    code: Annotated[str, StringConstraints(pattern=r"^\d{6}$")]   # exactly 6 digits


class CreateAdminRequest(SQLModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=256)


class UpdatePasswordRequest(SQLModel):
    current_password: str = Field(min_length=1, max_length=256)
    updated_password: str = Field(min_length=8, max_length=256)


# ---------------- errors ----------------
@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException):
    return JSONResponse(
        {"detail": exc.detail, "message": exc.detail},
        status_code=exc.status_code,
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    problems = [
        {"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
        for e in exc.errors()
    ]
    message = "; ".join(f'{p["field"]}: {p["message"]}' for p in problems[:5])
    return JSONResponse({"detail": problems, "message": message or "Invalid request"}, status_code=422)


# ---------------- passwords & tokens ----------------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${h.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        h = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(h.hex(), hash_hex)
    except Exception:
        return False


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


_DUMMY_HASH = hash_password("dummy-password-for-timing")


def find_admin(session: Session, email: str) -> Optional[Admin]:
    return session.exec(select(Admin).where(func.lower(Admin.email) == email.strip().lower())).first()


# ---------------- login throttling (in-memory: run uvicorn with --workers 1) ----------------
_failed: Dict[Tuple[str, str], Tuple[int, float]] = {}


def _throttle_key(email: str, request: Request) -> Tuple[str, str]:
    ip = request.client.host if request.client else "unknown"
    return (email.strip().lower(), ip)


def _check_locked(key: Tuple[str, str]):
    count, first = _failed.get(key, (0, 0.0))
    if count >= MAX_FAILED_LOGINS:
        remaining = int(first + LOCKOUT_SECONDS - time.time())
        if remaining > 0:
            raise HTTPException(
                429, "Too many failed attempts. Try again later.", headers={"Retry-After": str(remaining)}
            )
        _failed.pop(key, None)


def _record_failure(key: Tuple[str, str]):
    count, first = _failed.get(key, (0, time.time()))
    _failed[key] = (count + 1, first if count else time.time())


# ---------------- email codes ----------------
def _otp_digest(admin_id: int, code: str) -> str:
    return hash_token(f"{admin_id}:{code}")


def send_otp_email(to: str, code: str):
    if not (RESEND_API_KEY and MAIL_FROM):
        if DEV_PRINT_OTP:
            logger.warning("DEV ONLY - login code for %s: %s", to, code)
        else:
            logger.error("RESEND_API_KEY / MAIL_FROM not set; cannot send login code to %s", to)
        return
    minutes = int(OTP_TTL.total_seconds() // 60)
    payload = {
        "from": MAIL_FROM,
        "to": [to],
        "subject": "Your Lyn-Edge admin login code",
        "text": (
            f"Your verification code is {code}\n\n"
            f"It expires in {minutes} minutes. "
            "If you did not try to sign in, ignore this email and change your password."
        ),
    }
    req = urllib.request.Request(
        "https://api.resend.com/emails",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {RESEND_API_KEY}",
            "Content-Type": "application/json",
            "User-Agent": "lynedge-api/1.0",   # Resend's edge rejects the default Python user agent
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except urllib.error.HTTPError as e:
        logger.error("Resend rejected the email (%s): %s", e.code, e.read().decode(errors="replace")[:300])
    except Exception:
        logger.exception("Failed to send login code email")


# ---------------- auth ----------------
def require_admin(
    session: SessionDep,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> Admin:
    if creds is None:
        raise HTTPException(401, "Missing token", headers={"WWW-Authenticate": "Bearer"})
    admin = session.exec(select(Admin).where(Admin.token == hash_token(creds.credentials))).first()
    if admin is None:
        raise HTTPException(401, "Invalid token", headers={"WWW-Authenticate": "Bearer"})
    if not admin.token_expires_at or datetime.fromisoformat(admin.token_expires_at) < now():
        raise HTTPException(401, "Token expired", headers={"WWW-Authenticate": "Bearer"})
    return admin


AdminDep = Annotated[Admin, Depends(require_admin)]


def issue_token(admin: Admin, session: Session) -> dict:
    token = secrets.token_urlsafe(32)
    expires = now() + TOKEN_TTL
    admin.token = hash_token(token)
    admin.token_expires_at = expires.isoformat()
    admin.otp_hash = admin.otp_expires_at = None
    admin.otp_attempts = 0
    session.add(admin)
    session.commit()
    return {
        "token": token,
        "token_type": "bearer",
        "expires_at": expires.isoformat(),
        "expires_in": int(TOKEN_TTL.total_seconds()),
        "admin": {"id": admin.id, "email": admin.email},
    }


@app.post("/api/auth/login")
def login(body: LoginRequest, request: Request, session: SessionDep, background: BackgroundTasks):
    """Step 1: check the password, then email a 6-digit code. No token is issued here."""
    key = _throttle_key(body.email, request)
    _check_locked(key)

    admin = find_admin(session, body.email)
    password_ok = verify_password(body.password, admin.password_hash if admin else _DUMMY_HASH)
    if admin is None or not password_ok:
        _record_failure(key)
        raise HTTPException(401, "Invalid email or password")

    if not REQUIRE_EMAIL_CODE:                  # TEMPORARY: password-only login (no email code)
        _failed.pop(key, None)
        return issue_token(admin, session)

    code = f"{secrets.randbelow(10**6):06d}"
    admin.otp_hash = _otp_digest(admin.id, code)
    admin.otp_expires_at = (now() + OTP_TTL).isoformat()
    admin.otp_attempts = 0
    session.add(admin)
    session.commit()
    background.add_task(send_otp_email, admin.email, code)
    return {"message": "Verification code sent to your email", "expires_in": int(OTP_TTL.total_seconds())}


@app.post("/api/auth/verify")
def verify_login(body: VerifyRequest, request: Request, session: SessionDep):
    """Step 2: exchange the emailed code for a 1-hour bearer token."""
    key = _throttle_key(body.email, request)
    _check_locked(key)

    admin = find_admin(session, body.email)
    if (
        admin is None
        or not admin.otp_hash
        or not admin.otp_expires_at
        or datetime.fromisoformat(admin.otp_expires_at) < now()
    ):
        _record_failure(key)
        raise HTTPException(401, "Invalid or expired code. Sign in again.")

    if admin.otp_attempts >= OTP_MAX_ATTEMPTS:
        admin.otp_hash = admin.otp_expires_at = None
        session.add(admin)
        session.commit()
        raise HTTPException(401, "Too many wrong codes. Sign in again.")

    admin.otp_attempts += 1
    if not hmac.compare_digest(admin.otp_hash, _otp_digest(admin.id, body.code)):
        session.add(admin)
        session.commit()
        _record_failure(key)
        raise HTTPException(401, "Incorrect code")

    _failed.pop(key, None)
    admin.otp_hash = admin.otp_expires_at = None       # a code works once
    admin.otp_attempts = 0
    token = secrets.token_urlsafe(32)
    expires = now() + TOKEN_TTL
    admin.token = hash_token(token)
    admin.token_expires_at = expires.isoformat()
    session.add(admin)
    session.commit()
    return {
        "token": token,
        "token_type": "bearer",
        "expires_at": expires.isoformat(),
        "expires_in": int(TOKEN_TTL.total_seconds()),
        "admin": {"id": admin.id, "email": admin.email},
    }


@app.post("/api/auth/logout")
def logout(admin: AdminDep, session: SessionDep):
    admin.token = None
    admin.token_expires_at = None
    session.add(admin)
    session.commit()
    return {"message": "Logged out"}


@app.get("/api/auth/me")
def me(admin: AdminDep):
    return {"id": admin.id, "email": admin.email, "token_expires_at": admin.token_expires_at}


# ---------------- admin management (ADMIN only) ----------------
@app.post("/create_admin", status_code=201)
def create_admin(body: CreateAdminRequest, _admin: AdminDep, session: SessionDep):
    email = body.email.strip().lower()
    if "@" not in email or " " in email:
        raise HTTPException(422, "Invalid email address")
    if find_admin(session, email):
        raise HTTPException(409, "An admin with this email already exists")
    new = Admin(email=email, password_hash=hash_password(body.password))
    session.add(new)
    session.commit()
    session.refresh(new)
    return {"id": new.id, "email": new.email, "message": "Admin created"}


@app.post("/update_password")
def update_admin_password(body: UpdatePasswordRequest, admin: AdminDep, session: SessionDep):
    if not verify_password(body.current_password, admin.password_hash):
        raise HTTPException(403, "Current password is incorrect")
    admin.password_hash = hash_password(body.updated_password)
    admin.token = None
    admin.token_expires_at = None
    session.add(admin)
    session.commit()
    return {"message": "Password updated. Please log in again."}


# ---------------- inspections ----------------
@app.post("/api/vehicle-inspections", status_code=201)  # PUBLIC: write only
@app.post("/api/vehicle-inspections/", status_code=201, include_in_schema=False)
def create_inspection(data: InspectionCreate, session: SessionDep):
    if session.get(Admin, data.admin_id) is None:
        raise HTTPException(422, "admin_id: unknown admin")
    good = sum(1 for i in data.items if i.status == "Good")
    fields = data.model_dump(exclude={"summary"})
    fields["overall_remarks"] = data.overall_remarks or data.supervisor_final_comments
    row = CarFormData(
        **fields,
        good_count=good,
        needs_attention_count=len(data.items) - good,
        created_at=now().isoformat(),
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return {"id": row.id, "message": "Inspection submitted"}


@app.get("/api/vehicle-inspections")  # ADMIN: own records only
@app.get("/api/vehicle-inspections/", include_in_schema=False)
def list_inspections(
    admin: AdminDep,
    session: SessionDep,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    mine = CarFormData.admin_id == admin.id
    rows = session.exec(
        select(CarFormData).where(mine).order_by(CarFormData.id.desc()).offset(offset).limit(limit)
    ).all()
    total = session.exec(select(func.count()).select_from(CarFormData).where(mine)).one()
    return {"total": total, "results": rows}


@app.get("/api/vehicle-inspections/{inspection_id}")  # ADMIN: own records only
def get_inspection(inspection_id: int, admin: AdminDep, session: SessionDep):
    row = session.get(CarFormData, inspection_id)
    if not row or row.admin_id != admin.id:
        raise HTTPException(404, "Not found")
    return row


# ---------------- FILE UPLOAD ----------------
r2 = (
    boto3.client(
        "s3",
        endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        region_name="auto",
    )
    if R2_ACCOUNT_ID and R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY
    else None
)


@app.post("/upload-video")  # PUBLIC (form submitters have no accounts) - strictly validated
def upload_video(file: UploadFile = File(...)):
    if r2 is None or not R2_BUCKET_NAME or not R2_PUBLIC_URL:
        raise HTTPException(503, "Video storage is not configured.")
    # iPhones record .mov (video/quicktime); some browsers send it as octet-stream, so fall back to the extension
    name = (file.filename or "").lower()
    if file.content_type == "video/mp4" or (file.content_type == "application/octet-stream" and name.endswith(".mp4")):
        ext, ctype = ".mp4", "video/mp4"
    elif file.content_type == "video/quicktime" or (file.content_type == "application/octet-stream" and name.endswith(".mov")):
        ext, ctype = ".mov", "video/quicktime"
    else:
        raise HTTPException(400, "Only MP4 or MOV (iPhone) videos are allowed.")

    # size limit
    file.file.seek(0, os.SEEK_END)
    size = file.file.tell()
    file.file.seek(0)
    if size == 0 or size > MAX_VIDEO_BYTES:
        raise HTTPException(413, f"Video must be between 1 byte and {MAX_VIDEO_BYTES // (1024 * 1024)} MB.")
    # the content type header is client-controlled, so also check the real file signature
    box = file.file.read(12)[4:8]
    file.file.seek(0)
    if box != b"ftyp" and not (ext == ".mov" and box in (b"moov", b"mdat", b"wide", b"free")):
        raise HTTPException(400, "File is not a valid MP4/MOV video.")

    video_id = f"{uuid.uuid4()}{ext}"
    try:
        r2.upload_fileobj(file.file, R2_BUCKET_NAME, video_id, ExtraArgs={"ContentType": ctype})
        return {
            "message": "Video uploaded successfully",
            "video_id": video_id,
            "video_url": f"{R2_PUBLIC_URL.rstrip('/')}/{video_id}",
        }
    except Exception as e:
        logger.exception("R2 upload failed")
        raise HTTPException(500, "Failed to upload video.") from e
    finally:
        file.file.close()


# ---------------- CLI: python main.py create-admin ----------------
if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "create-admin":
        import getpass

        email = input("Admin email: ").strip().lower()
        if "@" not in email or " " in email:
            sys.exit("Invalid email address.")
        pw = getpass.getpass("Password (min 8 chars): ")
        if len(pw) < 8:
            sys.exit("Password must be at least 8 characters.")
        if pw != getpass.getpass("Confirm password: "):
            sys.exit("Passwords do not match.")
        create_db_and_tables()
        with Session(engine) as s:
            if find_admin(s, email):
                sys.exit("An admin with that email already exists.")
            new_admin = Admin(email=email, password_hash=hash_password(pw))
            s.add(new_admin)
            s.commit()
            s.refresh(new_admin)
            print(f"Admin {email} created (admin_id = {new_admin.id}) in {DATABASE_URL.split('@')[-1]}.")
    else:
        print("Usage: python main.py create-admin     (run the API with: uvicorn main:app)")