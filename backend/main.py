
"""FastAPI backend for MSME-RiskX."""

import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import bcrypt
import joblib
import numpy as np
import pandas as pd

from dotenv import load_dotenv
from jose import JWTError, jwt

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    status,
)
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import or_

from backend.database import Base, engine, get_db
from backend import models


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "m3_calibrated_isotonic.pkl"

load_dotenv(PROJECT_ROOT / ".env")

SECRET_KEY = os.getenv("SECRET_KEY")
ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
)

ALGORITHM = "HS256"

if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY is missing from .env.")

model = None
expected_features = None

security = HTTPBearer(auto_error=False)


# --------------------------------------------------
# APPLICATION STARTUP
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, expected_features

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    features = getattr(model, "feature_names_in_", None)

    if features is None:
        raise RuntimeError("Model does not expose feature_names_in_.")

    expected_features = list(features)

    Base.metadata.create_all(bind=engine)

    print("Neon database tables created successfully.")
    print("MSME-RiskX model loaded successfully.")

    yield


app = FastAPI(
    title="MSME-RiskX API",
    description="AI-powered MSME credit risk prediction service.",
    version="2.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# REQUEST SCHEMAS
# --------------------------------------------------

class PredictionRequest(BaseModel):
    records: list[dict[str, float]] = Field(
        min_length=1,
        max_length=5000,
    )


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=100)
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=72)


class LoginRequest(BaseModel):
    email: str
    password: str


# --------------------------------------------------
# AUTHENTICATION HELPERS
# --------------------------------------------------

def hash_password(password: str) -> str:
    hashed = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt(),
    )
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            hashed_password.encode("utf-8"),
        )
    except (ValueError, TypeError):
        return False


def create_access_token(user_id: int) -> str:
    expires = datetime.now(timezone.utc) + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub": str(user_id),
        "exp": expires,
    }

    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    db: Session = Depends(get_db),
):
    """Return authenticated user, or None for public requests."""

    if credentials is None:
        return None

    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )

        user_id = int(payload.get("sub"))

    except (JWTError, ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
        )

    user = db.query(models.User).filter(
        models.User.id == user_id
    ).first()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
        )

    return user


def get_current_user(
    current_user: models.User = Depends(get_optional_user),
):
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Please log in to access this resource.",
        )

    return current_user


def get_admin_user(
    current_user: models.User = Depends(get_current_user),
):
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator access required.",
        )

    return current_user


# --------------------------------------------------
# BASIC API ROUTES
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "project": "MSME-RiskX",
        "message": "Credit Risk API is running.",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_name": "M3 Calibrated Isotonic XGBoost",
    }


@app.get("/model-info")
def model_info():
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    return {
        "model": "M3 Calibrated Isotonic XGBoost",
        "features_required": len(expected_features),
        "feature_names": expected_features,
        "risk_thresholds": {
            "low": "0% to 5%",
            "medium": "Above 5% to 20%",
            "high": "Above 20%",
        },
    }


# --------------------------------------------------
# USER REGISTRATION
# --------------------------------------------------

@app.post("/register", status_code=status.HTTP_201_CREATED)
def register_user(
    request: RegisterRequest,
    db: Session = Depends(get_db),
):
    email = request.email.strip().lower()
    username = request.username.strip()

    if not username or not email:
        raise HTTPException(
            status_code=400,
            detail="Username and email cannot be empty.",
        )

    existing_user = db.query(models.User).filter(
        or_(
            models.User.email == email,
            models.User.username == username,
        )
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=409,
            detail="Username or email already registered.",
        )

    user = models.User(
        username=username,
        email=email,
        hashed_password=hash_password(request.password),
        role="user",
    )

    try:
        db.add(user)
        db.commit()
        db.refresh(user)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Could not create account. Check whether the email or username is already registered.",
        )

    return {
        "success": True,
        "message": "Account created successfully.",
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "role": user.role,
        },
    }


# --------------------------------------------------
# USER LOGIN
# --------------------------------------------------

@app.post("/login")
def login_user(
    request: LoginRequest,
    db: Session = Depends(get_db),
):
    email = request.email.strip().lower()

    user = db.query(models.User).filter(
        models.User.email == email
    ).first()

    if user is None or not verify_password(
        request.password,
        user.hashed_password,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )

    token = create_access_token(user.id)

    return {
        "success": True,
        "message": "Login successful.",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "role": user.role,
        },
    }


# --------------------------------------------------
# CURRENT USER PROFILE
# --------------------------------------------------

@app.get("/users/me")
def get_my_profile(
    current_user: models.User = Depends(get_current_user),
):
    return {
        "id": current_user.id,
        "username": current_user.username,
        "email": current_user.email,
        "role": current_user.role,
        "created_at": current_user.created_at,
    }


# --------------------------------------------------
# PREDICTION VALIDATION
# --------------------------------------------------

def validate_records(records):
    data = pd.DataFrame(records)

    missing = [
        feature
        for feature in expected_features
        if feature not in data.columns
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Required model features are missing.",
                "missing_features": missing,
            },
        )

    X = data[expected_features].copy()

    for column in X.columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    if X.isnull().any().any():
        invalid = X.columns[
            X.isnull().any()
        ].tolist()

        raise HTTPException(
            status_code=422,
            detail={
                "message": "Missing or non-numeric values detected.",
                "affected_features": invalid,
            },
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise HTTPException(
            status_code=422,
            detail="Infinite values detected.",
        )

    return X


def classify_risk(probability):
    if probability <= 0.05:
        return "Low"

    if probability <= 0.20:
        return "Medium"

    return "High"


# --------------------------------------------------
# CREDIT RISK PREDICTION
# --------------------------------------------------

@app.post("/predict")
def predict(
    request: PredictionRequest,
    db: Session = Depends(get_db),
    current_user: Optional[models.User] = Depends(get_optional_user),
):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is unavailable.",
        )

    try:
        X = validate_records(request.records)

        probabilities = model.predict_proba(X)[:, 1]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Model returned non-finite probabilities."
            )

        probabilities = np.clip(
            probabilities,
            0.0,
            1.0,
        )

        predictions = [
            {
                "record_number": index + 1,
                "bankruptcy_probability": float(probability),
                "bankruptcy_probability_percent": float(
                    probability * 100
                ),
                "risk_category": classify_risk(
                    float(probability)
                ),
            }
            for index, probability in enumerate(probabilities)
        ]

        database_records = [
            models.PredictionHistory(
                user_id=current_user.id if current_user else None,
                record_number=item["record_number"],
                bankruptcy_probability=item["bankruptcy_probability"],
                risk_category=item["risk_category"],
            )
            for item in predictions
        ]

        db.add_all(database_records)
        db.commit()

        return {
            "success": True,
            "total_records": len(predictions),
            "model": "M3 Calibrated Isotonic XGBoost",
            "predictions": predictions,
            "saved_for_user": current_user is not None,
        }

    except HTTPException:
        db.rollback()
        raise

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}",
        ) from error


# --------------------------------------------------
# USER: PERSONAL PREDICTION HISTORY
# --------------------------------------------------

@app.get("/users/me/history")
def get_my_prediction_history(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    records = (
        db.query(models.PredictionHistory)
        .filter(
            models.PredictionHistory.user_id == current_user.id
        )
        .order_by(models.PredictionHistory.created_at.desc())
        .all()
    )

    return {
        "total_records": len(records),
        "history": [
            {
                "id": item.id,
                "record_number": item.record_number,
                "bankruptcy_probability": item.bankruptcy_probability,
                "risk_category": item.risk_category,
                "created_at": item.created_at,
            }
            for item in records
        ],
    }


# --------------------------------------------------
# ADMIN: VIEW ALL USERS
# --------------------------------------------------

@app.get("/admin/users")
def get_all_users(
    admin: models.User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    users = db.query(models.User).order_by(
        models.User.created_at.desc()
    ).all()

    return {
        "total_users": len(users),
        "users": [
            {
                "id": user.id,
                "username": user.username,
                "email": user.email,
                "role": user.role,
                "created_at": user.created_at,
            }
            for user in users
        ],
    }


# --------------------------------------------------
# ADMIN: VIEW ALL PREDICTIONS
# --------------------------------------------------

@app.get("/admin/predictions")
def get_all_predictions(
    admin: models.User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    records = (
        db.query(models.PredictionHistory)
        .order_by(models.PredictionHistory.created_at.desc())
        .all()
    )

    return {
        "total_records": len(records),
        "predictions": [
            {
                "id": item.id,
                "user_id": item.user_id,
                "record_number": item.record_number,
                "bankruptcy_probability": item.bankruptcy_probability,
                "risk_category": item.risk_category,
                "created_at": item.created_at,
            }
            for item in records
        ],
    }
