
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.model import PneumoVisionModel

from PIL import Image, UnidentifiedImageError
from pathlib import Path

from sqlalchemy import create_engine, Column, Integer, String, Float, Text
from sqlalchemy.orm import declarative_base, sessionmaker

import tempfile
import os
import io
import json
from datetime import datetime, timezone


# =====================================
# APPLICATION CONFIGURATION
# =====================================

app = FastAPI(
    title="PneumoVision AI",
    description="Chest X-Ray Pneumonia Research API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================
# DATABASE CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "history.db"

DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


class AnalysisHistory(Base):

    __tablename__ = "analysis_history"

    id = Column(Integer, primary_key=True, index=True)

    filename = Column(String(255), nullable=False)

    prediction = Column(String(50), nullable=False)

    confidence = Column(Float, nullable=False)

    probabilities = Column(Text, nullable=False)

    created_at = Column(String(50), nullable=False)


# Automatically create database and table
Base.metadata.create_all(bind=engine)

print("SQLite database initialized!")
print("Database:", DATABASE_PATH)


# =====================================
# LOAD AI MODEL
# =====================================

ai_model = PneumoVisionModel()

MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_TYPES = [
    "image/jpeg",
    "image/png"
]


# =====================================
# IMAGE VALIDATION
# =====================================

async def save_uploaded_image(file: UploadFile):

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are accepted."
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 10 MB."
        )

    temp_path = None

    try:

        with Image.open(io.BytesIO(content)) as image:
            image.verify()

        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp:

            temp.write(content)
            temp_path = temp.name

        return temp_path

    except (UnidentifiedImageError, OSError):

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )


# =====================================
# SAVE ANALYSIS TO DATABASE
# =====================================

def save_history(filename, result):

    db = SessionLocal()

    try:

        record = AnalysisHistory(
            filename=filename or "unknown.jpg",
            prediction=result["prediction"],
            confidence=result["confidence"],
            probabilities=json.dumps(result["probabilities"]),
            created_at=datetime.now(timezone.utc).isoformat()
        )

        db.add(record)
        db.commit()
        db.refresh(record)

        return record.id

    except Exception:

        db.rollback()
        raise

    finally:

        db.close()


# =====================================
# HOME ROUTE
# =====================================

@app.get("/")
def home():

    return {
        "project": "PneumoVision AI",
        "status": "Running",
        "model": "ResNet18",
        "version": "2.0.0"
    }


# =====================================
# HEALTH CHECK
# =====================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "database": DATABASE_PATH.exists()
    }


# =====================================
# X-RAY PREDICTION API
# =====================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    temp_path = None

    try:

        temp_path = await save_uploaded_image(file)

        result = ai_model.predict(temp_path)

        # Automatically save prediction
        history_id = save_history(
            file.filename,
            result
        )

        return {
            "success": True,
            "history_id": history_id,
            "filename": file.filename,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "notice": "Research prototype only. Not for clinical diagnosis."
        }

    except HTTPException:
        raise

    except Exception as error:

        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check backend logs."
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================
# GRAD-CAM VISUALIZATION API
# =====================================

@app.post("/gradcam")
async def gradcam(file: UploadFile = File(...)):

    temp_path = None

    try:

        temp_path = await save_uploaded_image(file)

        result = ai_model.generate_gradcam(temp_path)

        return {
            "success": True,
            "filename": file.filename,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "heatmap": result["heatmap"],
            "overlay": result["overlay"],
            "notice": "Research visualization only. Not for clinical diagnosis."
        }

    except HTTPException:
        raise

    except Exception as error:

        print("Grad-CAM error:", error)

        raise HTTPException(
            status_code=500,
            detail="Grad-CAM generation failed. Check backend logs."
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================
# GET ANALYSIS HISTORY
# =====================================

@app.get("/history")
def get_history(limit: int = 50):

    if limit < 1 or limit > 200:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 200."
        )

    db = SessionLocal()

    try:

        records = (
            db.query(AnalysisHistory)
            .order_by(AnalysisHistory.id.desc())
            .limit(limit)
            .all()
        )

        history = []

        for record in records:

            history.append({
                "id": record.id,
                "filename": record.filename,
                "prediction": record.prediction,
                "confidence": record.confidence,
                "probabilities": json.loads(record.probabilities),
                "created_at": record.created_at
            })

        return {
            "success": True,
            "total": len(history),
            "history": history
        }

    finally:

        db.close()


# =====================================
# DELETE INDIVIDUAL HISTORY
# =====================================

@app.delete("/history/{history_id}")
def delete_history(history_id: int):

    db = SessionLocal()

    try:

        record = (
            db.query(AnalysisHistory)
            .filter(AnalysisHistory.id == history_id)
            .first()
        )

        if record is None:

            raise HTTPException(
                status_code=404,
                detail="Analysis history not found."
            )

        db.delete(record)
        db.commit()

        return {
            "success": True,
            "message": "Analysis history deleted successfully.",
            "deleted_id": history_id
        }

    finally:

        db.close()


# =====================================
# CLEAR ALL HISTORY
# =====================================

@app.delete("/history")
def clear_history():

    db = SessionLocal()

    try:

        deleted_count = db.query(AnalysisHistory).delete()

        db.commit()

        return {
            "success": True,
            "deleted_count": deleted_count,
            "message": "All analysis history cleared."
        }

    finally:

        db.close()
