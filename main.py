
import os
import uuid
import shutil
import subprocess
from pathlib import Path
from collections import Counter

import cv2
import torch
import imageio_ffmpeg

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from ultralytics import YOLO


# =========================================================
# 1. DIRECTORIES AND CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "v1": MODEL_DIR / "model_v1_yolov8n.pt",
    "v2": MODEL_DIR / "model_v2_yolov8s.pt",
}

MAX_UPLOAD_SIZE = 200 * 1024 * 1024  # 200 MB

DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Loaded models
models = {}


# =========================================================
# 2. FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Video Object Detection API",
    description="AI-powered video object detection using YOLOv8.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Make processed videos accessible to the frontend
app.mount(
    "/outputs",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="outputs",
)


# =========================================================
# 3. LOAD YOLO MODELS
# =========================================================

@app.on_event("startup")
def load_models():

    print("\nLoading YOLO models...")

    for version, model_path in MODEL_PATHS.items():

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        models[version] = YOLO(str(model_path))

        print(f"{version.upper()} loaded successfully.")

    print(f"Device selected: {DEVICE}")
    print("All models loaded successfully.\n")


# =========================================================
# 4. BASIC API ROUTES
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Video Object Detection API is running.",
        "status": "online",
        "available_models": ["v1", "v2"],
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "models_loaded": list(models.keys()),
        "device": str(DEVICE),
    }


@app.get("/models")
def get_models():

    return {
        "models": [
            {
                "id": "v1",
                "name": "YOLOv8 Nano",
                "description": "Lightweight model",
            },
            {
                "id": "v2",
                "name": "YOLOv8 Small",
                "description": "Higher model capacity",
            },
        ]
    }


# =========================================================
# 5. VIDEO OBJECT DETECTION
# =========================================================

@app.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    model_version: str = Form(...),
    confidence: float = Form(0.25),
):

    # -----------------------------------------------------
    # Validate model selection
    # -----------------------------------------------------

    if model_version not in models:
        raise HTTPException(
            status_code=400,
            detail="Invalid model selection. Choose v1 or v2.",
        )

    # -----------------------------------------------------
    # Validate confidence
    # -----------------------------------------------------

    if not 0.10 <= confidence <= 0.90:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.10 and 0.90.",
        )

    # -----------------------------------------------------
    # Validate uploaded file
    # -----------------------------------------------------

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Please select a video file.",
        )

    if Path(file.filename).suffix.lower() != ".mp4":
        raise HTTPException(
            status_code=400,
            detail="Only MP4 videos are supported.",
        )

    # -----------------------------------------------------
    # Generate unique file names
    # -----------------------------------------------------

    job_id = uuid.uuid4().hex

    input_path = UPLOAD_DIR / f"{job_id}_input.mp4"

    # Temporary OpenCV output
    raw_output_path = OUTPUT_DIR / f"{job_id}_raw.mp4"

    # Final browser-compatible output
    output_path = OUTPUT_DIR / f"{job_id}_processed.mp4"

    # -----------------------------------------------------
    # Save uploaded video
    # -----------------------------------------------------

    total_size = 0

    try:

        with open(input_path, "wb") as buffer:

            while True:

                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the 200 MB upload limit.",
                    )

                buffer.write(chunk)

    finally:
        await file.close()

    if total_size == 0:
        input_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="The uploaded video is empty.",
        )

    # -----------------------------------------------------
    # Initialize video processing
    # -----------------------------------------------------

    cap = None
    writer = None

    try:

        model = models[model_version]

        cap = cv2.VideoCapture(str(input_path))

        if not cap.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Could not open the uploaded video.",
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Use fallback FPS if video metadata is invalid
        if not fps or fps <= 0:
            fps = 25.0

        if width <= 0 or height <= 0:
            raise HTTPException(
                status_code=400,
                detail="Invalid video dimensions.",
            )

        # -------------------------------------------------
        # Create temporary output writer
        # -------------------------------------------------

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(raw_output_path),
            fourcc,
            fps,
            (width, height),
        )

        if not writer.isOpened():
            raise HTTPException(
                status_code=500,
                detail="Could not initialize the video writer.",
            )

        # -------------------------------------------------
        # Process video frame by frame
        # -------------------------------------------------

        frame_count = 0
        object_counts = Counter()

        print(f"\nStarting detection: {model_version.upper()}")

        while True:

            success, frame = cap.read()

            if not success:
                break

            # Run YOLO detection
            results = model.predict(
                source=frame,
                conf=confidence,
                device=DEVICE,
                verbose=False,
            )

            result = results[0]

            # Draw bounding boxes and labels
            annotated_frame = result.plot()

            # Write annotated frame
            writer.write(annotated_frame)

            # Count detections by object class
            if result.boxes is not None and len(result.boxes) > 0:

                class_ids = result.boxes.cls.cpu().tolist()

                for class_id in class_ids:

                    class_name = model.names[int(class_id)]

                    object_counts[class_name] += 1

            frame_count += 1

        # Release video resources before conversion
        cap.release()
        cap = None

        writer.release()
        writer = None

        if frame_count == 0:
            raise HTTPException(
                status_code=400,
                detail="No readable frames found in the video.",
            )

        # -------------------------------------------------
        # Convert video to browser-compatible H.264
        # -------------------------------------------------

        print("Converting processed video to H.264...")

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        conversion = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i", str(raw_output_path),
                "-map", "0:v:0",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-an",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # Remove temporary MP4
        raw_output_path.unlink(missing_ok=True)

        # -------------------------------------------------
        # Prepare detection statistics
        # -------------------------------------------------

        total_detections = sum(object_counts.values())

        object_summary = dict(
            object_counts.most_common()
        )

        print("Detection completed successfully.")
        print(f"Frames processed: {frame_count}")
        print(f"Total detections: {total_detections}")
        print(f"Output video: {output_path}\n")

        # -------------------------------------------------
        # Return results to frontend
        # -------------------------------------------------

        return {
            "success": True,
            "job_id": job_id,
            "model_used": (
                "YOLOv8 Nano"
                if model_version == "v1"
                else "YOLOv8 Small"
            ),
            "model_version": model_version,
            "frames_processed": frame_count,
            "total_detections": total_detections,
            "object_summary": object_summary,
            "video_url": f"/outputs/{job_id}_processed.mp4",
            "download_url": f"/download/{job_id}_processed.mp4",
        }

    except HTTPException:
        raise

    except subprocess.CalledProcessError as error:

        print("FFmpeg conversion failed:")
        print(error.stderr)

        raise HTTPException(
            status_code=500,
            detail="Could not convert the processed video to H.264.",
        )

    except Exception as error:

        print(f"Detection error: {error}")

        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed: {str(error)}",
        )

    finally:

        if cap is not None:
            cap.release()

        if writer is not None:
            writer.release()

        # Clean temporary files
        input_path.unlink(missing_ok=True)
        raw_output_path.unlink(missing_ok=True)


# =========================================================
# 6. DOWNLOAD PROCESSED VIDEO
# =========================================================

@app.get("/download/{filename}")
def download_video(filename: str):

    # Prevent directory traversal
    if Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    video_path = OUTPUT_DIR / filename

    if not video_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Processed video not found.",
        )

    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=filename,
    )


# =========================================================
# 7. RUNNING INFORMATION
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
