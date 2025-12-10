from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import soundfile as sf
import io
import os
import uuid
from datetime import datetime, timedelta
import asyncio
from pathlib import Path

from helper import load_text_to_speech, load_voice_style, Style

app = FastAPI(
    title="TTS API",
    description="Text-to-Speech API using ONNX Runtime",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
tts_engine = None
voice_styles = {}
OUTPUT_DIR = "outputs"
CLEANUP_INTERVAL = 3600  # 1 hour

# Create output directory
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

class TTSRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize", min_length=1, max_length=5000)
    voice_style: str = Field(default="M1", description="Voice style to use (M1, F1, etc.)")
    speed: float = Field(default=1.05, ge=0.5, le=2.0, description="Speech speed (0.5-2.0)")
    total_step: int = Field(default=5, ge=1, le=20, description="Number of denoising steps (1-20)")
    silence_duration: float = Field(default=0.3, ge=0.0, le=2.0, description="Silence between chunks")
    save_file: bool = Field(default=False, description="Whether to save the file on server (default: False)")

class HealthResponse(BaseModel):
    status: str
    available_voices: list[str]

@app.on_event("startup")
async def startup_event():
    """Initialize TTS engine and load voice styles on startup"""
    global tts_engine, voice_styles
    
    print("Loading TTS engine...")
    onnx_dir = os.getenv("ONNX_DIR", "assets/onnx")
    use_gpu = os.getenv("USE_GPU", "false").lower() == "true"
    
    try:
        tts_engine = load_text_to_speech(onnx_dir, use_gpu)
        print("TTS engine loaded successfully")
    except Exception as e:
        print(f"Error loading TTS engine: {e}")
        raise
    
    # Load available voice styles
    voice_styles_dir = os.getenv("VOICE_STYLES_DIR", "assets/voice_styles")
    print(f"Loading voice styles from {voice_styles_dir}...")
    
    try:
        for voice_file in Path(voice_styles_dir).glob("*.json"):
            voice_name = voice_file.stem
            style = load_voice_style([str(voice_file)], verbose=False)
            voice_styles[voice_name] = style
            print(f"Loaded voice style: {voice_name}")
    except Exception as e:
        print(f"Error loading voice styles: {e}")
        raise
    
    if not voice_styles:
        print("Warning: No voice styles loaded!")
    
    # Start cleanup task
    asyncio.create_task(cleanup_old_files())

async def cleanup_old_files():
    """Periodically cleanup old audio files"""
    while True:
        try:
            await asyncio.sleep(CLEANUP_INTERVAL)
            now = datetime.now()
            for file_path in Path(OUTPUT_DIR).glob("*.wav"):
                # Remove files older than 1 hour
                file_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                if now - file_time > timedelta(hours=1):
                    file_path.unlink()
                    print(f"Cleaned up old file: {file_path}")
        except Exception as e:
            print(f"Error in cleanup task: {e}")

@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "available_voices": list(voice_styles.keys())
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy" if tts_engine is not None else "unhealthy",
        "available_voices": list(voice_styles.keys())
    }

@app.post("/synthesize")
async def synthesize_speech(request: TTSRequest):
    """
    Synthesize speech from text and return audio file directly
    
    - **text**: Text to convert to speech
    - **voice_style**: Voice style to use (default: M1)
    - **speed**: Speech speed multiplier (default: 1.05)
    - **total_step**: Number of denoising steps for quality (default: 5)
    - **silence_duration**: Silence between text chunks in seconds (default: 0.3)
    - **save_file**: Whether to save the file on server (default: False)
    
    Returns the audio file directly as a WAV file
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS engine not initialized")
    
    if request.voice_style not in voice_styles:
        raise HTTPException(
            status_code=400,
            detail=f"Voice style '{request.voice_style}' not found. Available: {list(voice_styles.keys())}"
        )
    
    try:
        # Get the voice style
        style = voice_styles[request.voice_style]
        
        # Generate speech
        wav, duration = tts_engine(
            request.text,
            style,
            request.total_step,
            request.speed,
            request.silence_duration
        )
        
        # Trim to actual duration
        sample_rate = tts_engine.sample_rate
        trimmed_wav = wav[0, : int(sample_rate * duration[0].item())]
        
        # Option 1: Stream directly from memory (default, faster)
        if not request.save_file:
            # Create in-memory bytes buffer
            buffer = io.BytesIO()
            sf.write(buffer, trimmed_wav, sample_rate, format='WAV')
            buffer.seek(0)
            
            # Generate filename for download
            filename = f"tts_{uuid.uuid4().hex[:8]}.wav"
            
            return StreamingResponse(
                buffer,
                media_type="audio/wav",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "X-Duration": str(float(duration[0])),
                    "X-Voice-Style": request.voice_style
                }
            )
        
        # Option 2: Save to disk and serve file
        else:
            file_id = str(uuid.uuid4())
            output_filename = f"{file_id}.wav"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            sf.write(output_path, trimmed_wav, sample_rate)
            
            return FileResponse(
                output_path,
                media_type="audio/wav",
                filename=output_filename,
                headers={
                    "X-Duration": str(float(duration[0])),
                    "X-Voice-Style": request.voice_style
                }
            )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Synthesis error: {str(e)}")

@app.get("/voices")
async def list_voices():
    """List all available voice styles"""
    return {
        "voices": list(voice_styles.keys()),
        "count": len(voice_styles)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8030)