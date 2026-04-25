from fastapi import FastAPI, File, UploadFile
import whisper
import tempfile
import logging

app = FastAPI()
model = whisper.load_model("base")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.post("/transcribe/")
async def transcribe_audio(file: UploadFile = File(...)):
    #save the uploaded file to a temporary location
    with tempfile.NamedTemporaryFile(delete=False) as temp_audio:
        temp_audio.write(await file.read())
        temp_audio_path = temp_audio.name

    logger.info(f"Received file: {file.filename}, saved to: {temp_audio_path}")

    #Run the whisper model on the temporary audio file
    result = model.transcribe(temp_audio_path)

    logger.info(f"Transcription result: {result['text']}")

    return {"transcription": result["text"]}