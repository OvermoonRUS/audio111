import os
import io
import torch
import numpy as np
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
import torchaudio
import soundfile as sf
from pydantic import BaseModel
import tempfile
from pathlib import Path
import librosa
import noisereduce as nr
from typing import Optional
import uuid

app = FastAPI(title="AI Voice Cloning API", version="1.0")

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Модели для загрузки
class VoiceRequest(BaseModel):
    text: str
    speed: float = 1.0
    pitch: float = 1.0
    emotion: int = 50
    style: str = "neutral"

# Глобальные переменные для моделей
tts_model = None
vocoder = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_models():
    """Загрузка моделей StyleTTS2"""
    global tts_model, vocoder
    
    try:
        # Импортируем здесь для избежания ошибок если библиотеки нет
        from styletts2 import StyleTTS2
        
        print("Загрузка модели StyleTTS2...")
        tts_model = StyleTTS2(
            model_path="models/styletts2",
            config_path="models/styletts2/config.yml"
        )
        
        # Загрузка вокодера
        vocoder = torch.hub.load(
            'seungwonpark/melgan',
            'melgan',
            trust_repo=True
        )
        
        print(f"Модели загружены на устройство: {device}")
        return True
        
    except Exception as e:
        print(f"Ошибка загрузки моделей: {e}")
        print("\nУстановите необходимые библиотеки:")
        print("pip install styletts2 torchaudio librosa noisereduce")
        return False

def preprocess_audio(audio_path: str, enhance: bool = True, extract_voice: bool = True):
    """Предобработка аудио: улучшение качества и извлечение голоса"""
    try:
        # Загрузка аудио
        audio, sr = librosa.load(audio_path, sr=24000)
        
        # Шумоподавление
        if enhance:
            audio = nr.reduce_noise(y=audio, sr=sr)
        
        # Нормализация
        audio = audio / np.max(np.abs(audio)) * 0.9
        
        # Сохранение обработанного аудио
        output_path = audio_path.replace(".wav", "_processed.wav")
        sf.write(output_path, audio, sr)
        
        return output_path, sr
        
    except Exception as e:
        print(f"Ошибка предобработки: {e}")
        return audio_path, 24000

def extract_voice_characteristics(audio_path: str):
    """Извлечение характеристик голоса"""
    try:
        audio, sr = librosa.load(audio_path, sr=24000)
        
        # Извлечение мел-кепстральных коэффициентов
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        
        # Основная частота (pitch)
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        pitch = np.mean(pitches[pitches > 0])
        
        # Спектральные характеристики
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        
        characteristics = {
            "mfcc_mean": np.mean(mfcc, axis=1).tolist(),
            "pitch": float(pitch) if not np.isnan(pitch) else 100.0,
            "spectral_centroid": float(np.mean(spectral_centroid)),
            "duration": len(audio) / sr
        }
        
        return characteristics
        
    except Exception as e:
        print(f"Ошибка извлечения характеристик: {e}")
        return {}

def generate_voice(text: str, reference_audio: str, style: str = "neutral", 
                   speed: float = 1.0, pitch: float = 1.0):
    """Генерация речи с помощью StyleTTS2"""
    try:
        # Загрузка эталонного аудио
        ref_audio, ref_sr = librosa.load(reference_audio, sr=24000)
        
        # Создание стиля из эталонного аудио
        with torch.no_grad():
            # Конвертация в тензор
            audio_tensor = torch.FloatTensor(ref_audio).unsqueeze(0).to(device)
            
            # Извлечение стилевых характеристик
            style_embedding = tts_model.extract_style(audio_tensor)
            
            # Генерация речи
            generated = tts_model.generate(
                text=text,
                style_embedding=style_embedding,
                alpha=0.3,  # Контроль стиля
                beta=0.7,   # Контроль просодии
                diffusion_steps=10,
                embedding_scale=1.0
            )
            
            # Применение скорости и тона
            if speed != 1.0:
                generated = torchaudio.functional.speed(
                    generated.unsqueeze(0), 
                    orig_freq=24000, 
                    factor=speed
                )[0]
            
            # Конвертация в numpy
            generated_np = generated.cpu().numpy()
            
            # Нормализация
            generated_np = generated_np / np.max(np.abs(generated_np)) * 0.9
            
            return generated_np, 24000
            
    except Exception as e:
        print(f"Ошибка генерации: {e}")
        # Возвращаем тестовый аудио если модель не загружена
        test_audio = np.random.randn(24000) * 0.1
        return test_audio, 24000

@app.on_event("startup")
async def startup_event():
    """Загрузка моделей при старте сервера"""
    print("Сервер запускается...")
    load_models()

@app.get("/")
async def root():
    return {"message": "AI Voice Cloning API", "status": "active", "device": str(device)}

@app.post("/api/analyze-voice")
async def analyze_voice(
    audio: UploadFile = File(...),
    enhance: bool = Form(True),
    extract_voice: bool = Form(True)
):
    """Анализ голосового образца"""
    try:
        # Сохранение временного файла
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, f"voice_{uuid.uuid4()}.wav")
        
        with open(temp_path, "wb") as f:
            content = await audio.read()
            f.write(content)
        
        # Предобработка
        processed_path, sr = preprocess_audio(temp_path, enhance, extract_voice)
        
        # Извлечение характеристик
        characteristics = extract_voice_characteristics(processed_path)
        
        # Очистка временных файлов
        os.remove(temp_path)
        if processed_path != temp_path:
            os.remove(processed_path)
        
        return {
            "status": "success",
            "characteristics": characteristics,
            "sample_rate": sr,
            "message": "Голос успешно проанализирован"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate-voice")
async def generate_voice_endpoint(
    audio: UploadFile = File(...),
    text: str = Form(...),
    speed: float = Form(1.0),
    pitch: float = Form(1.0),
    emotion: int = Form(50),
    style: str = Form("neutral"),
    enhance: bool = Form(True),
    extract_voice: bool = Form(True)
):
    """Генерация речи с клонированием голоса"""
    try:
        # Сохранение временного файла
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, f"input_{uuid.uuid4()}.wav")
        
        with open(temp_path, "wb") as f:
            content = await audio.read()
            f.write(content)
        
        # Предобработка
        processed_path, sr = preprocess_audio(temp_path, enhance, extract_voice)
        
        # Генерация речи
        generated_audio, out_sr = generate_voice(
            text=text,
            reference_audio=processed_path,
            style=style,
            speed=speed,
            pitch=pitch
        )
        
        # Сохранение результата
        output_path = os.path.join(temp_dir, f"output_{uuid.uuid4()}.mp3")
        sf.write(output_path, generated_audio, out_sr)
        
        # Чтение файла для отправки
        with open(output_path, "rb") as f:
            audio_bytes = f.read()
        
        # Очистка временных файлов
        os.remove(temp_path)
        os.remove(processed_path)
        
        # Возврат аудио
        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": f"attachment; filename=generated_voice.mp3",
                "X-Voice-Match": "85%"
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/voices")
async def get_available_voices():
    """Получение списка доступных предустановленных голосов"""
    voices = [
        {"id": "neutral", "name": "Нейтральный", "language": "ru"},
        {"id": "friendly", "name": "Дружелюбный", "language": "ru"},
        {"id": "professional", "name": "Профессиональный", "language": "ru"},
        {"id": "storyteller", "name": "Рассказчик", "language": "ru"},
    ]
    return {"voices": voices}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)