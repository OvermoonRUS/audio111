#!/bin/bash
# setup.sh - Установка AI Voice Cloning системы

echo "Установка AI Voice Cloning System..."
echo "===================================="

# Установка Python зависимостей
echo "1. Установка Python зависимостей..."
pip install -r requirements.txt

# Создание директорий
echo "2. Создание структуры директорий..."
mkdir -p models/uploads
mkdir -p static/audio

# Скачивание моделей (пример для StyleTTS2)
echo "3. Скачивание моделей..."
if [ ! -d "models/styletts2" ]; then
    echo "Скачивание StyleTTS2 моделей..."
    git clone https://github.com/yl4579/StyleTTS2.git models/styletts2_temp
    mv models/styletts2_temp/models/* models/
    rm -rf models/styletts2_temp
fi

# Создание .env файла
echo "4. Настройка конфигурации..."
cat > .env << EOF
# Конфигурация AI Voice Cloning
MODEL_PATH=models/styletts2
UPLOAD_FOLDER=models/uploads
MAX_FILE_SIZE=52428800  # 50MB
ALLOWED_EXTENSIONS=mp3,wav,ogg,m4a

# Настройки генерации
DEFAULT_SAMPLING_RATE=24000
DIFFUSION_STEPS=10
EMBEDDING_SCALE=1.0

# Безопасность
API_KEY=your_secret_key_here
EOF

# Права доступа
chmod 755 models/uploads

echo "5. Запуск сервера..."
echo "Запустите сервер командой: python server.py"
echo "Откройте в браузере: http://localhost:8000"

echo "===================================="
echo "Установка завершена!"