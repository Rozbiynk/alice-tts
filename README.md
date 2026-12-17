# alice-tts

Локальный HTTP TTS-сервер на Silero TTS и Piper TTS для озвучки на русском языке (умный дом, Home Assistant, локальные ассистенты).

Встроенная предобработка текста переводит числа и десятичные дроби в слова (`num2words`), транслитерирует латинские слова и IT-термины, разбивает длинные тексты на фрагменты с паузами и отдаёт готовый WAV (`24000 Гц`, 16-bit PCM, моно).

## Поддерживаемые голоса

- **Silero** (`v5_ru.pt` или `v4_ru.pt` в `models/`): `eugene`, `aidar`, `baya`, `kseniya`, `xenia`
- **Piper** (`ru_RU-dmitri-medium.onnx` / `ru_RU-ruslan-medium.onnx` и их `.json`-конфиги в `models/`): `dmitri`, `ruslan`

## Установка и модели

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p models
```

Скачайте нужные веса в каталог `models/`:
- Silero v5: `v5_ru.pt` с [snakers4/silero-models](https://github.com/snakers4/silero-models) (`https://models.silero.ai/models/tts/ru/v5_ru.pt`);
- *(опционально)* голоса Piper (`ru_RU-dmitri-medium.onnx` + `.onnx.json`, `ru_RU-ruslan-medium.onnx` + `.onnx.json`) с Hugging Face (`rhasspy/piper-voices`).

Запуск:

```bash
.venv/bin/python server.py
```

## Переменные окружения

- `TTS_HOST` — адрес прослушивания (по умолчанию `127.0.0.1`)
- `TTS_PORT` — порт (по умолчанию `9932`)
- `TTS_MODELS_DIR` — путь к каталогу с моделями (по умолчанию `./models`)
- `TTS_DEFAULT_VOICE` — голос по умолчанию (по умолчанию `eugene`)
- `TTS_THREADS` — число CPU-потоков PyTorch (по умолчанию `6`)

## HTTP API

- `GET /health` (также `/healthz`, `/voices`) — статус сервера и список доступных голосов.
- `POST /tts` — генерация речи, тело JSON `{"text": "Привет, мир!", "voice": "eugene"}`, ответ `audio/wav`.

Пример проверки:

```bash
curl -s http://127.0.0.1:9932/health
curl -s -X POST http://127.0.0.1:9932/tts \
  -H 'Content-Type: application/json' \
  -d '{"text": "Температура на сервере 42 градуса", "voice": "eugene"}' \
  --output test.wav
```

## Лицензия

MIT
