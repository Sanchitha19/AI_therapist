# Empathize — AI Emotion-Aware Therapy Assistant

A real-time emotion-aware therapy assistant that uses a **CNN trained on FER-2013** for facial emotion recognition via **OpenCV**, integrated with **LLM APIs** to generate context-aware, empathetic therapeutic responses based on detected emotions.

---

##  Features

- **Real-Time Emotion Detection** — Detects 7 emotions live via webcam using a trained CNN model
- **LLM-Powered Responses** — Connects to OpenAI GPT, HuggingFace DialoGPT, or a local LLM (Ollama) to generate context-aware therapeutic replies
- **Conversation History** — Maintains session-level dialogue context for coherent multi-turn responses
- **Auto-Respond Mode** — Automatically triggers AI responses based on detected emotional state
- **Simulated Fallback** — Works offline with built-in emotion-specific response templates when no API key is provided
- **FPS Tracking** — Live performance monitoring on the video stream
- **Screenshot Capture** — Save snapshots of the session at any time
- **Speech Recognition** — Voice input support via `SpeechRecognition` and `PyAudio`

---

##  Detectable Emotions

`Angry` · `Disgust` · `Fear` · `Happy` · `Sad` · `Surprise` · `Neutral`

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Face Detection | OpenCV (Haar Cascade) |
| Emotion Model | CNN — TensorFlow / Keras |
| Training Dataset | FER-2013 |
| LLM Integration | OpenAI GPT-3.5, HuggingFace DialoGPT, Local LLM (Ollama) |
| Speech Input | SpeechRecognition + PyAudio |
| Visualization | Matplotlib |
| ML Utilities | scikit-learn |

---

##  Project Structure

```
Solace/
│
├── realtime_emotion_detection.py   # Main app — webcam loop, emotion detection, LLM responses
├── train_emotion_model.py          # CNN training pipeline on FER-2013
├── quick_test.py                   # Quick model verification test
├── utils.py                        # Helper utilities
├── setup.py                        # Auto-setup script
├── requirements.txt                # Python dependencies
│
├── models/                         # Saved trained model (auto-created)
│   ├── emotion_model.h5
│   ├── emotion_model.json
│   └── training_history.png
│
├── data/
│   └── FER-2013/                   # Training dataset (download separately)
│       ├── train/
│       └── test/
│
└── screenshots/                    # Saved session screenshots (auto-created)
```

---

##  Prerequisites

- Python 3.8+
- Webcam
- (Optional) OpenAI API key or local LLM (Ollama)

---

##  Installation & Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GIT_URL>
cd Solace
```

### 2. Run Auto-Setup

```bash
python setup.py
```

This will install all dependencies and create the required directories (`models/`, `data/`, `screenshots/`).

### 3. Or Install Manually

```bash
pip install -r requirements.txt
```

---

##  Train the Model

Download the **FER-2013** dataset and place it in `data/FER-2013/` with the following structure:

```
data/FER-2013/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   └── neutral/
```

Then train:

```bash
python train_emotion_model.py
```

The trained model is saved to `models/emotion_model.h5`. Training plots are saved to `models/training_history.png`.

### CNN Architecture

- 4 Convolutional blocks (32 → 64 → 128 → 256 filters)
- Batch Normalization + MaxPooling + Dropout at each block
- Dense layers: 512 → 256 → 7 (softmax)
- Optimizer: Adam | Loss: Categorical Crossentropy
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

---

## Run the App

```bash
python realtime_emotion_detection.py
```

### Keyboard Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `c` | Start / Stop conversation |
| `t` | Type a message |
| `s` | Save screenshot |
| `a` | Toggle auto-respond mode |

---

##  LLM API Configuration

The app supports three API backends:

```python
detector.setup_api_client(api_type='openai', api_key='YOUR_API_KEY')
# or
detector.setup_api_client(api_type='huggingface', api_key='YOUR_HF_TOKEN')
# or
detector.setup_api_client(api_type='local_llm')  # Ollama at localhost:5001
```

If no API key is provided, the app uses built-in emotion-specific simulated responses automatically.

---

## Quick Test

Verify the trained model works before running the full app:

```bash
python quick_test.py
```

---

## 👤 Author

Developed and maintained by **Sanchitha**
