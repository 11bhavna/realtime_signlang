# SignSense — Real-Time Sign Language Detection

A full-stack AI computer vision system for real-time sign language detection using **Capsule Networks with Dynamic Routing** (Sabour et al., 2017).

## Architecture

- **Frontend**: React.js web app with live webcam interface, prediction display, confidence indicator, and history panel
- **Backend**: FastAPI server with REST APIs for video frame prediction, session management, and prediction logging
- **AI Model**: Capsule Network with Dynamic Routing — convolution layer → primary capsules → sign capsules
- **Storage**: JSON file-based storage using Pydantic schemas (no external database required)

## Project Structure

```
signsense/
├── backend/
│   ├── main.py                    # FastAPI application entry point
│   ├── routes/
│   │   ├── predict_routes.py      # Prediction API endpoints
│   │   └── history_routes.py      # History, user, session endpoints
│   ├── ai_model/
│   │   ├── capsule_network.py     # CapsNet architecture (Conv → PrimaryCaps → SignCaps)
│   │   ├── dynamic_routing.py     # Dynamic routing algorithm + squash function
│   │   └── model_loader.py        # Model loading, inference, prediction smoothing
│   ├── preprocessing/
│   │   ├── frame_processing.py    # Frame decode, resize, normalize pipeline
│   │   └── hand_detection.py      # OpenCV hand segmentation
│   ├── models/
│   │   ├── user_schema.py         # User & Session Pydantic schemas
│   │   └── prediction_schema.py   # Prediction Pydantic schemas
│   ├── storage/
│   │   ├── users.json
│   │   ├── predictions.json
│   │   └── sessions.json
│   └── utils/
│       └── file_storage.py        # JSON file-based CRUD operations
├── model_training/
│   ├── train_capsnet.py           # Training script
│   ├── dataset_loader.py          # PyTorch dataset loader
│   ├── data_augmentation.py       # Augmentation (rotation, scale, flip, brightness)
│   ├── evaluate_model.py          # Evaluation with per-class metrics
│   └── generate_dataset.py        # Synthetic dataset generator
├── realtime_detection/
│   └── webcam_inference.py        # Standalone webcam detection script
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Main React app
│   │   ├── App.css                # Styles
│   │   ├── index.js               # Entry point
│   │   ├── components/
│   │   │   ├── WebcamCapture.jsx  # Live webcam component
│   │   │   ├── PredictionDisplay.jsx  # Prediction + confidence display
│   │   │   └── PredictionHistory.jsx  # History panel
│   │   └── services/
│   │       └── api.js             # API service layer
│   ├── public/
│   │   └── index.html
│   └── package.json
├── dataset/
│   ├── train/                     # Training images (class subdirectories)
│   └── test/                      # Test images (class subdirectories)
├── requirements.txt
└── README.md
```

## Setup Instructions

### Prerequisites

- Python 3.9+
- Node.js 16+
- pip
- npm

### 1. Install Python Dependencies

```bash
cd signsense
pip install -r requirements.txt
```

### 2. Generate Simulated Dataset (Optional)

To generate a synthetic dataset for testing/demo purposes:

```bash
python model_training/generate_dataset.py
```

This creates 100 training + 20 test images per class (29 ASL classes: A-Z, space, delete, nothing).

### 3. Train the Model (Optional)

```bash
python model_training/train_capsnet.py --epochs 50 --batch-size 32
```

The trained model will be saved to `model_training/capsnet_sign_language.pth`.

### 4. Evaluate the Model (Optional)

```bash
python model_training/evaluate_model.py
```

### 5. Start the Backend Server

```bash
cd signsense
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

API docs will be available at http://localhost:8000/docs

### 6. Start the Frontend

```bash
cd signsense/frontend
npm install
npm start
```

The app will open at http://localhost:3000

### 7. Standalone Webcam Detection (No Web UI)

```bash
python realtime_detection/webcam_inference.py
```

Press `q` to quit, `r` to reset the prediction smoother.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict/` | Predict sign from base64 frame |
| POST | `/api/predict/reset-smoother` | Reset prediction smoother |
| GET | `/api/predict/health` | Model health check |
| GET | `/api/history` | Get prediction history |
| DELETE | `/api/history` | Clear history |
| GET | `/api/stats` | Get statistics |
| POST | `/api/users` | Create user |
| POST | `/api/sessions` | Create session |
| GET | `/api/health` | API health check |

## Model Architecture

The Capsule Network follows the architecture from Sabour et al., 2017:

1. **Convolution Layer**: 256 filters, 9×9 kernel → ReLU
2. **Primary Capsules**: 32 capsule types, 8D vectors
3. **Sign Capsules**: 29 capsules (one per ASL class), 16D vectors
4. **Dynamic Routing**: 3 iterations of routing-by-agreement
5. **Reconstruction Decoder**: 3 fully-connected layers

**Loss**: Margin Loss + 0.0005 × Reconstruction Loss

## Dataset Structure

```
dataset/
├── train/
│   ├── A/
│   │   ├── A_0001.png
│   │   └── ...
│   ├── B/
│   └── ...
└── test/
    ├── A/
    └── ...
```

Images: 64×64 grayscale. Classes: A-Z, space, delete, nothing (29 total).

## Notes

- The project runs entirely locally — no external database required.
- All data is stored in JSON files under `backend/storage/`.
- The model starts with random weights if no trained model file is found (for demo purposes).
- For production use, train the model on a real sign language dataset (e.g., ASL Alphabet from Kaggle).
