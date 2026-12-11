# 🫁 PneumoVision AI

### Intelligent Chest X-Ray Analysis Using Deep Learning

**PneumoVision AI** is an AI-powered chest X-ray analysis research prototype that explores deep learning techniques to classify chest X-ray images into NORMAL and PNEUMONIA categories.

Built using ResNet18, PyTorch, FastAPI and Next.js, the project combines image classification with Explainable AI techniques such as Grad-CAM.

---

## 📸 Project Screenshots

### 1. Main Dashboard & Prediction Result

![PneumoVision Dashboard](screenshots/dashboard.png.png)

### 2. Explainable AI – Grad-CAM Visualization

![Grad-CAM Visualization](screenshots/gradcam-visualization.png.png)

### 3. Explainable AI Information

![Explainable AI](screenshots/explainable-ai.png.png)

---

## ✨ Key Features

- Chest X-ray image classification
- ResNet18-based deep learning model
- Transfer learning architecture
- Prediction confidence and class probabilities
- Explainable AI using Grad-CAM
- Original X-ray, heatmap and overlay visualization
- Analysis history management using SQLite
- Interactive web dashboard
- REST API using FastAPI
- Responsive Next.js frontend

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Model Architecture | ResNet18 |
| Image Processing | Pillow |
| Machine Learning | Scikit-learn |
| Backend | FastAPI |
| Frontend | Next.js, TypeScript |
| Database | SQLite |
| Explainable AI | Grad-CAM |

---

## 🧠 AI Architecture

**Model:** ResNet18 – Transfer Learning

**Classification Categories:**
1. NORMAL
2. PNEUMONIA

The model processes chest X-ray images and produces class probabilities for the two categories.

### Explainable AI – Grad-CAM

Grad-CAM generates a heatmap highlighting image regions associated with the model's activation during prediction.

It provides a visual way to explore the model's behaviour, but does not establish the presence of pneumonia or identify confirmed medical findings.

---

## ⚙️ How It Works

1. Upload a chest X-ray image.
2. The image is preprocessed.
3. ResNet18 processes the image.
4. The model generates classification probabilities.
5. The dashboard displays the prediction.
6. Grad-CAM generates a heatmap and overlay visualization.

---

## 📁 Project Structure

```text
PneumoVision-AI/
│
├── backend/
│   ├── main.py
│   ├── model.py
│   ├── prepare_data.py
│   ├── train.py
│   └── verify_env.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   └── app/
│   │       ├── history/
│   │       ├── page.tsx
│   │       ├── layout.tsx
│   │       └── globals.css
│   └── package.json
│
├── models/
│   └── best_model.pth
│
├── screenshots/
│   ├── dashboard.png.png
│   ├── gradcam-visualization.png.png
│   └── explainable-ai.png.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Aayush-not/pneumovision-ai.git
cd pneumovision-ai
```

### 2. Backend Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install backend dependencies:

```bash
pip install -r requirements.txt
pip install torch torchvision
```

Start the backend:

```bash
python -m uvicorn backend.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

API Documentation:

`http://127.0.0.1:8000/docs`

### 3. Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the application:

`http://localhost:3000`

---

## 📊 Project Status

**Research Prototype – Core Features Implemented**

The project includes image classification, prediction visualization, Grad-CAM explainability and analysis history.

Further model evaluation, testing and deployment improvements remain ongoing.

---

## ⚠️ Disclaimer

PneumoVision AI is developed strictly for educational and research purposes.

It is not a clinically validated diagnostic system and must not be used for medical decisions, patient diagnosis or treatment.

Prediction confidence does not represent diagnostic accuracy. Grad-CAM visualizations are model-activation explanations and should not be interpreted as confirmed signs of infection.

---

## 👨‍💻 Developer

**Aayush Sharma**

Biomedical Engineering | AI & Medical Technology

**Project:** My First Independent Project

**GitHub:** [Aayush-not](https://github.com/Aayush-not)

---

⭐ If you find this project interesting, consider giving the repository a star!