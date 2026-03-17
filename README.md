# 🎭 Face Condition Analyzer (Flutter + ML Kit)

A high-performance, real-time **face condition detection app** built using **Flutter** and **Google ML Kit**. This application leverages on-device machine learning to analyze facial expressions and dynamically adapt to environmental factors for maximum accuracy.

---

## 📱 Features

* 🎥 **Real-time Face Detection:** High-frequency processing of camera streams using the `camera` package.
* 🧠 **Emotion Analysis Engine:** Classifies facial states with confidence scoring:
    * 😊 **Happy**
    * 😴 **Tired**
    * 😰 **Stressed**
    * 😢 **Sad**
* ⚡ **Frame Stabilization:** Custom logic to prevent "flickering" results by requiring a state to persist across multiple frames (e.g., 5 frames for Neutral, 2 for Happy).
* 💡 **Environmental Intelligence:**
    * **Lighting Detection:** Categorizes environment as **Dim** (< 24%), **Balanced**, or **Bright** (> 82%).
    * **Auto-Exposure:** Dynamically adjusts camera exposure offsets ($\pm 0.7$) based on real-time pixel brightness analysis.
* 📊 **Live Feedback UI:** Instant visual overlays showing current condition, lighting status, and prediction confidence.

---

## 🛠️ Tech Stack

* **Framework:** [Flutter](https://flutter.dev/)
* **Language:** [Dart](https://dart.dev/)
* **ML Engine:** [Google ML Kit (Face Detection)](https://developers.google.com/ml-kit/vision/face-detection)
* **Hardware Interface:** [Camera Plugin](https://pub.dev/packages/camera)

---

## 🧠 How It Works

### 1. Camera Stream & Image Processing
The app captures images using `startImageStream`. It handles platform-specific formats (**NV21** for Android and **BGRA8888** for iOS) and converts them into `InputImage` objects for ML Kit.

### 2. Stabilization & Accuracy
To ensure a smooth user experience, the app uses a **Candidate Frame Logic**:
- It tracks "Candidate Emotions."
- A state switch only occurs if the new emotion is detected consistently for a defined number of frames.

### 3. Adaptive Exposure Logic
The app estimates brightness by sampling pixel data from the image planes. It then maps the environment to a target exposure offset:
- **Dim:** +0.7 Offset
- **Bright:** -0.7 Offset
- **Balanced:** 0.0 Offset
