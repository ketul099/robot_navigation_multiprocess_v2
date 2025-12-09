# 🤖 Autonomous Multi-Camera AI Navigation Robot  
**Raspberry Pi 5 · TensorFlow Lite · 3 Cameras · Offline Voice Commands · UART Motor Control**

This repository contains the full implementation of a real-time autonomous robot navigation system built on **Raspberry Pi 5**, combining:

- **3-camera vision** (front, left, right)  
- **TensorFlow Lite direction classification**  
- **Offline voice recognition (Vosk)**  
- **UART communication with Tiva microcontroller**  
- **Graph-based navigation for room/door pathfinding**  
- **Multi-processing architecture for multi-core performance**

The system is designed for **indoor corridor navigation**, **door/room targeting**, and **voice-controlled operation**.

---

# 🧩 Features

### ✔ Multi-camera vision (3 cameras)  
Each frame is processed with a TensorFlow Lite CNN model to predict directions:

| Camera | Purpose |
|--------|----------|
| Front  | Detect corridor direction / obstacles |
| Left   | Detect openings / turns on left side |
| Right  | Detect openings / turns on right side |

---

### ✔ Offline Voice Recognition (No Internet Needed)
The robot listens continuously for commands like:

- “hello” → start sequence  
- “door one / room three / porte deux” → destination selection  

Using **Vosk**, the robot runs fully offline and multilingual (English + French).

---

### ✔ Multi-Process Architecture (maximizes Raspberry Pi 5 CPU cores)

To avoid overload, processes are split:
+----------------------+ +-----------------------+
| Voice Process | ---> | Main Robot Process |
| (Vosk + PyAudio) | | - Cameras |
| Runs on Core #1 | | - AI Inference |
| Sends text → queue | | - Movement control |
+----------------------+ | - Navigation graph |
| Runs on Core #2–4 |
+-----------------------+

This guarantees stable performance at 4 FPS even with heavy CNN inference.

---

### ✔ Graph-Based Navigation  
A predefined map (`navigation_graph_map.py`) allows the robot to compute paths:

door_1 → hallway → corner_A → door_3

Path is computed using **Dijkstra / shortest_path** from NetworkX.

---

### ✔ UART Control With Tiva  
Movement commands:

| Command | Meaning |
|---------|----------|
| F | Forward |
| L | Left |
| R | Right |
| B | Backward |
| S | Stop |
| Vx | Set speed level (0–4) |

---

# 🧠 System Architecture Diagram

             ┌────────────────────────────────────────────────┐
             │                Raspberry Pi 5                  │
             └────────────────────────────────────────────────┘
                            │                  ▲
                            │ Voice Commands   │ Status / Logs
                            ▼                  │
    ┌────────────────────────────────────────────────────────────────┐
    │                   Multi-Process Architecture                   │
    ├──────────────────────────────┬─────────────────────────────────┤
    │  Voice Process (Core 1)      │   Main Process (Core 2–4)       │
    │------------------------------│---------------------------------│
    │ - Vosk Offline Recognizer    │ - Capture 3 Cameras             │
    │ - PyAudio Microphone         │ - TensorFlow Lite inference     │
    │ - Outputs text → Queue       │ - Navigation graph logic        │
    │                                 - UART motor commands          │
    └──────────────┬─────────────────────────────────────────────────┘
                   ▼                                                   
            Voice Queue (IPC)                  
                   │
                   ▼
       ┌────────────────────────┐
       │    Robot Logic Loop    │
       └────────────────────────┘
                   │ 
           Movement Commands
                   ▼
       ┌────────────────────────┐
       │     Tiva MCU (UART)    │
       │  Motor + PWM Control   │
       └────────────────────────┘


---

# 🎥 Camera + AI Pipeline Diagram

+-----------+ +---------------+ +------------------+ +--------------------+
| Front Cam | --> | Preprocessing | --> | Concatenate 3x3 | --> | TFLite Inference |
+-----------+ | 224x224 RGB | | Frames → 224x224 | | 0:F / 1:L / 2:R / |
+---------------+ | x 9 Channels | | 3:S / 4:B |
+-----------+ +---------------+ +------------------+ +--------------------+
| Left Cam |
+-----------+
+-----------+
| Right Cam |
+-----------+
---

# 📁 Repository Structure


/robot_project/
│
├── robot_navigation_multiprocess.py # Main program
├── navigation_graph_map.py # Indoor navigation graph
│
├── models/
│ └── direction_classifier_model.tflite
│
├── voice_models/
│ └── india/ # Vosk offline voice model
│
├── docs/
│ ├── architecture_diagram.png
│ ├── camera_pipeline.png
│ └── voice_pipeline.png
│
└── README.md

yaml
Copy code

---


📬 Contact
If you need help improving performance, adding multi-camera fusion, Hailo acceleration, or building a custom PCB for your robot — contributions and ideas are welcome!
