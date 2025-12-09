"""
=================================================================
    Autonomous Navigation Robot – Multi-Process Version
    Raspberry Pi 5 + 3 Cameras + TFLite AI + Vosk Voice + UART
=================================================================

This script runs an autonomous robot using:
 - Three USB/MIPI cameras
 - A TensorFlow Lite direction classification model
 - Offline voice recognition (Vosk)
 - UART communication to a Tiva microcontroller
 - A navigation graph for room/door path planning

We split the program into 2 processes:
    (1) MAIN PROCESS: Cameras + AI + Navigation + UART
    (2) VOICE PROCESS: Continuous offline voice recognition

A multiprocessing queue is used to send detected voice commands
from the voice process → to the main robot logic process.

This structure improves:
 - CPU load balancing across multiple Pi 5 cores
 - Real-time responsiveness
 - System safety
 - Human readability for collaborators

=================================================================
"""

# ================================================================
#                       IMPORT LIBRARIES
# ================================================================
# Core logic + OS
import os
import time
import json
import numpy as np

# Hardware / peripherals
import cv2             # For camera and image processing
import serial          # For sending commands to Tiva MCU via UART

# AI + Graph navigation
import tensorflow as tf
import networkx as nx
from navigation_graph_map import G   # Your predefined navigation graph

# Voice recognition
import pyaudio
from vosk import Model, KaldiRecognizer

# Multi-processing for splitting workloads into different CPU cores
from multiprocessing import Process, Queue, Event


# ================================================================
#               LOAD TENSORFLOW LITE DIRECTION MODEL
# ================================================================
MODEL_PATH = '/media/ketul/VERBATIM1/three_cam/direction_classifier_model.tflite'

# Initialize TFLite interpreter
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# Store input/output tensor metadata for inference
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


# ================================================================
#                 SERIAL COMMUNICATION (UART → Tiva)
# ================================================================
# Tiva listens on UART, typical values: 9600 baud, /dev/ttyAMA0
ser = serial.Serial("/dev/ttyAMA0", 9600, timeout=1)

def set_speed(level):
    """
    Sends speed control instruction to Tiva.
    Allowed range: 0 to 4 → mapped to your motor PWM profiles.
    """
    if 0 <= level <= 4:
        ser.write(f"V{level}".encode())


# ================================================================
#                  VOICE MODEL CONFIGURATION (VOSK)
# ================================================================
voice_id = "en"  # Language for espeak output

# Path to your Vosk model for offline speech recognition
model_path = "/media/ketul/VERBATIM1/three_cam/india"


# ================================================================
#                     PARSE VOICE COMMANDS (TEXT)
# ================================================================
def parse_target_door(command):
    """
    Converts spoken phrases like:

        "door one"
        "room three"
        "porte deux"

    into a target number "1", "3", "2".

    Supports both English and French.
    """
    word_to_digit = {
        "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"
    }

    # Replace word numbers with digits
    for word, digit in word_to_digit.items():
        command = command.replace(f"door {word}", f"door {digit}")
        command = command.replace(f"room {word}", f"room {digit}")
        command = command.replace(f"porte {word}", f"porte {digit}")
        command = command.replace(f"chambre {word}", f"chambre {digit}")

    # Detect final numeric target
    for i in range(1, 10):
        if (f"door {i}" in command or
            f"room {i}" in command or
            f"porte {i}" in command or
            f"chambre {i}" in command):
            return str(i)

    return None  # No valid target found


def get_path(start_node, target_door):
    """
    Using the predefined navigation graph (G),
    compute the shortest path from the robot's current location
    to the target door node.

    Example graph nodes:
        'door_1', 'hallway_2', 'corner_A', etc.
    """
    goal_node = f"door_{target_door}"

    # Validate graph nodes
    if start_node not in G or goal_node not in G:
        return []

    # Compute shortest path if exists
    try:
        return nx.shortest_path(G, source=start_node, target=goal_node)
    except nx.NetworkXNoPath:
        return []


# ================================================================
#                         MOVEMENT HELPERS
# ================================================================
def send_command(cmd):
    """ Sends a single-character movement command to the Tiva MCU. """
    ser.write(cmd.encode())


def smooth_turn(cmd):
    """
    Short timed turn (0.25s).
    Prevents robot from rotating too much
    and helps stabilize navigation inside corridors.
    """
    send_command(cmd)
    time.sleep(0.25)
    send_command('S')  # Stop after short movement


# ================================================================
#               AI PREPROCESSING + MODEL INFERENCE
# ================================================================
def preprocess_frame(frame):
    """
    - Resizes input image to 224×224
    - Normalizes pixels to [0, 1]
    - Returns float32 NumPy array

    This matches the input format used during model training.
    """
    frame = cv2.resize(frame, (224, 224))
    return frame.astype(np.float32) / 255.0


def run_inference(img_front, img_left, img_right):
    """
    Combines 3 camera inputs into one tensor shape:
        (224, 224, 9)

    Then runs the TFLite model to classify direction:
        0 = Forward
        1 = Left
        2 = Right
        3 = Stop
        4 = Backward
    """
    # Preprocess each image
    f = preprocess_frame(img_front)
    l = preprocess_frame(img_left)
    r = preprocess_frame(img_right)

    # Combine along the channel dimension
    combined = np.concatenate([f, l, r], axis=2).astype(np.float32)

    # Add batch dimension: shape becomes (1, 224, 224, 9)
    combined = np.expand_dims(combined, axis=0)

    # Run TFLite inference
    interpreter.set_tensor(input_details[0]['index'], combined)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])
    return np.argmax(output)  # Return the class index


def navigate_to_next_node(cap_front, cap_left, cap_right):
    """
    Reads all 3 camera frames → runs AI → executes movement command.
    """
    print("📍 Navigating to next node...")

    # Capture frames
    ret_f, frame_f = cap_front.read()
    ret_l, frame_l = cap_left.read()
    ret_r, frame_r = cap_right.read()

    if not (ret_f and ret_l and ret_r):
        print("⚠️ Camera read failure.")
        return

    # AI prediction
    pred = run_inference(frame_f, frame_l, frame_r)
    print(f"🧠 AI Direction Result: {pred}")

    # Movement logic
    if pred == 0:
        send_command('F')
    elif pred == 1:
        smooth_turn('L')
    elif pred == 2:
        smooth_turn('R')
    elif pred == 3:
        send_command('S')
    elif pred == 4:
        send_command('B')

    time.sleep(0.3)


# ================================================================
#                          TEXT-TO-SPEECH
# ================================================================
def speak(text):
    """ Speaks a message using eSpeak (offline). """
    os.system(f"espeak -v {voice_id} \"{text}\"")


# ================================================================
#                      VOICE RECOGNITION PROCESS
# ================================================================
def voice_process(voice_queue: Queue, stop_event: Event):
    """
    Runs in a SEPARATE PROCESS.
    Continuously listens via microphone using Vosk.

    When a phrase is recognized:
        → Sends recognized text to main process using `voice_queue`
    """
    print(f"🧠 [VOICE] Loading Vosk model: {model_path}")

    if not os.path.exists(model_path):
        print(f"❌ Vosk model missing at {model_path}")
        return

    # Load offline voice model
    model_vosk = Model(model_path)

    # Restrict recognized words to improve accuracy
    keywords = [
        "start", "stop", "left", "right", "door", "porte",
        "room", "chambre", "hello", "bonjour"
    ]

    recognizer = KaldiRecognizer(model_vosk, 16000, json.dumps(keywords))

    # Setup microphone
    audio = pyaudio.PyAudio()
    stream = audio.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=16000,
        input=True,
        frames_per_buffer=8000
    )
    stream.start_stream()

    print("🎤 [VOICE] Listening in background process...")

    try:
        while not stop_event.is_set():
            # Read 4000 samples (~0.25s)
            data = stream.read(4000, exception_on_overflow=False)

            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                text = result.get("text", "").strip()

                if text:
                    print(f"🗣️ [VOICE] Heard: {text}")
                    voice_queue.put(text)

    finally:
        print("🛑 [VOICE] Shutting down voice engine...")
        stream.stop_stream()
        stream.close()
        audio.terminate()


# ================================================================
#                MAIN PROCESS: VOICE COMMAND WRAPPER
# ================================================================
def get_voice_command_from_queue(voice_queue):
    """
    Blocks until a voice command arrives from the voice process.
    Clean wrapper used in main loop.
    """
    print("🎤 Waiting for voice command...")
    text = voice_queue.get()  # Block until text arrives
    print(f"🧭 Voice command received: {text}")
    return text


# ================================================================
#                          MAIN PROGRAM
# ================================================================
if __name__ == "__main__":

    # Queue for sending recognized voice → main program
    voice_queue = Queue()

    # Event used to signal the voice process to stop
    stop_event = Event()

    # Launch voice recognition in separate CPU process
    vp = Process(target=voice_process, args=(voice_queue, stop_event))
    vp.start()

    # ============================================================
    #                       INITIALIZE CAMERAS
    # ============================================================
    print("🔧 Initializing cameras...")

    cap_front = cv2.VideoCapture(0)
    cap_left  = cv2.VideoCapture(2)
    cap_right = cv2.VideoCapture(4)

    for idx, cap in enumerate([cap_front, cap_left, cap_right]):
        if not cap.isOpened():
            print(f"❌ Camera {idx} failed to start.")
            stop_event.set()
            vp.join()
            exit(1)

    print("✅ All 3 cameras initialized.\n")

    # Starting configuration
    current_position = "door_1"
    set_speed(2)

    print("🟢 Robot online. Say 'hello' or 'bonjour' to begin.")

    # ============================================================
    #                         MAIN LOOP
    # ============================================================
    try:
        while True:

            # (1) WAIT FOR WAKE-UP VOICE COMMAND
            while True:
                command = get_voice_command_from_queue(voice_queue)
                if "hello" in command or "bonjour" in command:
                    break

            speak("Hello, I am starting initialization.")

            # Quick demonstration movement sequence
            smooth_turn('L'); time.sleep(1)
            smooth_turn('R'); time.sleep(2)
            smooth_turn('L'); time.sleep(1)

            send_command('S')
            speak("Ready for path decision.")

            # (2) ASK FOR DESTINATION DOOR
            while True:
                command = get_voice_command_from_queue(voice_queue)
                print(f"🎯 Destination input: {command}")

                target = parse_target_door(command)
                if target:
                    break

                speak("Please say a valid door or room number.")

            # (3) COMPUTE PATH FROM GRAPH
            path = get_path(current_position, target)
            print("🗺️ Computed path:", path)

            if not path:
                speak("No valid path found.")
            else:
                # (4) FOLLOW PATH NODE BY NODE
                for node in path[1:]:
                    speak(f"Heading to {node}")
                    navigate_to_next_node(cap_front, cap_left, cap_right)
                    current_position = node

                speak(f"Arrived at door {target}")

    except KeyboardInterrupt:
        print("🛑 CTRL+C detected. Stopping robot...")

    finally:
        # Signal voice process to stop
        stop_event.set()
        vp.join()

        # Release hardware
        cap_front.release()
        cap_left.release()
        cap_right.release()
        ser.close()
        cv2.destroyAllWindows()
        print("✅ Robot shutdown complete.")