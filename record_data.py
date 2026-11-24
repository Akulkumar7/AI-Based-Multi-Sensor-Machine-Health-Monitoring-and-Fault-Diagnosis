import serial
import csv
import time
import threading
from datetime import datetime

PORT = "COM11"       # Change to your ESP32 COM port
BAUD_RATE = 115200

filename = "motor_data_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"

ser = serial.Serial(PORT, BAUD_RATE, timeout=2)
time.sleep(2)

header = [
    "timestamp_ms", "ax_g", "ay_g", "az_g",
    "bus_voltage_v", "current_ma", "power_mw",
    "rpm", "motor_state"
]

def command_sender():
    while True:
        try:
            command = input().strip().upper()

            if command in ("START", "STOP"):
                ser.write((command + "\n").encode())
                print("Sent:", command)

            elif command == "QUIT":
                ser.write(b"STOP\n")
                break

            else:
                print("Enter START, STOP, or QUIT.")

        except (EOFError, OSError):
            break

print("Connected to ESP32.")
print("Recording to:", filename)
print("Type START to run the motor, STOP to stop it, QUIT to finish.")

thread = threading.Thread(target=command_sender, daemon=True)
thread.start()

try:
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)

        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()

            if not line or line.startswith("#"):
                continue

            if line.startswith("timestamp_ms"):
                continue

            values = line.split(",")

            if len(values) == 9:
                writer.writerow(values)
                file.flush()
                print(line)

except KeyboardInterrupt:
    print("\nRecording interrupted.")

finally:
    try:
        ser.write(b"STOP\n")
    except Exception:
        pass

    ser.close()
    print("CSV saved:", filename)