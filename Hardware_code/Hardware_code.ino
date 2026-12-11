#include <Wire.h>
#include <Adafruit_INA219.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>

// ---------------- PIN CONFIGURATION ----------------

#define SDA_PIN 21
#define SCL_PIN 22

#define IR_PIN 27

#define ENA 5
#define IN1 18
#define IN2 19

#define MPU_ADDR 0x68

// ---------------- OBJECTS ----------------

Adafruit_INA219 ina219;

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1

Adafruit_SSD1306 display(
  SCREEN_WIDTH,
  SCREEN_HEIGHT,
  &Wire,
  OLED_RESET
);

// ---------------- TIMING ----------------

const unsigned long SAMPLE_INTERVAL = 20;  // 50 samples/second

unsigned long testStart = 0;
unsigned long lastSample = 0;
unsigned long lastRPMUpdate = 0;
unsigned long lastDisplayUpdate = 0;

// ---------------- SENSOR VARIABLES ----------------

bool mpuOK = false;
bool inaOK = false;
bool displayOK = false;

float ax_g = 0;
float ay_g = 0;
float az_g = 0;

float voltage = 0;
float current_mA = 0;
float power_mW = 0;

volatile unsigned long pulseCount = 0;
float rpm = 0;

const int PPR = 1;  // Reflective mark/pulse count per revolution

// ---------------- MOTOR CONTROL ----------------

void motorOFF() {
  digitalWrite(ENA, LOW);
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
}

void motorON() {
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(ENA, HIGH);
}

// ---------------- MPU6050 ----------------

void writeMPURegister(byte reg, byte value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

bool readMPU() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);

  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  if (Wire.requestFrom(MPU_ADDR, 6) != 6) {
    return false;
  }

  int16_t rawAX = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawAY = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawAZ = (int16_t)((Wire.read() << 8) | Wire.read());

  // Accelerometer range: +/- 2g
  ax_g = rawAX / 16384.0;
  ay_g = rawAY / 16384.0;
  az_g = rawAZ / 16384.0;

  return true;
}

// ---------------- IR RPM SENSOR ----------------

void IR_ISR() {
  static unsigned long lastPulse = 0;
  unsigned long nowMicros = micros();

  // Ignore pulses less than 5 ms apart
  if (nowMicros - lastPulse >= 5000) {
    pulseCount++;
    lastPulse = nowMicros;
  }
}

// ---------------- OLED DISPLAY ----------------

void updateDisplay(const char *motorStatus) {
  if (!displayOK) {
    return;
  }

  float accelMagnitude = sqrt(
    ax_g * ax_g +
    ay_g * ay_g +
    az_g * az_g
  );

  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);

  display.println("MACHINE MONITOR");
  display.println("----------------");

  display.print("Motor: ");
  display.println(motorStatus);

  display.print("Voltage: ");
  display.print(voltage, 2);
  display.println(" V");

  display.print("Current: ");
  display.print(current_mA, 1);
  display.println(" mA");

  display.print("RPM: ");
  display.println(rpm, 0);

  display.print("Accel |g|: ");
  display.println(accelMagnitude, 3);

  display.display();
}

// ---------------- SETUP ----------------

void setup() {
  Serial.begin(115200);
  delay(1000);

  // Keep motor stopped during initialization
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  motorOFF();

  // IR RPM sensor
  pinMode(IR_PIN, INPUT_PULLUP);
  attachInterrupt(
    digitalPinToInterrupt(IR_PIN),
    IR_ISR,
    FALLING
  );

  // I2C bus
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  // MPU6050 initialization
  Wire.beginTransmission(MPU_ADDR);
  mpuOK = (Wire.endTransmission() == 0);

  if (mpuOK) {
    writeMPURegister(0x6B, 0x00);  // Wake up
    delay(100);

    writeMPURegister(0x1C, 0x00);  // +/- 2g range
    writeMPURegister(0x1A, 0x04);  // 21 Hz accelerometer bandwidth for a 50 Hz host stream
    writeMPURegister(0x19, 19);    // Sample-rate divider used by the MPU6050
  }

  // INA219 initialization
  inaOK = ina219.begin();

  if (inaOK) {
    ina219.setCalibration_32V_2A();
  }

  // OLED initialization
  displayOK = display.begin(
    SSD1306_SWITCHCAPVCC,
    0x3C
  );

  if (displayOK) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.println("MACHINE MONITOR");
    display.println("Starting...");
    display.display();
  }

  delay(2000);

  // Exact CSV header expected by the Flask dashboard
  Serial.println(
    "timestamp_ms,motor_state,mpu_ok,ina_ok,"
    "ax_g,ay_g,az_g,voltage_v,current_ma,"
    "power_mw,rpm"
  );

  testStart = millis();
  lastSample = testStart;
  lastRPMUpdate = testStart;
  lastDisplayUpdate = testStart;

  // Start motor after initialization.
  // It remains ON until power is removed or the ESP32 is reset.
  motorON();
}

// ---------------- MAIN LOOP ----------------

void loop() {
  unsigned long now = millis();
  unsigned long elapsed = now - testStart;

  const char *motorStatus = "ON";

  // Best-effort 50 Hz monitoring stream. Do not replay missed sample slots:
  // doing so creates short timestamp intervals and bursty, misleading samples.
  if (now - lastSample >= SAMPLE_INTERVAL) {
    lastSample = now;

    // MPU6050
    if (mpuOK && !readMPU()) {
      mpuOK = false;
    }

    // INA219
    if (inaOK) {
      voltage = ina219.getBusVoltage_V();
      current_mA = ina219.getCurrent_mA();
      power_mW = ina219.getPower_mW();
    }

    // Calculate RPM approximately once per second
    if (now - lastRPMUpdate >= 1000) {
      noInterrupts();
      unsigned long pulses = pulseCount;
      pulseCount = 0;
      interrupts();

      unsigned long rpmInterval = now - lastRPMUpdate;

      if (rpmInterval > 0) {
        rpm = (pulses * 60000.0) /
              (PPR * rpmInterval);
      }

      lastRPMUpdate = now;
    }

    // Send one CSV row on every sample.
    // Sensor status fields indicate whether each sensor initialized and is working.
    Serial.print(elapsed);
    Serial.print(",");

    Serial.print(motorStatus);
    Serial.print(",");

    Serial.print(mpuOK ? 1 : 0);
    Serial.print(",");

    Serial.print(inaOK ? 1 : 0);
    Serial.print(",");

    Serial.print(ax_g, 4);
    Serial.print(",");

    Serial.print(ay_g, 4);
    Serial.print(",");

    Serial.print(az_g, 4);
    Serial.print(",");

    Serial.print(voltage, 3);
    Serial.print(",");

    Serial.print(current_mA, 3);
    Serial.print(",");

    Serial.print(power_mW, 3);
    Serial.print(",");

    Serial.println(rpm, 2);
  }

  // Refresh OLED every 250 ms
  if (now - lastDisplayUpdate >= 250) {
    updateDisplay(motorStatus);
    lastDisplayUpdate = now;
  }
}
