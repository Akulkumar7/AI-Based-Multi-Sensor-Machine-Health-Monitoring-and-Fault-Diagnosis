
#include <Wire.h>
#include <Adafruit_INA219.h>

// Pin configuration
#define SDA_PIN 21
#define SCL_PIN 22
#define IR_PIN 27

#define MPU_ADDR 0x68

// RPM configuration
const int PULSES_PER_REVOLUTION = 1;
const unsigned long RPM_INTERVAL = 2000;
const unsigned long DEBOUNCE_US = 5000;

// Sensor objects
Adafruit_INA219 ina219;

// RPM variables
volatile unsigned long pulseCount = 0;
volatile unsigned long lastPulseUs = 0;

unsigned long lastRPMTime = 0;
unsigned long lastPrintTime = 0;

float rpm = 0;

float ax = 0;
float ay = 0;
float az = 0;

float voltage = 0;
float current = 0;
float power = 0;

bool inaOK = false;
bool mpuOK = false;

// IR sensor interrupt
void IRAM_ATTR countPulse() {
  unsigned long now = micros();

  if (now - lastPulseUs >= DEBOUNCE_US) {
    pulseCount++;
    lastPulseUs = now;
  }
}

// Read MPU6050 acceleration
bool readMPU() {

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);

  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  if (Wire.requestFrom(MPU_ADDR, 6) != 6) {
    return false;
  }

  int16_t rawAX = (Wire.read() << 8) | Wire.read();
  int16_t rawAY = (Wire.read() << 8) | Wire.read();
  int16_t rawAZ = (Wire.read() << 8) | Wire.read();

  ax = rawAX / 16384.0;
  ay = rawAY / 16384.0;
  az = rawAZ / 16384.0;

  return true;
}

void setup() {

  Serial.begin(115200);

  Wire.begin(SDA_PIN, SCL_PIN);

  pinMode(IR_PIN, INPUT_PULLUP);

  // Initialize MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);
  Wire.endTransmission();

  delay(100);

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);
  Wire.endTransmission(false);

  if (Wire.requestFrom(MPU_ADDR, 1) == 1) {
    mpuOK = (Wire.read() == 0x68);
  }

  // Initialize INA219
  inaOK = ina219.begin();

  // RPM interrupt
  attachInterrupt(
    digitalPinToInterrupt(IR_PIN),
    countPulse,
    FALLING
  );

  Serial.println();
  Serial.println("Machine Health Monitoring");
  Serial.println("MPU6050, INA219 and IR RPM Sensor");

  if (mpuOK) {
    Serial.println("MPU6050: OK");
  } else {
    Serial.println("MPU6050: NOT DETECTED");
  }

  if (inaOK) {
    Serial.println("INA219: OK");
  } else {
    Serial.println("INA219: NOT DETECTED");
  }

  // CSV header
  Serial.println(
    "timestamp_ms,ax_g,ay_g,az_g,"
    "voltage_v,current_ma,power_mw,rpm"
  );

  lastRPMTime = millis();
}

// Main loop
void loop() {

  unsigned long now = millis();

  // Update acceleration
  if (mpuOK) {
    readMPU();
  }

  // Update electrical readings
  if (inaOK) {
    voltage = ina219.getBusVoltage_V();
    current = ina219.getCurrent_mA();
    power = ina219.getPower_mW();
  }

  // Calculate RPM every 2 seconds
  if (now - lastRPMTime >= RPM_INTERVAL) {

    unsigned long elapsed = now - lastRPMTime;

    noInterrupts();
    unsigned long pulses = pulseCount;
    pulseCount = 0;
    interrupts();

    rpm = (pulses * 60000.0) /
          (PULSES_PER_REVOLUTION * elapsed);

    lastRPMTime = now;
  }

  // Print CSV every 200 ms
  if (now - lastPrintTime >= 200) {

    lastPrintTime = now;

    Serial.print(now);
    Serial.print(",");

    Serial.print(ax, 4);
    Serial.print(",");

    Serial.print(ay, 4);
    Serial.print(",");

    Serial.print(az, 4);
    Serial.print(",");

    Serial.print(voltage, 3);
    Serial.print(",");

    Serial.print(current, 3);
    Serial.print(",");

    Serial.print(power, 3);
    Serial.print(",");

    Serial.println(rpm, 2);
  }
}
