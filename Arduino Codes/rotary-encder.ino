#include <Wire.h>

#define AS5600_ADDR 0x36  // Default I2C address for AS5600
#define RAW_ANGLE_REG 0x0C  // Register for raw angle (2 bytes)
#define ANGLE_REG 0x0E      // Processed angle register (2 bytes)

void setup() {
  Serial.begin(9600);
  Wire.begin();
  Serial.println("AS5600 Magnetic Encoder Test");
}

uint16_t readAngle(uint8_t reg) {
  Wire.beginTransmission(AS5600_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false); // Keep connection active
  Wire.requestFrom(AS5600_ADDR, 2);

  if (Wire.available() == 2) {
    uint8_t highByte = Wire.read();
    uint8_t lowByte = Wire.read();
    return (highByte << 8) | lowByte;
  }
  return 0;
}

void loop() {
  uint16_t rawAngle = readAngle(RAW_ANGLE_REG);
  uint16_t angle = readAngle(ANGLE_REG);

  // Convert angle to degrees (12-bit resolution → 4096 steps per revolution)
  float angleDegrees = (angle * 360.0) / 4096.0;

  Serial.print("Raw Angle: ");
  Serial.print(rawAngle);
  Serial.print(" | Processed Angle: ");
  Serial.print(angle);
  Serial.print(" | Degrees: ");
  float act = angleDegrees-21+360;
  float an=360;
  act=fmod(act, an);
  Serial.println(act);

  delay(200);
}
