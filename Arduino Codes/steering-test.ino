#include <Adafruit_MCP4725.h>
#include <Wire.h>
#include <avr/io.h>
#include <avr/interrupt.h>
#define break_sig  11 // 6 
#define steering_sig  9 // 1
#define throttle_sig  10 //3
#define dir_p  3
#define pul_p  5
#define dir_n  2
#define pul_n  4
#define break_apply   12
#define break_release 8
#define steering      7
#define throttle      6
Adafruit_MCP4725 dac;
#define AS5600_ADDR 0x36  // Default I2C address for AS5600
#define RAW_ANGLE_REG 0x0C  // Register for raw angle (2 bytes)
#define ANGLE_REG 0x0E      // Processed angle register (2 bytes)
int step_cnt = 0;
volatile int targetSteps = 0;     // number of steps to move
volatile int stepCount = 0;       // steps taken
volatile bool stepEnable = false; // enable stepping
volatile bool stepState = false;  // toggle HIGH/LOW
int dir = -1;
int steering_val = 0;
int throttle_val = 1100;
int break_val = 0;
int rotation = 200;


int kp = 3;
int kd = 27;
int p_err = 0;
int err = 0;


void setup() {
  Serial.begin(115200);
  Wire.begin();
  if (dac.begin(0x60)) {
    // Serial.println("MCP4725 Initialized Successfully.");
  }
  else {
    // Serial.println("Failed to Initialize MCP4725.");
  }
  pinMode(pul_p, OUTPUT);
  pinMode(dir_p, OUTPUT);
  pinMode(pul_n, OUTPUT);
  pinMode(dir_n, OUTPUT);
  pinMode(break_apply, OUTPUT);
  pinMode(break_release, OUTPUT);
  pinMode(steering, OUTPUT);
  pinMode(throttle, OUTPUT);
  digitalWrite(break_apply, HIGH);
  digitalWrite(break_release, LOW);
  digitalWrite(steering, LOW);
  digitalWrite(throttle, LOW);
  digitalWrite(pul_n, LOW);
  digitalWrite(dir_n, LOW);
  digitalWrite(break_apply, LOW);
  digitalWrite(break_release, HIGH);
  dac.setVoltage(1000, false);
  // ---------------- Timer1 setup ----------------
  noInterrupts();
  TCCR1A = 0;             // clear control registers
  TCCR1B = 0;
  TCNT1  = 0;               // reset counter
  OCR1A = 900;              // compare value (adjust for speed)
  TCCR1B |= (1 << WGM12);   // CTC mode
  TCCR1B |= (1 << CS11);    // prescaler = 8
  TIMSK1 |= (1 << OCIE1A);  // enable compare interrupt
  interrupts();
}
ISR(TIMER1_COMPA_vect) {
  if (stepEnable && stepCount < targetSteps) {
    stepState = !stepState;
    if (stepState)PORTD |= (1 << PIND5);
    else {
      PORTD &= ~(1 << PIND5);
      stepCount++;
    }
  }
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

  digitalWrite(dir_p, LOW);
  targetSteps = 1000;
  stepCount = 0;
  stepEnable = true;
  delay(2000);
  digitalWrite(dir_p, HIGH);
  targetSteps = 1000;
  stepCount = 0;
  stepEnable = true;
  delay(2000);
}
