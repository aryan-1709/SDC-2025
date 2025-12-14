#include <Adafruit_MCP4725.h>
#include <Wire.h>
#include <avr/io.h>
#include <avr/interrupt.h>
#define break_sig 11     // 6
#define steering_sig 9   // 1
#define throttle_sig 10  //3
#define change_sig 6
#define dir_p 3
#define pul_p 5
#define dir_n 2
#define pul_n 4
#define break_apply 12
#define break_release 8
#define steering 7

Adafruit_MCP4725 dac;


#define AS5600_ADDR 0x36  // Default I2C address for AS5600
#define RAW_ANGLE_REG 0x0C  // Register for raw angle (2 bytes)
#define ANGLE_REG 0x0E      // Processed angle register (2 bytes)
volatile int stepCount = 0;       // steps taken
volatile bool stepEnable = false; // enable stepping
volatile bool stepState = false;  // toggle HIGH/LOW
int dir = -1;
int throttle_val = 550;
int break_val = 0;
int rotation = 200;

float kp = 2;
float kd = 33;
float p_err = 0;
float err = 0;
float diff = 0;
int step_cnt = 0;
volatile int targetSteps = 0;      // number of steps to move
int steering_val = 0;
int change_val = 0;
bool flag = true;

void setup() {
  Serial.begin(115200);
  if (dac.begin(0x60))  //could be 0x60 or 0x62
  {
//    Serial.println("MCP4725 Initialized Successfully.");
  } else {
//    Serial.println("Failed to Initialize MCP4725.");
  }
  pinMode(pul_p, OUTPUT);
  pinMode(dir_p, OUTPUT);
  pinMode(pul_n, OUTPUT);
  pinMode(dir_n, OUTPUT);
  pinMode(break_apply, OUTPUT);
  pinMode(break_release, OUTPUT);
  pinMode(steering, OUTPUT);

  pinMode(change_sig, INPUT);
  pinMode(break_sig, INPUT);     // 6
  pinMode(steering_sig, INPUT);  // 1
  pinMode(throttle_sig, INPUT);
  //3
  digitalWrite(break_apply, HIGH);
  digitalWrite(break_release, LOW);
  digitalWrite(steering, LOW);
  digitalWrite(pul_n, LOW);
  digitalWrite(dir_n, LOW);

  // ---------------- Timer1 setup ----------------
  noInterrupts();
  TCCR1A = 0;  // clear control registers
  TCCR1B = 0;
  TCNT1 = 0;                // reset counter
  OCR1A = 900;              // compare value (adjust for speed)
  TCCR1B |= (1 << WGM12);   // CTC mode
  TCCR1B |= (1 << CS11);    // prescaler = 8
  TIMSK1 |= (1 << OCIE1A);  // enable compare interrupt
  interrupts();
}
ISR(TIMER1_COMPA_vect) {
  if (stepEnable && stepCount < targetSteps) {
    stepState = !stepState;
    if (stepState) PORTD |= (1 << PIND5);
    else {
      PORTD &= ~(1 << PIND5);
      stepCount++;
    }
  }
}
int map_throttle_val = 0;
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
  steering_val = pulseIn(steering_sig, HIGH);
  throttle_val = pulseIn(throttle_sig, HIGH);
  change_val = pulseIn(change_sig, HIGH);
  break_val = pulseIn(break_sig, HIGH);
  if (break_val > 1700) {
    digitalWrite(break_apply, HIGH);
    digitalWrite(break_release, LOW);
  } else {
    digitalWrite(break_apply, LOW);
    digitalWrite(break_release, HIGH);
  }
  if (change_val >= 1600) {
    flag=true;
    map_throttle_val = map(throttle_val, 900, 1900, 500, 1500);
    if (map_throttle_val >= 500) dac.setVoltage(map_throttle_val, false);
    else dac.setVoltage(0, false);
    //  // Steering control
//    Serial.println(steering_val);
    if (steering_val > 1550) {
      int rotation = map(steering_val, 1500, 1950, 100, 200);
      digitalWrite(dir_p, HIGH);  // set direction //roght
      targetSteps = 100;    // request steps
      stepCount = 0;
      stepEnable = true;
    } else if (steering_val < 1400) {
      int rotation = map(steering_val, 900, 1300, 0, 100);
      digitalWrite(dir_p, LOW);  // opposite direction
      targetSteps = 100;
      stepCount = 0;
      stepEnable = true;
    }
  }
  else {
    if(flag){
      dac.setVoltage(0, false);
      flag=false;
      delay(500);
    }
    else{
      dac.setVoltage(throttle_val, false);
    }
      
    uint16_t angle = readAngle(ANGLE_REG); 
    float angleDegrees = (angle * 360.0) / 4096.0;
    angleDegrees = angleDegrees - 21 + 360;
    float an = 360;
    angleDegrees = fmod(angleDegrees, an) - 212;
    int target_cnt = 0;  
    diff=0;
    if (Serial.available() > 0) {
      String received = Serial.readStringUntil('\n');
      int dest = received.toInt();
      if(abs(dest) > 3)
        diff =  angleDegrees + dest;
      int kd_error = kd * (diff-p_err);
      int kp_error = kp * diff;
      int cerr = kp * diff + kd_error;

      //        Serial.println(String(dest) + " " + String(angleDegrees) + " " + String(diff));
      Serial.println(String(kp_error) + " " + String(kd_error) + " " + String(diff) + " " + String(cerr) + " " + String(angleDegrees));
    }
    int kd_error = kd * p_err;
    int kp_error = kp * diff;
    err = kp * diff + kd_error;
    p_err = diff;
    target_cnt = abs(err)*1.5;
    if(target_cnt > 1700) target_cnt=1700;
    if (err > 0 ) {
      digitalWrite(dir_p, LOW);
      targetSteps = target_cnt;
      stepCount = 0;
      stepEnable = true;
    }
    else if (err < 0) {
      digitalWrite(dir_p, HIGH);
      targetSteps = target_cnt;
      stepCount = 0;
      stepEnable = true;
    }
  }
//  Serial.println(String(steering_val) + ":" + String(throttle_val) + ":" + String(break_val) + ":" + String(change_val));
}
