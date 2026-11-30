#include <Arduino.h>
#include <Wire.h>
#include <esp_arduino_version.h>
#include <esp_timer.h>
#include <esp_system.h>
#if __has_include(<esp_random.h>)
#include <esp_random.h>
#endif
#include <vl53l8cx.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include "Protocol.h"
#include "ScannerConfig.h"

#if ARDUINO_USB_CDC_ON_BOOT && !ARDUINO_USB_MODE
#error Select Hardware CDC and JTAG in USB Mode. TinyUSB CDC expects DTR to be asserted.
#endif

namespace {
using namespace config;
using namespace protocol;

struct Control {
  Mode mode;
  uint32_t command;
  bool stepRadar;
};

struct Pose {
  int64_t timeUs = 0;
  uint32_t command = 0;
  uint32_t sweep = 0;
  int16_t steps = 0;
  int16_t yaw = 0;
  int16_t pitch = 0;
  int8_t direction = -1;
  Mode mode = Idle;
  bool fullSweep = false;
  bool usable = false;
  bool stationary = false;
  bool stepRadar = false;
};

struct EchoSample {
  Pose pose;
  SonarState state = kEnableSonar ? Waiting : Off;
  uint16_t mm = 0;
};

QueueHandle_t controlQueue = nullptr;
QueueHandle_t frameQueue = nullptr;
uint32_t bootId;
portMUX_TYPE dataMux = portMUX_INITIALIZER_UNLOCKED;
constexpr size_t kHistorySize = 256;
Pose history[kHistorySize];
size_t historyNext = 0;
size_t historyCount = 0;
EchoSample echoHistory[4];
size_t echoNext = 0;
Health health = Starting;
uint8_t healthError = 0;
int64_t lastStationaryFrameUs = 0;

void savePose(const Pose& pose) {
  portENTER_CRITICAL(&dataMux);
  history[historyNext] = pose;
  historyNext = (historyNext + 1) % kHistorySize;
  historyCount = std::min(historyCount + 1, kHistorySize);
  portEXIT_CRITICAL(&dataMux);
}

Pose poseAt(int64_t timeUs) {
  Pose pose;
  portENTER_CRITICAL(&dataMux);
  for (size_t i = 1; i <= historyCount; ++i) {
    const Pose& candidate = history[(historyNext + kHistorySize - i) % kHistorySize];
    if (candidate.timeUs <= timeUs) {
      pose = candidate;
      break;
    }
  }
  portEXIT_CRITICAL(&dataMux);
  return pose;
}

bool sameSweep(const Pose& a, const Pose& b) {
  return a.mode != Idle && a.mode == b.mode && a.command == b.command
    && a.sweep == b.sweep && a.pitch == b.pitch;
}

EchoSample nearestEcho(const Pose& pose, int64_t sampleUs) {
  EchoSample nearest;
  int64_t best = 150000;
  portENTER_CRITICAL(&dataMux);
  for (const EchoSample& sample : echoHistory) {
    if (sample.pose.command != pose.command || sample.pose.timeUs == 0) {
      continue;
    }
    int64_t age = llabs(sampleUs - sample.pose.timeUs);
    if (!sameSweep(sample.pose, pose)) {
      age += 60000;
    }
    if (age < best) {
      nearest = sample;
      best = age;
    }
  }
  portEXIT_CRITICAL(&dataMux);
  return nearest;
}

void setHealth(Health state, uint8_t error = 0) {
  portENTER_CRITICAL(&dataMux);
  health = state;
  healthError = error;
  portEXIT_CRITICAL(&dataMux);
}

bool sensorReady() {
  portENTER_CRITICAL(&dataMux);
  bool ready = health == Ready;
  portEXIT_CRITICAL(&dataMux);
  return ready;
}

bool gotStationaryFrame(int64_t since) {
  portENTER_CRITICAL(&dataMux);
  bool gotFrame = lastStationaryFrameUs >= since;
  portEXIT_CRITICAL(&dataMux);
  return gotFrame;
}

int16_t yawCdeg(int steps) {
  return int16_t(lroundf(steps * (36000.0f / kHalfStepsPerTurn)));
}

class Motion {
 public:
  bool begin(int64_t now) {
    for (int pin : kMotorPins) {
      pinMode(pin, OUTPUT);
    }
    releaseCoils();
    constexpr int resolution = 13;
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    if (!ledcAttach(kServo, 50, resolution)) {
      return false;
    }
#else
    if (ledcSetup(kServoChannel, 50, resolution) <= 0) {
      return false;
    }
    ledcAttachPin(kServo, kServoChannel);
#endif
    writeServo();
    publish(now);
    return true;
  }

  void start(const Control& control, int64_t now) {
    releaseCoils();
    mode_ = control.mode;
    command_ = control.command;
    stepRadar_ = control.stepRadar;
    ++sweep_;
    direction_ = steps_ <= -kSectorLimit ? 1 : -1;
    sweepStartSteps_ = steps_;
    fullSweep_ = abs(steps_) == kSectorLimit;
    preparePitch(kServoBase, now);
  }

  void stop(int64_t now) {
    if (mode_ == Idle) {
      return;
    }
    releaseCoils();
    mode_ = Idle;
    command_ = 0;
    stepRadar_ = false;
    fullSweep_ = false;
    publish(now);
  }

  Mode mode() const { return mode_; }
  bool stepRadar() const { return stepRadar_; }

  void tick(int64_t now, bool echoPending) {
    if (mode_ == Idle) {
      return;
    }
    switch (phase_) {
      case Pitch:
        advancePitch(now);
        break;
      case Moving:
        advanceMotor(now);
        break;
      case Holding:
        if (!stopsForFrame()) {
          if (now >= nextPositionUs_) {
            nextPosition(now);
          }
        } else if (!settled_ && now >= stableAfterUs_) {
          settled_ = true;
          publish(now);
        } else if (settled_ && !echoPending &&
                   (gotStationaryFrame(stableAfterUs_) ||
                    now >= stableAfterUs_ + kScanCaptureTimeoutUs)) {
          nextPosition(now);
        }
        break;
    }
  }

 private:
  enum Phase { Pitch, Moving, Holding };
  static constexpr int kServoChannel = 0;
  Mode mode_ = Idle;
  Phase phase_ = Pitch;
  uint32_t command_ = 0;
  uint32_t sweep_ = 0;
  int steps_ = 0;
  int sweepStartSteps_ = 0;
  int estimatedSteps_ = 0;
  int direction_ = -1;
  int motorPhase_ = 0;
  int blockStepsLeft_ = 0;
  int blockStepCount_ = 0;
  bool stepRadar_ = false;
  bool fullSweep_ = false;
  bool engaged_ = false;
  bool settled_ = false;
  int servoAngle_ = kServoBase;
  int servoTarget_ = kServoBase;
  int64_t nextServoUs_ = 0;
  int64_t servoReadyUs_ = 0;
  int64_t nextStepUs_ = 0;
  int64_t nextPositionUs_ = 0;
  int64_t stableAfterUs_ = 0;

  bool stopsForFrame() const { return stepRadar_ || mode_ == Scan3d; }

  void publish(int64_t now) const {
    Pose pose;
    pose.timeUs = now;
    pose.command = command_;
    pose.sweep = sweep_;
    pose.steps = steps_;
    pose.yaw = yawCdeg(estimatedSteps_);
    pose.pitch = int16_t(lroundf((servoAngle_ - kServoBase) * kPitchScale * 100));
    pose.direction = direction_;
    pose.mode = mode_;
    pose.fullSweep = fullSweep_;
    pose.stepRadar = stepRadar_;
    pose.stationary = stopsForFrame() && phase_ == Holding && settled_;
    pose.usable = mode_ != Idle && phase_ != Pitch && engaged_ &&
      (!stopsForFrame() || pose.stationary);
    savePose(pose);
  }

  void writeServo() const {
    const int pulse = kServoMinUs + ((kServoMaxUs - kServoMinUs) * servoAngle_ + 90) / 180;
    const uint32_t duty = (pulse * (1u << 13) + 10000) / 20000;
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(kServo, duty);
#else
    ledcWrite(kServoChannel, duty);
#endif
  }

  void preparePitch(int target, int64_t now) {
    phase_ = Pitch;
    engaged_ = false;
    servoTarget_ = target;
    nextServoUs_ = now;
    servoReadyUs_ = now + kServoSettleUs;
    publish(now);
  }

  void advancePitch(int64_t now) {
    if (servoAngle_ != servoTarget_) {
      if (now >= nextServoUs_) {
        servoAngle_ += servoTarget_ > servoAngle_ ? 1 : -1;
        writeServo();
        nextServoUs_ = now + 20000;
        servoReadyUs_ = now + kServoSettleUs;
        publish(now);
      }
    } else if (now >= servoReadyUs_) {
      beginBlock(now);
    }
  }

  void releaseCoils() const {
    for (int pin : kMotorPins) {
      digitalWrite(pin, LOW);
    }
  }

  void beginBlock(int64_t now) {
    phase_ = Moving;
    settled_ = false;
    const int remaining = kSectorLimit - direction_ * steps_;
    const int toGrid = remaining % kStepsPerPosition;
    blockStepsLeft_ = toGrid ? toGrid : std::min(kStepsPerPosition, remaining);
    blockStepCount_ = blockStepsLeft_;
    nextStepUs_ = now;
    nextPositionUs_ = now + kRadarPositionUs;
    publish(now);
    advanceMotor(now);
  }

  void advanceMotor(int64_t now) {
    if (now < nextStepUs_) {
      return;
    }
    if (blockStepsLeft_ == 0) {
      releaseCoils();
      phase_ = Holding;
      stableAfterUs_ = now + kScanSettleUs;
      if (!stopsForFrame() && steps_ == direction_ * kSectorLimit) {
        nextPositionUs_ = std::max(nextPositionUs_, now + kRadarTurnPauseUs);
      }
      publish(now);
      return;
    }

    constexpr uint8_t phases[] = {1, 3, 2, 6, 4, 12, 8, 9};
    const int driveDirection = kReverseMotor ? -direction_ : direction_;
    motorPhase_ = (motorPhase_ + driveDirection + 8) % 8;
    for (size_t i = 0; i < 4; ++i) {
      digitalWrite(kMotorPins[i], (phases[motorPhase_] >> i) & 1);
    }
    steps_ += direction_;
    const int previous = estimatedSteps_;
    estimatedSteps_ = std::max(steps_ - kBacklashHalfWidthSteps,
                              std::min(estimatedSteps_, steps_ + kBacklashHalfWidthSteps));
    engaged_ = engaged_ || previous != estimatedSteps_;
    const int64_t interval = stepIntervalUs();
    --blockStepsLeft_;
    nextStepUs_ = stopsForFrame() ? now + interval : std::max(nextStepUs_ + interval, now + 1200);
    publish(now);
  }

  int64_t stepIntervalUs() const {
    const bool stop = stopsForFrame();
    const int rampSteps = stop ? kScanRampSteps : kRadarRampSteps;
    const int edge = stop ? std::min(blockStepCount_ - blockStepsLeft_, blockStepsLeft_ - 1) :
      std::min(abs(steps_ - sweepStartSteps_) - 1, kSectorLimit - direction_ * steps_);
    const int remaining = std::max(0, rampSteps - edge);
    const int64_t extra = stop ? kScanRampExtraUs : kRadarRampExtraUs;
    const int64_t cruise = stop ? kScanStepUs : kRadarStepUs;
    return cruise + extra * remaining * remaining / (rampSteps * rampSteps);
  }

  void nextPosition(int64_t now) {
    if (steps_ == direction_ * kSectorLimit) {
      direction_ = -direction_;
      ++sweep_;
      fullSweep_ = true;
      engaged_ = false;
      sweepStartSteps_ = steps_;
      if (mode_ == Scan3d) {
        preparePitch(servoAngle_ == kServoBase ? kServoBase + kServoTiltUp : kServoBase, now);
        return;
      }
    }
    beginBlock(now);
  }
};

portMUX_TYPE echoMux = portMUX_INITIALIZER_UNLOCKED;
bool listening = false;
int64_t riseUs = 0;
int64_t fallUs = 0;

void IRAM_ATTR onEcho() {
  const int64_t now = esp_timer_get_time();
  const bool high = digitalRead(kEcho) != LOW;
  portENTER_CRITICAL_ISR(&echoMux);
  if (listening) {
    if (high) {
      riseUs = now;
    } else if (riseUs != 0) {
      fallUs = now;
      listening = false;
    }
  }
  portEXIT_CRITICAL_ISR(&echoMux);
}

class Sonar {
 public:
  void begin() {
    pinMode(kTrig, OUTPUT);
    digitalWrite(kTrig, LOW);
    if (kEnableSonar) {
      pinMode(kEcho, INPUT);
      attachInterrupt(digitalPinToInterrupt(kEcho), onEcho, CHANGE);
    }
  }

  bool pending() const { return triggerUs_ != 0; }

  void tick(int64_t now, Mode mode) {
    if (!kEnableSonar) {
      return;
    }
    if (pending()) {
      finish(now);
      return;
    }
    if (mode == Idle || now < nextTriggerUs_) {
      return;
    }
    const Pose pose = poseAt(now);
    if (!pose.usable) {
      return;
    }
    triggerUs_ = now;
    nextTriggerUs_ = now + kSonarPeriodUs;
    portENTER_CRITICAL(&echoMux);
    riseUs = 0;
    fallUs = 0;
    listening = true;
    portEXIT_CRITICAL(&echoMux);
    digitalWrite(kTrig, HIGH);
    delayMicroseconds(10);
    digitalWrite(kTrig, LOW);
  }

 private:
  int64_t triggerUs_ = 0;
  int64_t nextTriggerUs_ = 0;

  void finish(int64_t now) {
    const bool expired = now >= triggerUs_ + kEchoTimeoutUs;
    portENTER_CRITICAL(&echoMux);
    const int64_t end = fallUs;
    const int64_t duration = end > riseUs ? end - riseUs : 0;
    if (expired) {
      listening = false;
    }
    portEXIT_CRITICAL(&echoMux);
    if (!expired && end == 0) {
      return;
    }
    EchoSample sample;
    sample.pose = poseAt(triggerUs_);
    sample.pose.timeUs = triggerUs_;
    const Pose endPose = poseAt(end ? end : now);
    if (sameSweep(sample.pose, endPose) && endPose.usable) {
      const int mm = lroundf(duration * kSoundMmPerUs * 0.5f);
      if (mm >= 20 && mm <= 4500) {
        sample.state = Echo;
        sample.mm = mm;
      } else {
        sample.state = Timeout;
      }
      portENTER_CRITICAL(&dataMux);
      echoHistory[echoNext] = sample;
      echoNext = (echoNext + 1) % 4;
      portEXIT_CRITICAL(&dataMux);
    }
    triggerUs_ = 0;
  }
};

Motion motion;
Sonar sonar;
bool motionEnabled = false;
Control requested{Idle, 0, false};
uint32_t movingCommand = 0;
int64_t lastCommandUs = 0;

constexpr uint32_t kWireChunk = 96;

uint8_t readI2c(void*, uint16_t reg, uint8_t* data, uint32_t size) {
  constexpr uint8_t address = VL53L8CX_DEFAULT_I2C_ADDRESS >> 1;
  for (uint32_t offset = 0; offset < size;) {
    const uint16_t at = reg + offset;
    const size_t count = std::min(kWireChunk, size - offset);
    Wire.beginTransmission(address);
    Wire.write(uint8_t(at >> 8));
    Wire.write(uint8_t(at));
    if (Wire.endTransmission(false) != 0 || Wire.requestFrom(address, count, true) != count) {
      memset(data, 0, size);
      return VL53L8CX_STATUS_ERROR;
    }
    for (size_t i = 0; i < count; ++i) {
      data[offset + i] = uint8_t(Wire.read());
    }
    offset += count;
  }
  return 0;
}

uint8_t writeI2c(void*, uint16_t reg, uint8_t* data, uint32_t size) {
  constexpr uint8_t address = VL53L8CX_DEFAULT_I2C_ADDRESS >> 1;
  for (uint32_t offset = 0; offset < size;) {
    const uint16_t at = reg + offset;
    const size_t count = std::min(kWireChunk, size - offset);
    Wire.beginTransmission(address);
    Wire.write(uint8_t(at >> 8));
    Wire.write(uint8_t(at));
    const size_t written = Wire.write(data + offset, count);
    if (Wire.endTransmission(true) != 0 || written != count) {
      return VL53L8CX_STATUS_ERROR;
    }
    offset += count;
  }
  return 0;
}

uint8_t waitI2c(void*, uint32_t ms) {
  delay(ms);
  return 0;
}

uint8_t startLidar(VL53L8CX_Configuration& sensor) {
  digitalWrite(kLpn, LOW);
  delay(12);
  digitalWrite(kLpn, HIGH);
  delay(20);
  if (!Wire.begin(kSda, kScl, kI2cHz)) {
    return VL53L8CX_STATUS_ERROR;
  }
  Wire.setTimeOut(20);
  memset(&sensor, 0, sizeof(sensor));
  sensor.platform.address = VL53L8CX_DEFAULT_I2C_ADDRESS;
  sensor.platform.Read = readI2c;
  sensor.platform.Write = writeI2c;
  sensor.platform.Wait = waitI2c;
  uint8_t alive = 0;
  uint8_t error = vl53l8cx_is_alive(&sensor, &alive);
  if (error || !alive) {
    return error ? error : VL53L8CX_STATUS_ERROR;
  }
  error = vl53l8cx_init(&sensor);
  if (!error) error = vl53l8cx_set_resolution(&sensor, VL53L8CX_RESOLUTION_8X8);
  if (!error) error = vl53l8cx_set_ranging_frequency_hz(&sensor, kLidarHz);
  if (!error) error = vl53l8cx_set_ranging_mode(&sensor, VL53L8CX_RANGING_MODE_AUTONOMOUS);
  if (!error) error = vl53l8cx_set_integration_time_ms(&sensor, kLidarIntegrationMs);
  if (!error) error = vl53l8cx_set_target_order(&sensor, VL53L8CX_TARGET_ORDER_STRONGEST);
  if (!error) error = vl53l8cx_start_ranging(&sensor);
  return error;
}

void publishMeasurement(const VL53L8CX_ResultsData& result, uint32_t seq,
                        int64_t readyUs, bool timely) {
  const Pose end = poseAt(readyUs);
  const Pose start = poseAt(readyUs - kLidarPoseWindowUs);
  int64_t sampleUs = readyUs - kLidarPoseWindowUs / 2;
  Pose mid = poseAt(sampleUs);
  const bool valid = timely && start.usable && mid.usable && end.usable &&
    sameSweep(start, mid) && sameSweep(mid, end) &&
    (mid.mode == Radar && !mid.stepRadar ? abs(end.yaw - start.yaw) <= kMaxRadarMotionCdeg :
                                         start.stationary && end.stationary && start.steps == end.steps);
  if (!sameSweep(mid, end)) {
    mid = end;
    sampleUs = readyUs;
  }
  if (mid.mode == Idle) {
    return;
  }
  Measurement frame{};
  frame.version = kVersion;
  frame.kind = kMeasurement;
  frame.boot = bootId;
  frame.command = mid.command;
  frame.sequence = seq;
  frame.sweep = mid.sweep;
  frame.timeUs = sampleUs;
  frame.steps = mid.steps;
  frame.yawCdeg = mid.yaw;
  frame.pitchCdeg = mid.pitch;
  frame.direction = mid.direction;
  frame.mode = mid.mode;
  frame.flags = (valid ? PoseValid : 0) | (mid.fullSweep ? FullSweep : 0) | (mid.stepRadar ? StepRadar : 0);

  if (valid && mid.stationary) {
    portENTER_CRITICAL(&dataMux);
    lastStationaryFrameUs = readyUs;
    portEXIT_CRITICAL(&dataMux);
  }
  const EchoSample echo = nearestEcho(mid, sampleUs);
  frame.sonarState = kEnableSonar ? Waiting : Off;
  if (echo.pose.timeUs > 0) {
    frame.sonarState = echo.state;
    frame.sonarMm = echo.mm;
    frame.sonarTimeUs = echo.pose.timeUs;
    frame.sonarYawCdeg = echo.pose.yaw;
    frame.sonarPitchCdeg = echo.pose.pitch;
    if (sameSweep(echo.pose, mid)) {
      frame.flags |= SonarSameSweep;
    }
  }
  for (size_t zone = 0; zone < 64; ++zone) {
    const size_t index = zone * VL53L8CX_NB_TARGET_PER_ZONE;
    frame.depthMm[zone] = result.distance_mm[index];
    frame.targetStatus[zone] = result.target_status[index];
  }
  xQueueOverwrite(frameQueue, &frame);
}

void lidarTask(void*) {
  static VL53L8CX_Configuration sensor;
  static VL53L8CX_ResultsData results;
  uint32_t sequence = 0;
  for (;;) {
    uint8_t error = startLidar(sensor);
    if (!error) {
      setHealth(Ready);
      int64_t lastNotReadyUs = 0;
      int64_t lastReadUs = esp_timer_get_time();
      uint8_t failedFrames = 0;
      while (failedFrames < 3) {
        uint8_t ready = 0;
        error = vl53l8cx_check_data_ready(&sensor, &ready);
        const int64_t now = esp_timer_get_time();
        if (error || now - lastReadUs > 500000) {
          if (!error) error = VL53L8CX_STATUS_TIMEOUT_ERROR;
          break;
        }
        if (ready) {
          const uint8_t count = sensor.streamcount;
          const bool timely = lastNotReadyUs != 0 && now - lastNotReadyUs <= kMaxReadyLatencyUs;
          error = vl53l8cx_get_ranging_data(&sensor, &results);
          lastReadUs = now;
          if (!error && sensor.streamcount == count) {
            ++sequence;
            publishMeasurement(results, sequence, now, timely);
            failedFrames = 0;
          } else {
            ++failedFrames;
            if (!error) error = VL53L8CX_STATUS_CORRUPTED_FRAME;
          }
        } else {
          lastNotReadyUs = now;
        }
        delay(1);
      }
    }
    setHealth(LidarError, error);
    Wire.end();
    delay(1100);
  }
}

template <typename Payload>
void sendPacket(const Payload& payload) {
  uint8_t raw[sizeof(payload) + 2];
  memcpy(raw, &payload, sizeof(payload));
  const uint16_t crc = crc16(raw, sizeof(payload));
  raw[sizeof(payload)] = uint8_t(crc);
  raw[sizeof(payload) + 1] = uint8_t(crc >> 8);
  uint8_t encoded[sizeof(raw) + sizeof(raw) / 254 + 3];
  encoded[0] = 0;
  const size_t size = encodeCobs(raw, sizeof(raw), encoded + 1);
  encoded[size + 1] = 0;
  Serial.write(encoded, size + 2);
}

void receiveCommand(const char* line) {
  static uint32_t stepCommand = 0;
  if (strcmp(line, "STOP") == 0) {
    stepCommand = 0;
    Control control{Idle, 0, false};
    xQueueOverwrite(controlQueue, &control);
    return;
  }
  Mode mode;
  const char* id;
  if (strncmp(line, "MODE:RADAR ", 11) == 0) {
    mode = Radar;
    id = line + 11;
  } else if (strncmp(line, "MODE:SCAN3D ", 12) == 0) {
    mode = Scan3d;
    id = line + 12;
  } else if (strncmp(line, "RADAR:STEP ", 11) == 0) {
    mode = Idle;
    id = line + 11;
  } else {
    return;
  }
  char* end;
  const unsigned long number = strtoul(id, &end, 10);
  if (end != id && *end == '\0' && number != 0) {
    if (mode == Idle) {
      stepCommand = uint32_t(number);
      return;
    }
    Control control{mode, uint32_t(number), mode == Radar && number == stepCommand};
    xQueueOverwrite(controlQueue, &control);
  }
}

void usbTask(void*) {
  char line[40];
  size_t used = 0;
  bool overflow = false;
  int64_t nextStatusUs = 0;
  for (;;) {
    for (unsigned budget = 0; budget < 128 && Serial.available() > 0; ++budget) {
      const int c = Serial.read();
      if (c == '\n') {
        if (!overflow) {
          line[used] = '\0';
          receiveCommand(line);
        }
        used = 0;
        overflow = false;
      } else if (c != '\r') {
        if (used + 1 < sizeof(line)) {
          line[used++] = char(c);
        } else {
          overflow = true;
        }
      }
    }
    const int64_t now = esp_timer_get_time();
    if (now >= nextStatusUs) {
      const Pose pose = poseAt(now);
      Status status{kVersion, kStatus, bootId, pose.command, pose.mode, 0, kEnableSonar, 0};
      portENTER_CRITICAL(&dataMux);
      status.health = health;
      status.error = healthError;
      portEXIT_CRITICAL(&dataMux);
      sendPacket(status);
      nextStatusUs = now + 250000;
    }
    Measurement frame;
    if (xQueueReceive(frameQueue, &frame, 0) == pdTRUE) {
      sendPacket(frame);
    }
    delay(2);
  }
}
}

void setup() {
  pinMode(kLpn, OUTPUT);
  digitalWrite(kLpn, LOW);
  sonar.begin();
#if ARDUINO_USB_CDC_ON_BOOT && ARDUINO_USB_MODE
  Serial.setTxBufferSize(1024);
  Serial.setTxTimeoutMs(15);
#endif
  Serial.begin(115200);
  bootId = esp_random();
  controlQueue = xQueueCreate(1, sizeof(Control));
  frameQueue = xQueueCreate(1, sizeof(Measurement));
  const bool servoOk = motion.begin(esp_timer_get_time());
  if (!controlQueue || !frameQueue) {
    setHealth(TaskError);
    return;
  }
  if (xTaskCreate(usbTask, "scanner usb", 4096, nullptr, 2, nullptr) != pdPASS) {
    setHealth(TaskError);
    return;
  }
  if (!servoOk) {
    setHealth(ServoError);
    return;
  }
  motionEnabled = xTaskCreate(lidarTask, "scanner lidar", 6144, nullptr, 2, nullptr) == pdPASS;
  if (!motionEnabled) {
    setHealth(TaskError);
  }
}

void loop() {
  if (motionEnabled) {
    const int64_t now = esp_timer_get_time();
    if (xQueueReceive(controlQueue, &requested, 0) == pdTRUE) {
      lastCommandUs = now;
    }
    if (requested.mode == Idle || now - lastCommandUs >= kLinkTimeoutUs || !sensorReady()) {
      motion.stop(now);
      movingCommand = 0;
    } else if (movingCommand != requested.command || motion.mode() != requested.mode ||
               motion.stepRadar() != requested.stepRadar) {
      motion.start(requested, now);
      movingCommand = requested.command;
    }
    motion.tick(now, sonar.pending());
    sonar.tick(now, motion.mode());
  }
  delay(1);
}

