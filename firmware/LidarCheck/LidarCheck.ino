#include <Wire.h>
#include <vl53l8cx.h>
#include <algorithm>
#include <cstring>

constexpr int kSda = 8;
constexpr int kScl = 9;
constexpr int kLpn = 7;
constexpr uint32_t kI2cHz = 400000;
constexpr uint8_t kAddress = VL53L8CX_DEFAULT_I2C_ADDRESS >> 1;
constexpr uint32_t kChunk = 96;

VL53L8CX_Configuration lidar{};
VL53L8CX_ResultsData result{};
const char* startupError = nullptr;
int startupCode = 0;
uint32_t frameCount = 0;
uint32_t lastFrameMs = 0;
uint32_t lastPrintMs = 0;

uint8_t readI2c(void*, uint16_t reg, uint8_t* data, uint32_t size) {
  for (uint32_t offset = 0; offset < size;) {
    const uint16_t address = reg + offset;
    const size_t count = std::min(kChunk, size - offset);
    Wire.beginTransmission(kAddress);
    Wire.write(uint8_t(address >> 8));
    Wire.write(uint8_t(address));
    if (Wire.endTransmission(false) || Wire.requestFrom(kAddress, count, true) != count) {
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
  for (uint32_t offset = 0; offset < size;) {
    const uint16_t address = reg + offset;
    const size_t count = std::min(kChunk, size - offset);
    Wire.beginTransmission(kAddress);
    Wire.write(uint8_t(address >> 8));
    Wire.write(uint8_t(address));
    const size_t written = Wire.write(data + offset, count);
    if (Wire.endTransmission(true) || written != count) {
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

bool ok(const char* stage, int code) {
  if (code != 0) {
    startupError = stage;
    startupCode = code;
  }
  return code == 0;
}

void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println("\nVL53L8CX check | SDA=8 SCL=9 LPn=7");

  pinMode(kLpn, OUTPUT);
  digitalWrite(kLpn, LOW);
  delay(15);
  digitalWrite(kLpn, HIGH);
  delay(25);
  if (!ok("Wire.begin", Wire.begin(kSda, kScl, kI2cHz) ? 0 : 1)) return;
  Wire.setTimeOut(20);
  Wire.beginTransmission(kAddress);
  if (!ok("I2C ACK at 0x29", Wire.endTransmission(true))) return;
  Serial.println("I2C OK | 0x29");

  lidar.platform.address = VL53L8CX_DEFAULT_I2C_ADDRESS;
  lidar.platform.Read = readI2c;
  lidar.platform.Write = writeI2c;
  lidar.platform.Wait = waitI2c;
  uint8_t alive = 0;
  if (!ok("read chip ID", vl53l8cx_is_alive(&lidar, &alive)) ||
      !ok("wrong chip ID", alive ? 0 : 1)) return;
  Serial.println("VL53L8CX ID OK | loading firmware");
  if (!ok("init", vl53l8cx_init(&lidar)) ||
      !ok("set 8x8", vl53l8cx_set_resolution(&lidar, VL53L8CX_RESOLUTION_8X8)) ||
      !ok("set 10 Hz", vl53l8cx_set_ranging_frequency_hz(&lidar, 10)) ||
      !ok("set autonomous", vl53l8cx_set_ranging_mode(&lidar, VL53L8CX_RANGING_MODE_AUTONOMOUS)) ||
      !ok("set integration time", vl53l8cx_set_integration_time_ms(&lidar, 5)) ||
      !ok("start ranging", vl53l8cx_start_ranging(&lidar))) return;
  Serial.println("RANGING OK | mm[status], valid status is 5");
  lastFrameMs = millis();
}

void loop() {
  if (startupError != nullptr) {
    Serial.printf("ERROR %s | code=%d | press RESET to retry\n", startupError, startupCode);
    delay(1000);
    return;
  }

  uint8_t ready = 0;
  const uint8_t pollStatus = vl53l8cx_check_data_ready(&lidar, &ready);
  if (pollStatus) {
    Serial.printf("ERROR data ready | code=%u\n", unsigned(pollStatus));
    delay(500);
    return;
  }
  const uint32_t now = millis();
  if (!ready) {
    if (now - lastFrameMs >= 1500 && now - lastPrintMs >= 1000) {
      Serial.println("WAIT | no new frame");
      lastPrintMs = now;
    }
    delay(10);
    return;
  }

  const uint8_t readStatus = vl53l8cx_get_ranging_data(&lidar, &result);
  if (readStatus) {
    Serial.printf("ERROR read frame | code=%u\n", unsigned(readStatus));
    delay(200);
    return;
  }
  lastFrameMs = now;
  ++frameCount;
  if (now - lastPrintMs < 500) return;
  lastPrintMs = now;
  unsigned valid = 0;
  for (int zone = 0; zone < 64; ++zone) {
    const int index = zone * VL53L8CX_NB_TARGET_PER_ZONE;
    valid += result.target_status[index] == 5;
  }
  Serial.printf("\nFRAME %lu | status 5: %u/64\n", (unsigned long)frameCount, valid);
  for (int zone = 0; zone < 64; ++zone) {
    const int index = zone * VL53L8CX_NB_TARGET_PER_ZONE;
    Serial.printf("%4d[%3u]%c", int(result.distance_mm[index]),
                  unsigned(result.target_status[index]), zone % 8 == 7 ? '\n' : ' ');
  }
}

