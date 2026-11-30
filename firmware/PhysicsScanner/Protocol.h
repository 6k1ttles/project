#pragma once
#include <stddef.h>
#include <stdint.h>

namespace protocol {
constexpr uint8_t kVersion = 1;
constexpr uint8_t kMeasurement = 1;
constexpr uint8_t kStatus = 2;

enum Mode : uint8_t { Idle, Radar, Scan3d };
enum Health : uint8_t { Starting, Ready, LidarError, ServoError, TaskError };
enum SonarState : uint8_t { Off, Waiting, Timeout, Echo };
enum Flags : uint8_t { PoseValid = 1, FullSweep = 2, SonarSameSweep = 4, StepRadar = 8 };

struct __attribute__((packed)) Measurement {
  uint8_t version;
  uint8_t kind;
  uint32_t boot;
  uint32_t command;
  uint32_t sequence;
  uint32_t sweep;
  uint64_t timeUs;
  int16_t steps;
  int16_t yawCdeg;
  int16_t pitchCdeg;
  int8_t direction;
  uint8_t mode;
  uint8_t flags;
  uint8_t sonarState;
  uint16_t sonarMm;
  uint64_t sonarTimeUs;
  int16_t sonarYawCdeg;
  int16_t sonarPitchCdeg;
  int16_t depthMm[64];
  uint8_t targetStatus[64];
};

struct __attribute__((packed)) Status {
  uint8_t version;
  uint8_t kind;
  uint32_t boot;
  uint32_t command;
  uint8_t mode;
  uint8_t health;
  uint8_t sonarEnabled;
  uint8_t error;
};

static_assert(sizeof(Measurement) == 242, "Unexpected measurement layout");
static_assert(sizeof(Status) == 14, "Unexpected status layout");

inline uint16_t crc16(const uint8_t* data, size_t size) {
  uint16_t crc = 0xffff;
  for (size_t i = 0; i < size; ++i) {
    crc ^= uint16_t(data[i]) << 8;
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
    }
  }
  return crc;
}

inline size_t encodeCobs(const uint8_t* data, size_t size, uint8_t* encoded) {
  size_t codeIndex = 0;
  size_t length = 1;
  uint8_t code = 1;
  for (size_t i = 0; i < size; ++i) {
    if (data[i] != 0) {
      encoded[length++] = data[i];
      ++code;
      if (code != 0xff) {
        continue;
      }
    }
    encoded[codeIndex] = code;
    codeIndex = length++;
    code = 1;
  }
  encoded[codeIndex] = code;
  return length;
}
}

