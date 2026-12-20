/*
  Scientific Vibration Analyzer - Arduino Firmware v6.3
  Board  : Arduino Nano 33 BLE Sense Rev2
  Sensor : BMI270
  Link   : USB Serial
  Library: Arduino_BMI270_BMM150

  v6.3 FIX
  --------
  v6.2 correctly configured ACC/GYR at nominal 200 Hz but omitted the
  BMI270 DRDY interrupt-pin configuration/mapping. Therefore the loop never
  observed ACC/GYR data-ready status and transmitted zero D packets.

  v6.3 restores the same interrupt configuration used by Arduino's official
  BoschSensorClass::configure_sensor():

      bmi2_set_int_pin_config(...)
      bmi2_map_data_int(BMI2_DRDY_INT, BMI2_INT1, ...)

  Acquisition remains FIFO-free:
      - wait until ACC + GYR DRDY bits have both been observed
      - ONE bmi2_get_sensor_data() call reads the paired sample
      - assign a monotonic sample index
      - transmit compact ASCII packet

  Scientific FFT time base:
      t = sample_index / BMI270_ODR_readback

  capture_us is diagnostic only.

  Packet:
      D,index,capture_us,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps
*/

#include <Arduino.h>
#include <Wire.h>
#include <Arduino_BMI270_BMM150.h>

static const uint32_t SERIAL_BAUD = 460800;

static const int32_t ACC_LSB_PER_G = 8192;
static const int32_t GYR_MDPS_NUM = 125000;
static const int32_t GYR_MDPS_DEN = 2048;

static const uint32_t LATE_EVENT_THRESHOLD_US = 7500;

class ScientificBMI270 : public BoschSensorClass {
public:
  ScientificBMI270(TwoWire& wire = Wire1)
    : BoschSensorClass(wire), dev_(nullptr) {}

  float accelRateHz() { return accelerationSampleRate(); }
  float gyroRateHz()  { return gyroscopeSampleRate(); }

  int8_t getStatus(uint16_t *status) {
    if (!dev_) return BMI2_E_NULL_PTR;
    return bmi2_get_int_status(status, dev_);
  }

  int8_t readPairedRaw(struct bmi2_sens_data *data) {
    if (!dev_) return BMI2_E_NULL_PTR;
    return bmi2_get_sensor_data(data, dev_);
  }

protected:
  int8_t configure_sensor(struct bmi2_dev *dev) override {
    dev_ = dev;

    int8_t rslt;
    uint8_t sens_list[2] = { BMI2_ACCEL, BMI2_GYRO };

    // IMPORTANT: this block was missing in v6.2.
    struct bmi2_int_pin_config int_pin_cfg;
    memset(&int_pin_cfg, 0, sizeof(int_pin_cfg));

    int_pin_cfg.pin_type = BMI2_INT1;
    int_pin_cfg.int_latch = BMI2_INT_NON_LATCH;
    int_pin_cfg.pin_cfg[0].lvl = BMI2_INT_ACTIVE_HIGH;
    int_pin_cfg.pin_cfg[0].od = BMI2_INT_PUSH_PULL;
    int_pin_cfg.pin_cfg[0].output_en = BMI2_INT_OUTPUT_ENABLE;
    int_pin_cfg.pin_cfg[0].input_en = BMI2_INT_INPUT_DISABLE;

    struct bmi2_sens_config cfg[2];
    memset(cfg, 0, sizeof(cfg));

    cfg[0].type = BMI2_ACCEL;
    cfg[0].cfg.acc.bwp = BMI2_ACC_OSR2_AVG2;
    cfg[0].cfg.acc.odr = BMI2_ACC_ODR_200HZ;
    cfg[0].cfg.acc.filter_perf = BMI2_PERF_OPT_MODE;
    cfg[0].cfg.acc.range = BMI2_ACC_RANGE_4G;

    cfg[1].type = BMI2_GYRO;
    cfg[1].cfg.gyr.filter_perf = BMI2_PERF_OPT_MODE;
    cfg[1].cfg.gyr.bwp = BMI2_GYR_OSR2_MODE;
    cfg[1].cfg.gyr.odr = BMI2_GYR_ODR_200HZ;
    cfg[1].cfg.gyr.range = BMI2_GYR_RANGE_2000;
    cfg[1].cfg.gyr.ois_range = BMI2_GYR_OIS_2000;

    // Same DRDY mapping used by Arduino's official BMI270 configuration.
    rslt = bmi2_set_int_pin_config(&int_pin_cfg, dev);
    if (rslt != BMI2_OK) return rslt;

    rslt = bmi2_map_data_int(BMI2_DRDY_INT, BMI2_INT1, dev);
    if (rslt != BMI2_OK) return rslt;

    rslt = bmi2_set_sensor_config(cfg, 2, dev);
    if (rslt != BMI2_OK) return rslt;

    rslt = bmi2_sensor_enable(sens_list, 2, dev);
    return rslt;
  }

private:
  struct bmi2_dev *dev_;
};

ScientificBMI270 VIMU(Wire1);

bool streaming = false;
uint16_t pendingReady = 0;

uint32_t sampleIndex = 0;
uint32_t samplesSent = 0;
uint32_t readErrors = 0;
uint32_t statusErrors = 0;
uint32_t lateEvents = 0;

float accOdrHz = 0.0f;
float gyrOdrHz = 0.0f;

uint32_t previousCaptureUs = 0;
bool havePreviousCapture = false;

uint32_t minDtUs = 0xFFFFFFFFUL;
uint32_t maxDtUs = 0;
uint64_t sumDtUs = 0;
uint32_t dtCount = 0;

static void appendUInt(char *&p, uint32_t value) {
  char tmp[11];
  uint8_t n = 0;
  do {
    tmp[n++] = char('0' + (value % 10));
    value /= 10;
  } while (value && n < sizeof(tmp));

  while (n) *p++ = tmp[--n];
}

static void appendSignedFixed(
    char *&p, int32_t scaled, uint32_t scale, uint8_t decimals)
{
  int64_t v = scaled;
  if (v < 0) {
    *p++ = '-';
    v = -v;
  }

  uint32_t u = (uint32_t)v;
  appendUInt(p, u / scale);
  *p++ = '.';

  uint32_t frac = u % scale;
  uint32_t div = scale / 10;

  for (uint8_t i = 0; i < decimals; ++i) {
    uint8_t digit = (uint8_t)(frac / div);
    *p++ = char('0' + digit);
    frac %= div;
    if (div > 1) div /= 10;
  }
}

static inline int32_t rawAccToMicroG(int16_t raw) {
  return (int32_t)(((int64_t)raw * 1000000LL) / ACC_LSB_PER_G);
}

static inline int32_t rawGyroToMilliDps(int16_t raw) {
  return (int32_t)(((int64_t)raw * GYR_MDPS_NUM) / GYR_MDPS_DEN);
}

static size_t buildPacket(
    char *dst,
    uint32_t index,
    uint32_t captureUs,
    const struct bmi2_sens_data &s)
{
  char *p = dst;

  // Match Arduino Nano 33 BLE Sense Rev2 library axis convention.
  int16_t axRaw = (int16_t)(-s.acc.y);
  int16_t ayRaw = (int16_t)(-s.acc.x);
  int16_t azRaw = s.acc.z;

  int16_t gxRaw = (int16_t)(-s.gyr.y);
  int16_t gyRaw = (int16_t)(-s.gyr.x);
  int16_t gzRaw = s.gyr.z;

  *p++ = 'D'; *p++ = ',';
  appendUInt(p, index); *p++ = ',';
  appendUInt(p, captureUs); *p++ = ',';

  appendSignedFixed(p, rawAccToMicroG(axRaw), 1000000UL, 6); *p++ = ',';
  appendSignedFixed(p, rawAccToMicroG(ayRaw), 1000000UL, 6); *p++ = ',';
  appendSignedFixed(p, rawAccToMicroG(azRaw), 1000000UL, 6); *p++ = ',';

  appendSignedFixed(p, rawGyroToMilliDps(gxRaw), 1000UL, 3); *p++ = ',';
  appendSignedFixed(p, rawGyroToMilliDps(gyRaw), 1000UL, 3); *p++ = ',';
  appendSignedFixed(p, rawGyroToMilliDps(gzRaw), 1000UL, 3);

  *p++ = '\n';
  return (size_t)(p - dst);
}

char packetBuffer[160];

void resetScientificState() {
  sampleIndex = 0;
  samplesSent = 0;
  readErrors = 0;
  statusErrors = 0;
  lateEvents = 0;
  pendingReady = 0;

  previousCaptureUs = 0;
  havePreviousCapture = false;

  minDtUs = 0xFFFFFFFFUL;
  maxDtUs = 0;
  sumDtUs = 0;
  dtCount = 0;
}

void printConfig() {
  Serial.print("#CFG,ACC_ODR_HZ=");
  Serial.print(accOdrHz, 4);
  Serial.print(",GYR_ODR_HZ=");
  Serial.print(gyrOdrHz, 4);
  Serial.print(",BAUD=");
  Serial.print(SERIAL_BAUD);
  Serial.print(",MODE=PAIRED_DRDY_MAPPED_NO_FIFO");
  Serial.print(",PACKET_FORMAT=D,index,capture_us,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps");
  Serial.print(",SAMPLES=");
  Serial.print(samplesSent);
  Serial.print(",READ_ERRORS=");
  Serial.print(readErrors);
  Serial.print(",STATUS_ERRORS=");
  Serial.print(statusErrors);
  Serial.print(",LATE_EVENTS=");
  Serial.println(lateEvents);
}

void printStats() {
  uint32_t meanDt = (dtCount > 0)
      ? (uint32_t)(sumDtUs / dtCount)
      : 0;

  Serial.print("#STAT,SAMPLES=");
  Serial.print(samplesSent);
  Serial.print(",READ_ERRORS=");
  Serial.print(readErrors);
  Serial.print(",STATUS_ERRORS=");
  Serial.print(statusErrors);
  Serial.print(",LATE_EVENTS=");
  Serial.print(lateEvents);
  Serial.print(",MIN_DT_US=");
  Serial.print((dtCount > 0) ? minDtUs : 0);
  Serial.print(",MAX_DT_US=");
  Serial.print(maxDtUs);
  Serial.print(",MEAN_DT_US=");
  Serial.println(meanDt);
}

void handleCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();

  if (cmd == "PING") {
    Serial.println("#PONG");
  }
  else if (cmd == "INFO") {
    printConfig();
  }
  else if (cmd == "STOP") {
    streaming = false;
    Serial.println("#STREAM,OFF");
  }
  else if (cmd == "RESET_INDEX") {
    streaming = false;
    resetScientificState();
    Serial.println("#INDEX,RESET");
  }
  else if (cmd == "START") {
    pendingReady = 0;
    streaming = true;
    Serial.println("#STREAM,ON");
  }
}

void setup() {
  Serial.begin(SERIAL_BAUD);

  uint32_t t0 = millis();
  while (!Serial && (millis() - t0 < 3000)) {
    delay(10);
  }

  Wire1.begin();
  Wire1.setClock(400000);

  if (!VIMU.begin(BOSCH_ACCELEROMETER_ONLY)) {
    Serial.println("#FATAL,BMI270_INIT_FAILED");
    while (1) delay(1000);
  }

  accOdrHz = VIMU.accelRateHz();
  gyrOdrHz = VIMU.gyroRateHz();

  resetScientificState();

  Serial.println("#READY,NANO33BLE_SENSE_REV2_VIBRATION_ANALYZER_V6_3");
  printConfig();

  if (fabs(accOdrHz - gyrOdrHz) > 0.5f) {
    Serial.println("#WARNING,ACC_GYR_ODR_MISMATCH");
  }

  if (accOdrHz < 190.0f || accOdrHz > 210.0f) {
    Serial.println("#WARNING,ACC_ODR_NOT_NEAR_200HZ");
  }
}

void loop() {
  while (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    handleCommand(cmd);
  }

  if (!streaming) {
    delayMicroseconds(200);
    return;
  }

  uint16_t status = 0;
  int8_t rslt = VIMU.getStatus(&status);

  if (rslt != BMI2_OK) {
    statusErrors++;
    delayMicroseconds(100);
    return;
  }

  // Preserve status bits across successive status reads.
  pendingReady |= status;

  const uint16_t required =
      BMI2_ACC_DRDY_INT_MASK |
      BMI2_GYR_DRDY_INT_MASK;

  if ((pendingReady & required) != required) {
    delayMicroseconds(100);
    return;
  }

  struct bmi2_sens_data data;
  memset(&data, 0, sizeof(data));

  rslt = VIMU.readPairedRaw(&data);

  if (rslt != BMI2_OK) {
    readErrors++;
    pendingReady &= ~required;
    return;
  }

  pendingReady &= ~required;

  uint32_t captureUs = micros();

  if (havePreviousCapture) {
    uint32_t dt = captureUs - previousCaptureUs;

    if (dt < minDtUs) minDtUs = dt;
    if (dt > maxDtUs) maxDtUs = dt;

    sumDtUs += dt;
    dtCount++;

    if (dt > LATE_EVENT_THRESHOLD_US) {
      lateEvents++;
    }
  }

  previousCaptureUs = captureUs;
  havePreviousCapture = true;

  size_t n = buildPacket(
      packetBuffer,
      sampleIndex++,
      captureUs,
      data);

  Serial.write((const uint8_t *)packetBuffer, n);
  samplesSent++;

  if ((samplesSent % 200UL) == 0) {
    printStats();
  }
}
