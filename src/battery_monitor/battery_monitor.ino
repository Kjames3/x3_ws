// Teensy 4.1 battery monitor: 2 x NERMAK 12.8 V 10 Ah LiFePO4 in parallel.
// INA226 on Wire1 (SDA 17 / SCL 16), ILI9341 on SPI (CS 8 / DC 10 / RESET 9,
// the X3_Carrier_RevH board; the hand-wired build used 10 / 9 / 8 and Serial1).
//
// SoC = coulomb counting, corrected by three anchors taken from the datasheet:
//   1. FULL:  charging, V >= 14.3 and taper current < 0.05C  -> 100 %
//   2. REST:  |I| < 0.15 A for 30 min -> OCV table lookup. The curve is flat
//             between ~30 and 90 % (13.03-13.32 V, ~3 mV per %), so mid-range
//             OCV only nudges the estimate; the steep ends snap it.
//   3. EMPTY: under load, V < 11.8 V is past the discharge knee at every rate
//             on the datasheet curve -> cap at 3 %.
// Serial CSV (4 Hz) on USB and on Serial8 (TX8 pin 35 -> AGX header UART RX, RX8 pin 34,
// common GND): pct,volts,amps,ah_remaining,state
#include <Wire.h>
#include <INA226.h>
#include <ILI9341_t3.h>
#include <EEPROM.h>

const float CAPACITY_AH  = 20.0;    // 2 x 10 Ah in parallel
const float SHUNT_OHMS   = 0.002;   // R002
const float FULL_V       = 14.3;    // charger CV is 14.6; curve turns vertical above 14.2
const float FULL_I       = 1.0;     // 0.05C taper on 20 Ah = "full"
const float EMPTY_V      = 11.8;    // loaded voltage past the knee
const float REST_I       = 0.15;    // below this the pack counts as resting
const uint32_t REST_MS   = 30UL * 60 * 1000;  // LiFePO4 needs ~30 min to relax
const float CURRENT_SIGN = +1.0;    // set to -1.0 if discharge reads negative

// Open-circuit voltage vs SoC, read off the datasheet "OCV vs SOC%" plot.
const float OCV_V[]   = {12.00, 12.40, 12.70, 12.90, 13.03, 13.12, 13.18, 13.23, 13.27, 13.30, 13.32, 13.34};
const float OCV_PCT[] = {    5,     7,    10,    20,    30,    40,    50,    60,    70,    80,    90,   100};
const int   OCV_N     = sizeof(OCV_V) / sizeof(OCV_V[0]);

INA226 ina(0x40, &Wire1);

// Pin 10 is a hardware chip select, so ILI9341_t3 hands DC to the SPI block
// there. On the Teensy 4.1 that path loses track of the frame size (register
// says 16 bit, the library's copy says 8) and hangs forever while drawing text.
// Drive DC as a plain output instead, as the library does on any other pin.
class CarrierTft : public ILI9341_t3 {
 public:
  using ILI9341_t3::ILI9341_t3;
  void beginPlainDc() {
    begin();
    pinMode(_dc, OUTPUT);
    _dcport = portOutputRegister(_dc);
    _dcpinmask = digitalPinToBitMask(_dc);
    DIRECT_WRITE_HIGH(_dcport, _dcpinmask);
    _tcr_dc_assert = LPSPI_TCR_PCS(0);
    _tcr_dc_not_assert = LPSPI_TCR_PCS(1);
    maybeUpdateTCR(_tcr_dc_not_assert | LPSPI_TCR_FRAMESZ(7));
  }
};
CarrierTft tft(8, 10, 9);   // CS, DC, RESET

const uint32_t EE_MAGIC = 0xBA77E001;
struct Saved { uint32_t magic; float ah; };

float ahRemaining;
uint32_t lastMs, lastSaveMs, restStartMs;
bool restAnchored = false;
float lastSavedAh;
const char *state = "IDLE";
const char *lastState = "";

float ocvToPct(float v) {
  if (v <= OCV_V[0]) return v < 11.5 ? 0 : OCV_PCT[0];
  if (v >= OCV_V[OCV_N - 1]) return 100;
  for (int k = 1; k < OCV_N; k++) {
    if (v < OCV_V[k]) {
      float t = (v - OCV_V[k - 1]) / (OCV_V[k] - OCV_V[k - 1]);
      return OCV_PCT[k - 1] + t * (OCV_PCT[k] - OCV_PCT[k - 1]);
    }
  }
  return 100;
}

void saveAh() {
  Saved s = {EE_MAGIC, ahRemaining};
  EEPROM.put(0, s);
  lastSavedAh = ahRemaining;
  lastSaveMs = millis();
  Saved chk;
  EEPROM.get(0, chk);
  Serial.printf("# saved %.3f Ah, read back %.3f %s\n", ahRemaining, chk.ah,
                (chk.magic == EE_MAGIC && chk.ah == ahRemaining) ? "OK" : "MISMATCH");
}

void setup() {
  Serial.begin(115200);
  Serial8.begin(115200);   // to AGX 40-pin UART
  Wire1.begin();

  if (!ina.begin()) Serial.println("# INA226 not found!");
  ina.setMaxCurrentShunt(20.0, SHUNT_OHMS);
  ina.setAverage(INA226_64_SAMPLES);

  // Allow the separately powered panel to settle before its hardware reset.
  delay(250);
  tft.setClock(8000000);  // Conservative SPI rate for jumper wiring.
  tft.beginPlainDc();
  tft.setRotation(3);
  tft.fillScreen(ILI9341_BLACK);
  tft.drawRect(20, 82, 272, 24, ILI9341_WHITE);
  tft.fillRect(292, 88, 8, 12, ILI9341_WHITE);

  Saved s;
  EEPROM.get(0, s);
  float v0 = ina.getBusVoltage();
  float i0 = CURRENT_SIGN * ina.getCurrent();
  // Trust the saved count. Do NOT re-anchor from voltage at boot: right after
  // charging the pack sits ~13.3-13.4 V for an hour (surface charge), which the
  // OCV table reads as 80-100 % whatever the real charge is. The 30-min rest
  // anchor in loop() handles voltage correction once the pack has relaxed.
  bool restored = s.magic == EE_MAGIC && !isnan(s.ah) && s.ah >= 0 && s.ah <= CAPACITY_AH;
  if (restored) {
    ahRemaining = s.ah;
  } else {
    ahRemaining = CAPACITY_AH * ocvToPct(v0) / 100.0;   // first boot only
  }
  lastSavedAh = ahRemaining;
  lastMs = restStartMs = lastSaveMs = millis();
  Serial.printf("# boot: %s %.1f%% (v0 %.3f V, i0 %+.3f A)\n",
                restored ? "restored" : "OCV guess", 100.0 * ahRemaining / CAPACITY_AH, v0, i0);
  Serial.println("# pct,volts,amps,ah_remaining,state");
}

// Cache the padded text so a shorter value clears the previous characters.
void drawChangedText(int x, int y, int size, const char *text, char *previous) {
  if (strcmp(text, previous) == 0) return;
  tft.setTextColor(ILI9341_WHITE, ILI9341_BLACK);
  tft.setTextSize(size);
  tft.setCursor(x, y);
  tft.print(text);
  strcpy(previous, text);
}

// Display-only commands share Serial8 with outbound battery telemetry. USB
// accepts the same commands for a bench test without the AGX.
static char activity[8], ssid[33], ip[16];
static uint32_t activityMs, elapsedSeconds, imageCount, poseCount, lastUpdate;
static char activityHint[12];
static bool received = false;

void receiveDisplayLine(char *line, uint32_t now) {
  if (strncmp(line, "NET\t", 4) == 0) {
    char *separator = strchr(line + 4, '\t');
    if (separator) {
      *separator = '\0';
      snprintf(ssid, sizeof(ssid), "%.32s", line + 4);
      snprintf(ip, sizeof(ip), "%.15s", separator + 1);
      lastUpdate = now;
      received = true;
    }
    return;
  }
  char kind[8], hint[12], extra;
  unsigned long elapsed, count, poses;
  if (sscanf(line, "ACT %7s %lu %lu %lu %11s %c", kind, &elapsed, &count, &poses, hint, &extra) != 5) return;
  if (strcmp(kind, "BAG") && strcmp(kind, "CAL") && strcmp(kind, "PAIR") &&
      strcmp(kind, "SAVED") && strcmp(kind, "ERROR")) return;
  strcpy(activity, kind);
  activityMs = now;
  elapsedSeconds = elapsed;
  imageCount = count;
  poseCount = poses;
  strcpy(activityHint, hint);
}

void pollDisplayInput(Stream &port, char *line, size_t &length, uint32_t now) {
  for (int budget = 128; budget > 0 && port.available(); --budget) {
    char c = port.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (length < 64) {
        line[length] = '\0';
        receiveDisplayLine(line, now);
      }
      length = 0;
    } else if (length < 64) {
      line[length++] = c;
    }
  }
}

void updateWifiDisplay(uint32_t now) {
  static char uartLine[64], usbLine[64], previousSsid[53], previousIp[24];
  static size_t uartLength, usbLength;
  pollDisplayInput(Serial8, uartLine, uartLength, now);
  pollDisplayInput(Serial, usbLine, usbLength, now);
  const bool fresh = received && now - lastUpdate < 10000;
  const char *network = !fresh ? "Waiting for Orin" : ssid[0] ? ssid : "Disconnected";
  char text[53];
  snprintf(text, sizeof(text), "Wi-Fi %-44s", network);
  drawChangedText(10, 193, 1, text, previousSsid);
  snprintf(text, sizeof(text), "IP %-20s", fresh && ip[0] ? ip : "--");
  drawChangedText(20, 211, 2, text, previousIp);
}

static char previousElectrical[24], previousState[24], previousDetail[24];

bool drawActivity(uint32_t now) {
  char displayText[24];
  const uint32_t age = now - activityMs;
  const bool running = !strcmp(activity, "BAG") || !strcmp(activity, "CAL") || !strcmp(activity, "PAIR");
  if (activity[0] && !running && age >= 4000) activity[0] = '\0';
  if (activity[0]) {
    const char *title = !running ? activity : age >= 6000 ? "STATUS LOST" :
                        !strcmp(activity, "BAG") ? "RECORDING BAG" : "CAMERA CALIBRATION";
    snprintf(displayText, sizeof(displayText), "%-23s", title);
    drawChangedText(20, 117, 2, displayText, previousElectrical);
    const uint32_t seconds = elapsedSeconds + (running && age < 6000 ? age / 1000 : 0);
    snprintf(displayText, sizeof(displayText), "%lu:%02lu:%02lu",
             seconds / 3600, seconds / 60 % 60, seconds % 60);
    char padded[24];
    if (!strcmp(activity, "PAIR")) {
      const char *hint = !strcmp(activityHint, "HOLD") ? "Hold steady" :
                         !strcmp(activityHint, "MOVE") ? "Pose saved - move tag" : "Find tag in both views";
      snprintf(displayText, sizeof(displayText), "%s", hint);
    }
    snprintf(padded, sizeof(padded), "%-23s", displayText);
    drawChangedText(20, 141, 2, padded, previousState);
    displayText[0] = '\0';
    if (!strcmp(activity, "CAL") || imageCount)
      snprintf(displayText, sizeof(displayText), "%lu images saved", imageCount);
    if (!strcmp(activity, "PAIR"))
      snprintf(displayText, sizeof(displayText), "%lu pairs %lu poses", imageCount, poseCount);
    snprintf(padded, sizeof(padded), "%-23s", displayText);
    drawChangedText(20, 163, 2, padded, previousDetail);
    return true;
  }
  return false;
}

void loop() {
  uint32_t now = millis();
  updateWifiDisplay(now);
  bool showingActivity = drawActivity(now);
  uint32_t dtMs = now - lastMs;
  lastMs = now;
  if (dtMs > 2000) {               // loop stalled (e.g. a hung I2C transfer):
    Serial.printf("# stall %lu ms, not integrated\n", (unsigned long)dtMs);
    dtMs = 0;                      // don't book the whole gap at one reading
  }
  float dtH = dtMs / 3600000.0;

  float v = ina.getBusVoltage();
  float i = CURRENT_SIGN * ina.getCurrent();   // + = discharging, - = charging
  if (v < 8.0 || v > 16.0 || fabsf(i) > 30.0) {  // failed/garbled INA226 read
    Serial.printf("# bad read v=%.3f i=%.3f, skipped\n", v, i);
    delay(250);
    return;
  }

  ahRemaining -= i * dtH;
  ahRemaining = constrain(ahRemaining, 0, CAPACITY_AH);

  // ---- Anchors ----
  if (i < 0 && -i < FULL_I && v >= FULL_V) {
    ahRemaining = CAPACITY_AH;                               // 1. full
  }
  if (fabsf(i) >= REST_I) {
    restStartMs = now;
    restAnchored = false;
  } else if (!restAnchored && now - restStartMs >= REST_MS) {  // 2. rested OCV
    float pctOcv = ocvToPct(v);
    float pctNow = 100.0 * ahRemaining / CAPACITY_AH;
    bool steep = pctOcv < 25 || pctOcv > 95;
    float w = steep ? 1.0 : 0.3;      // flat region: only nudge
    pctNow += w * (pctOcv - pctNow);
    ahRemaining = CAPACITY_AH * pctNow / 100.0;
    restAnchored = true;
  }
  if (i > REST_I && v < EMPTY_V) {                            // 3. empty knee
    ahRemaining = min(ahRemaining, 0.03f * CAPACITY_AH);
  }

  float pct = 100.0 * ahRemaining / CAPACITY_AH;
  state = i < -0.2 ? "CHARGING" : i > 0.2 ? "DISCHARGING" : "IDLE";

  // ---- Display ----
  static char previousPct[24];
  static int previousBarWidth = -1;
  static uint32_t lastBarPaintMs = 0;
  char displayText[24];

  snprintf(displayText, sizeof(displayText), "%3.0f%%", pct);
  drawChangedText(64, 10, 8, displayText, previousPct);

  const int barWidth = static_cast<int>(266 * pct / 100.0f);
  // Repaint both spans so a missed TFT write cannot leave stale columns.
  if (barWidth != previousBarWidth || now - lastBarPaintMs >= 5000) {
    if (barWidth > 0) tft.fillRect(23, 85, barWidth, 18, ILI9341_GREEN);
    if (barWidth < 266) tft.fillRect(23 + barWidth, 85, 266 - barWidth, 18, ILI9341_BLACK);
    previousBarWidth = barWidth;
    lastBarPaintMs = now;
  }

  if (!showingActivity) {
    char electrical[24];
    snprintf(electrical, sizeof(electrical), "%6.2f V  %+6.2f A", v, i);
    snprintf(displayText, sizeof(displayText), "%-23s", electrical);
    drawChangedText(20, 117, 2, displayText, previousElectrical);
    snprintf(displayText, sizeof(displayText), "%-23s", state);
    drawChangedText(20, 141, 2, displayText, previousState);
    char detail[32];
    if (i < -0.2) {
      float hrs = (CAPACITY_AH - ahRemaining) / -i + 0.25;   // + CV taper
      snprintf(detail, sizeof(detail), "Full in ~%dh %02dm", (int)hrs, (int)((hrs - (int)hrs) * 60));
    } else if (i > 0.2) {
      float hrs = ahRemaining / i;
      snprintf(detail, sizeof(detail), "Runtime ~%dh %02dm", (int)hrs, (int)((hrs - (int)hrs) * 60));
    } else {
      uint32_t restMin = (now - restStartMs) / 60000;
      snprintf(detail, sizeof(detail), "Idle %lum%s", (unsigned long)restMin, restAnchored ? " (OCV)" : "");
    }
    snprintf(displayText, sizeof(displayText), "%-23.23s", detail);
    drawChangedText(20, 163, 2, displayText, previousDetail);
  }

  Serial.printf("%.1f,%.3f,%.3f,%.3f,%s\n", pct, v, i, ahRemaining, state);
  Serial8.printf("%.1f,%.3f,%.3f,%.3f,%s\n", pct, v, i, ahRemaining, state);

  // Save on every state change (so a reset right after charging restores the
  // real count) and once a minute if it moved. Teensy 4.1 EEPROM emulation
  // wear-levels across flash; ~1 write/min is far inside its endurance.
  bool stateChanged = strcmp(state, lastState) != 0;
  lastState = state;
  if (stateChanged || (now - lastSaveMs > 60000 && fabsf(ahRemaining - lastSavedAh) > 0.02))
    saveAh();
  delay(250);
}
