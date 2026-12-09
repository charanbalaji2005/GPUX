#include "gpux/nvml.hpp"

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace gpux {

namespace {
// Minimal subset of the NVML ABI (stable C interface documented in nvml.h).
using nvmlReturn_t = int;
using nvmlDevice_t = void*;
struct nvmlUtilization_t { unsigned int gpu; unsigned int memory; };
struct nvmlMemory_t { unsigned long long total; unsigned long long free; unsigned long long used; };
constexpr nvmlReturn_t NVML_SUCCESS = 0;
constexpr int NVML_TEMPERATURE_GPU = 0;
constexpr int NVML_CLOCK_GRAPHICS = 0, NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2;

void* openLibrary() {
#ifdef _WIN32
  HMODULE h = LoadLibraryA("nvml.dll");
  if (!h) {
    const char* pf = std::getenv("ProgramW6432");
    std::string p = std::string(pf ? pf : "C:\\Program Files") + "\\NVIDIA Corporation\\NVSMI\\nvml.dll";
    h = LoadLibraryA(p.c_str());
  }
  return reinterpret_cast<void*>(h);
#else
  void* h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!h) h = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
  return h;
#endif
}
void* symbol(void* lib, const char* name) {
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
  return dlsym(lib, name);
#endif
}
}  // namespace

struct Nvml::Fns {
  nvmlReturn_t (*init)() = nullptr;
  nvmlReturn_t (*shutdown)() = nullptr;
  const char* (*errorString)(nvmlReturn_t) = nullptr;
  nvmlReturn_t (*driverVersion)(char*, unsigned) = nullptr;
  nvmlReturn_t (*byPci)(const char*, nvmlDevice_t*) = nullptr;
  nvmlReturn_t (*byUuid)(const char*, nvmlDevice_t*) = nullptr;
  nvmlReturn_t (*temperature)(nvmlDevice_t, int, unsigned*) = nullptr;
  nvmlReturn_t (*power)(nvmlDevice_t, unsigned*) = nullptr;
  nvmlReturn_t (*powerLimit)(nvmlDevice_t, unsigned*) = nullptr;
  nvmlReturn_t (*clock)(nvmlDevice_t, int, unsigned*) = nullptr;
  nvmlReturn_t (*maxClock)(nvmlDevice_t, int, unsigned*) = nullptr;
  nvmlReturn_t (*utilization)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;
  nvmlReturn_t (*memory)(nvmlDevice_t, nvmlMemory_t*) = nullptr;
  nvmlReturn_t (*throttle)(nvmlDevice_t, unsigned long long*) = nullptr;
  nvmlReturn_t (*fan)(nvmlDevice_t, unsigned*) = nullptr;
  nvmlReturn_t (*pstate)(nvmlDevice_t, int*) = nullptr;
  nvmlReturn_t (*energy)(nvmlDevice_t, unsigned long long*) = nullptr;
  nvmlReturn_t (*pcieGen)(nvmlDevice_t, unsigned*) = nullptr;
  nvmlReturn_t (*pcieWidth)(nvmlDevice_t, unsigned*) = nullptr;
  mutable std::mutex mu;
  mutable std::map<std::string, nvmlDevice_t> handles;
};

template <class F>
static void load(void* lib, F& fn, const char* name) {
  fn = reinterpret_cast<F>(symbol(lib, name));
}

Nvml& Nvml::instance() {
  static Nvml inst;
  return inst;
}

Nvml::Nvml() {
  if (std::getenv("GPUX_DISABLE_NVML")) { err_ = "disabled by GPUX_DISABLE_NVML"; return; }
  lib_ = openLibrary();
  if (!lib_) { err_ = "NVML library not found (it ships with the NVIDIA driver)"; return; }
  fn_ = new Fns();
  load(lib_, fn_->init, "nvmlInit_v2");
  load(lib_, fn_->shutdown, "nvmlShutdown");
  load(lib_, fn_->errorString, "nvmlErrorString");
  load(lib_, fn_->driverVersion, "nvmlSystemGetDriverVersion");
  load(lib_, fn_->byPci, "nvmlDeviceGetHandleByPciBusId_v2");
  load(lib_, fn_->byUuid, "nvmlDeviceGetHandleByUUID");
  load(lib_, fn_->temperature, "nvmlDeviceGetTemperature");
  load(lib_, fn_->power, "nvmlDeviceGetPowerUsage");
  load(lib_, fn_->powerLimit, "nvmlDeviceGetEnforcedPowerLimit");
  load(lib_, fn_->clock, "nvmlDeviceGetClockInfo");
  load(lib_, fn_->maxClock, "nvmlDeviceGetMaxClockInfo");
  load(lib_, fn_->utilization, "nvmlDeviceGetUtilizationRates");
  load(lib_, fn_->memory, "nvmlDeviceGetMemoryInfo");
  load(lib_, fn_->throttle, "nvmlDeviceGetCurrentClocksEventReasons");
  if (!fn_->throttle) load(lib_, fn_->throttle, "nvmlDeviceGetCurrentClocksThrottleReasons");
  load(lib_, fn_->fan, "nvmlDeviceGetFanSpeed");
  load(lib_, fn_->pstate, "nvmlDeviceGetPerformanceState");
  load(lib_, fn_->energy, "nvmlDeviceGetTotalEnergyConsumption");
  load(lib_, fn_->pcieGen, "nvmlDeviceGetCurrPcieLinkGeneration");
  load(lib_, fn_->pcieWidth, "nvmlDeviceGetCurrPcieLinkWidth");
  if (!fn_->init || !fn_->shutdown) { err_ = "NVML library is missing required symbols"; return; }
  nvmlReturn_t r = fn_->init();
  if (r != NVML_SUCCESS) {
    err_ = std::string("nvmlInit failed: ") + (fn_->errorString ? fn_->errorString(r) : std::to_string(r));
    return;
  }
  ok_ = true;
}

Nvml::~Nvml() {
  if (ok_ && fn_ && fn_->shutdown) fn_->shutdown();
  delete fn_;
  // The library is intentionally not unloaded: other static destructors may still run.
}

std::string Nvml::driverVersion() const {
  if (!ok_ || !fn_->driverVersion) return "N/A";
  char buf[96] = {0};
  return fn_->driverVersion(buf, sizeof buf) == NVML_SUCCESS ? std::string(buf) : "N/A";
}

void* Nvml::handleFor(const DeviceInfo& dev) const {
  if (!ok_) return nullptr;
  std::lock_guard<std::mutex> lk(fn_->mu);
  auto it = fn_->handles.find(dev.uuid);
  if (it != fn_->handles.end()) return it->second;
  nvmlDevice_t h = nullptr;
  // CUDA and NVML enumerate devices differently; match by PCI bus id, then UUID.
  if (fn_->byPci && !dev.pciBusId.empty() && fn_->byPci(dev.pciBusId.c_str(), &h) != NVML_SUCCESS) h = nullptr;
  if (!h && fn_->byUuid && fn_->byUuid(dev.uuid.c_str(), &h) != NVML_SUCCESS) h = nullptr;
  fn_->handles[dev.uuid] = h;
  return h;
}

Telemetry Nvml::sample(const DeviceInfo& dev) const {
  Telemetry t;
  nvmlDevice_t h = handleFor(dev);
  if (!h) return t;
  t.valid = true;
  unsigned u = 0;
  if (fn_->temperature && fn_->temperature(h, NVML_TEMPERATURE_GPU, &u) == NVML_SUCCESS) t.temperatureC = u;
  if (fn_->power && fn_->power(h, &u) == NVML_SUCCESS) t.powerW = u / 1000.0;
  if (fn_->powerLimit && fn_->powerLimit(h, &u) == NVML_SUCCESS) t.powerLimitW = u / 1000.0;
  if (fn_->clock && fn_->clock(h, NVML_CLOCK_SM, &u) == NVML_SUCCESS) t.smClockMHz = u;
  if (fn_->clock && fn_->clock(h, NVML_CLOCK_MEM, &u) == NVML_SUCCESS) t.memClockMHz = u;
  if (fn_->clock && fn_->clock(h, NVML_CLOCK_GRAPHICS, &u) == NVML_SUCCESS) t.graphicsClockMHz = u;
  if (fn_->maxClock && fn_->maxClock(h, NVML_CLOCK_SM, &u) == NVML_SUCCESS) t.maxSmClockMHz = u;
  if (fn_->maxClock && fn_->maxClock(h, NVML_CLOCK_MEM, &u) == NVML_SUCCESS) t.maxMemClockMHz = u;
  nvmlUtilization_t ut{};
  if (fn_->utilization && fn_->utilization(h, &ut) == NVML_SUCCESS) { t.utilGpuPct = ut.gpu; t.utilMemPct = ut.memory; }
  nvmlMemory_t m{};
  if (fn_->memory && fn_->memory(h, &m) == NVML_SUCCESS) { t.memUsedBytes = m.used; t.memTotalBytes = m.total; }
  unsigned long long mask = 0;
  if (fn_->throttle && fn_->throttle(h, &mask) == NVML_SUCCESS) t.throttleReasons = mask;
  if (fn_->fan && fn_->fan(h, &u) == NVML_SUCCESS) t.fanPct = u;
  int ps = 0;
  if (fn_->pstate && fn_->pstate(h, &ps) == NVML_SUCCESS && ps >= 0 && ps < 32) t.pstate = ps;
  if (fn_->pcieGen && fn_->pcieGen(h, &u) == NVML_SUCCESS) t.pcieGen = u;
  if (fn_->pcieWidth && fn_->pcieWidth(h, &u) == NVML_SUCCESS) t.pcieWidth = u;
  return t;
}

std::optional<unsigned long long> Nvml::energyMilliJoules(const DeviceInfo& dev) const {
  nvmlDevice_t h = handleFor(dev);
  if (!h || !fn_->energy) return std::nullopt;
  unsigned long long e = 0;
  if (fn_->energy(h, &e) != NVML_SUCCESS) return std::nullopt;
  return e;
}

std::vector<std::string> decodeThrottleReasons(unsigned long long m) {
  static const struct { unsigned long long bit; const char* name; } kBits[] = {
      {0x1ULL, "gpu-idle"},
      {0x2ULL, "application-clocks-setting"},
      {0x4ULL, "sw-power-cap"},
      {0x8ULL, "hw-slowdown"},
      {0x10ULL, "sync-boost"},
      {0x20ULL, "sw-thermal-slowdown"},
      {0x40ULL, "hw-thermal-slowdown"},
      {0x80ULL, "hw-power-brake-slowdown"},
      {0x100ULL, "display-clock-setting"},
  };
  std::vector<std::string> out;
  for (const auto& b : kBits)
    if (m & b.bit) out.push_back(b.name);
  if (out.empty()) out.push_back("none");
  return out;
}

bool isPerformanceLimiting(unsigned long long m) {
  return (m & (0x4ULL | 0x8ULL | 0x20ULL | 0x40ULL | 0x80ULL)) != 0;
}

}  // namespace gpux
