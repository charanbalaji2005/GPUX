#include <cstdio>
#include <filesystem>
#include <iostream>

#include "cli/app.hpp"
#include "core/format.hpp"
#include "device/probe.hpp"
#include "gpux/cost_model.hpp"
#include "gpux/error.hpp"
#include "gpux/nvml.hpp"
#include "gpux/platform.hpp"
#include "gpux/version.hpp"
#include "visualization/terminal.hpp"

namespace gpux {
namespace cli {

namespace {
using term::Table;

std::string na() { return term::dim("N/A"); }
std::string yesNo(bool b) { return b ? term::green("yes") : term::dim("no"); }
template <class T>
std::string opt(const std::optional<T>& v, const std::string& unit, int dec = 0) {
  return v ? fmtFixed(static_cast<double>(*v), dec) + unit : na();
}

int cmdInfo(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  const auto rv = runtimeVersions();
  auto& nvml = Nvml::instance();
  const Telemetry tel = nvml.sample(d);
  size_t freeB = 0, totalB = 0;
  memoryInfo(freeB, totalB);
  if (ctx.json()) {
    Json j = environmentJson(d);
    j["free_memory_bytes"] = static_cast<double>(freeB);
    j["nvml_available"] = nvml.available();
    if (tel.temperatureC) j["temperature_c"] = *tel.temperatureC;
    if (tel.powerW) j["power_w"] = *tel.powerW;
    printJson(j);
    return 0;
  }
  std::cout << term::banner("") << term::heading(d.name + "  " + term::accent(term::dot()) + " device " + std::to_string(d.index));
  Table hw;
  hw.headers({"Hardware", "Value"});
  hw.row({"Vendor / backend", d.vendor + " / " + d.backend});
  hw.row({"Architecture", d.architecture + term::dim("  (target " + d.target + ")")});
  hw.row({"Compute capability", std::to_string(d.ccMajor) + "." + std::to_string(d.ccMinor)});
  hw.row({d.vendor == "AMD" ? "Wavefront size" : "Warp size", std::to_string(d.warpSize)});
  hw.row({"UUID", d.uuid});
  hw.row({"PCI bus id", d.pciBusId.empty() ? na() : d.pciBusId});
  hw.row({d.vendor == "AMD" ? "Compute units" : "Streaming multiprocessors", std::to_string(d.smCount)});
  hw.row({d.vendor == "AMD" ? "FP32 lanes" : "FP32 CUDA cores", d.coresPerSM ? std::to_string(d.smCount * d.coresPerSM) + term::dim("  (derived: " + std::to_string(d.coresPerSM) + "/SM)") : na()});
  hw.row({"Tensor Cores", d.tensorCoresByArch ? "architecture supports them" + term::dim(" (some SKUs, e.g. GTX 16xx, omit them)") : "no"});
  hw.row({"VRAM (total / free)", fmtBytes(static_cast<double>(totalB)) + " / " + fmtBytes(static_cast<double>(freeB))});
  hw.row({"Memory bus", d.memBusWidthBits ? std::to_string(d.memBusWidthBits) + "-bit" : na()});
  hw.row({"Memory bandwidth", d.theoreticalBandwidthGBs() > 0 ? fmtFixed(d.theoreticalBandwidthGBs(), 1) + " GB/s" + term::dim("  (theoretical)") : na()});
  hw.row({"Peak SM clock", d.smClockKHz ? std::to_string(d.smClockKHz / 1000) + " MHz" : na()});
  hw.row({"FP32 peak", d.theoreticalFp32Gflops() > 0 ? fmtFixed(d.theoreticalFp32Gflops(), 0) + " GFLOP/s" + term::dim("  (theoretical)") : na()});
  hw.row({"L2 cache", fmtBytes(static_cast<double>(d.l2Bytes))});
  hw.row({"Shared memory / block", fmtBytes(static_cast<double>(d.sharedPerBlock)) + term::dim("  (opt-in " + fmtBytes(static_cast<double>(d.sharedPerBlockOptin)) + ")")});
  hw.row({"Shared memory / SM", fmtBytes(static_cast<double>(d.sharedPerSM))});
  hw.row({"Registers / SM", std::to_string(d.regsPerSM)});
  hw.row({"Max threads / block, / SM", std::to_string(d.maxThreadsPerBlock) + ", " + std::to_string(d.maxThreadsPerSM)});
  hw.row({"Max blocks / SM", d.maxBlocksPerSM ? std::to_string(d.maxBlocksPerSM) : na()});
  hw.row({"Copy engines", std::to_string(d.asyncEngines)});
  hw.row({"Concurrent kernels", yesNo(d.concurrentKernels)});
  hw.row({"Cooperative launch", yesNo(d.cooperativeLaunch)});
  hw.row({"Managed memory (+concurrent)", yesNo(d.managedMemory) + " (" + yesNo(d.concurrentManagedAccess) + ")"});
  hw.row({"Stream-ordered allocator", yesNo(d.memoryPools)});
  hw.row({"ECC", yesNo(d.eccEnabled)});
#ifdef _WIN32
  hw.row({"Driver model", d.tccDriver ? "TCC" : "WDDM" + term::dim(" (long kernels may hit the TDR timeout)")});
#endif
  std::cout << hw.render();

  Table sw;
  sw.headers({"Software", "Value"});
  sw.row({d.vendor + " driver", nvml.available() ? nvml.driverVersion() : na()});
  sw.row({std::string(backendName()) + " driver API", RuntimeVersions::format(rv.driverApi)});
  sw.row({std::string(backendName()) + " runtime (linked)", RuntimeVersions::format(rv.runtime)});
  sw.row({"GPUX", std::string(kVersion) + term::dim("  (" + std::string(kGitRevision) + ", " + kBuildType + ")")});
  sw.row({"Compiled GPU architectures", kCudaArchitectures});
  std::string err;
  sw.row({"Binary runs on this GPU", probeKernelImage(err) ? term::green("yes") : term::red("no - " + err)});
  std::cout << sw.render();

  Table live;
  live.headers({"Live telemetry (NVML)", "Value"});
  if (!nvml.available()) live.row({"NVML", term::yellow("unavailable: " + nvml.error())});
  else if (!tel.valid) live.row({"NVML", term::yellow("no NVML handle for this device")});
  else addTelemetryRows(live, tel);
  std::cout << live.render();
  return 0;
}

int cmdDevices(Context& ctx) {
  auto devs = queryAllDevices();
  auto& nvml = Nvml::instance();
  if (ctx.json()) {
    Json arr = Json::array();
    for (const auto& d : devs) arr.push(deviceJson(d));
    printJson(arr);
    return 0;
  }
  if (devs.empty()) { std::cout << "No CUDA-capable NVIDIA GPU detected.\n"; return 1; }
  Table t;
  t.headers({"#", "Name", "Arch", "CC", "SMs", "VRAM", "PCI", "Temp", "Power"},
            {Table::Right, Table::Left, Table::Left, Table::Left, Table::Right, Table::Right, Table::Left, Table::Right, Table::Right});
  for (const auto& d : devs) {
    auto tel = nvml.sample(d);
    t.row({std::to_string(d.index), d.name, d.architecture, std::to_string(d.ccMajor) + "." + std::to_string(d.ccMinor),
           std::to_string(d.smCount), fmtBytes(static_cast<double>(d.totalMemBytes)), d.pciBusId,
           opt(tel.temperatureC, " C"), opt(tel.powerW, " W", 1)});
  }
  std::cout << t.render();
  return 0;
}

// `gpux device info --id N` / `gpux device list`
int cmdDevice(Context& ctx) {
  const std::string sub = ctx.args.positional.empty() ? "info" : toLower(ctx.args.positional[0]);
  if (ctx.args.has("id")) ctx.device = static_cast<int>(ctx.args.getInt("id", 0, 0, 63));
  if (sub == "info") return cmdInfo(ctx);
  if (sub == "list") return cmdDevices(ctx);
  throw UsageError("usage: gpux device <info|list> [--id N]");
}

int cmdDoctor(Context& ctx) {
  struct Check { std::string name, status, detail; };
  std::vector<Check> checks;
  int fails = 0, warns = 0;
  auto add = [&](const std::string& n, int level, const std::string& d) {  // 0 pass 1 warn 2 fail
    checks.push_back({n, level == 0 ? term::green("PASS") : (level == 1 ? term::yellow("WARN") : term::red("FAIL")), d});
    if (level == 1) ++warns;
    if (level == 2) ++fails;
  };
  int n = 0;
  std::string devErr;
  try { n = deviceCount(); } catch (const std::exception& e) { devErr = e.what(); }
  if (n == 0) add("CUDA device", 2, devErr.empty() ? "no CUDA-capable NVIDIA GPU detected - check 'nvidia-smi'" : devErr);
  else add("CUDA device", 0, std::to_string(n) + " device(s) found");
  const auto rv = runtimeVersions();
  if (rv.driverApi == 0)
    add("Driver / runtime", 2, "no NVIDIA driver detected - install it from nvidia.com and verify with 'nvidia-smi'");
  else if (rv.runtime && rv.driverApi < rv.runtime)
    add("Driver / runtime", 2, "driver supports CUDA " + RuntimeVersions::format(rv.driverApi) + " but GPUX needs " +
                                   RuntimeVersions::format(rv.runtime) + " - update the NVIDIA driver");
  else
    add("Driver / runtime", 0, "driver API " + RuntimeVersions::format(rv.driverApi) + ", runtime " + RuntimeVersions::format(rv.runtime));
  auto& nvml = Nvml::instance();
  if (n > 0 && ctx.device < n) {
    selectDevice(ctx.device);
    const DeviceInfo d = queryDevice(ctx.device);
    std::string err;
    if (probeKernelImage(err)) add("Kernel binary", 0, "contains code for " + d.name + " (cc " + std::to_string(d.ccMajor) + "." + std::to_string(d.ccMinor) + ")");
    else add("Kernel binary", 2, err + " - rebuild with -DCMAKE_CUDA_ARCHITECTURES=" + std::to_string(d.computeCapability()));
    if (smokeTest(err)) add("Smoke test", 0, "vector add on 1M elements verified");
    else add("Smoke test", 2, err);
    // Every workload has at least one runnable configuration on this device.
    std::string missing;
    for (const auto& name : workloadNames()) {
      auto w = makeWorkload(name);
      bool anyOk = false;
      try {
        w->setup(w->minSize(), 1, d);
        for (const auto& c : w->candidates())
          if (predict(*w, c, d).feasible) { anyOk = true; break; }
      } catch (const std::exception&) {}
      w->release();
      if (!anyOk) missing += (missing.empty() ? "" : ", ") + name;
    }
    if (missing.empty()) add("Workload support", 0, "all " + std::to_string(workloadNames().size()) + " workloads have runnable configurations");
    else add("Workload support", 2, "no runnable configuration for: " + missing);
    size_t fb = 0, tb = 0;
    memoryInfo(fb, tb);
    add("Free VRAM", fb < (512ull << 20) ? 1 : 0, fmtBytes(static_cast<double>(fb)) + " free of " + fmtBytes(static_cast<double>(tb)));
    if (nvml.available()) {
      add("NVML", 0, "driver " + nvml.driverVersion());
      auto tel = nvml.sample(d);
      std::string caps;
      caps += tel.temperatureC ? "temperature " : "";
      caps += tel.powerW ? "power " : "";
      caps += nvml.energyMilliJoules(d) ? "energy-counter " : "";
      caps += tel.utilGpuPct ? "utilization " : "";
      caps += tel.throttleReasons ? "clock-reasons" : "";
      add("Telemetry", (tel.powerW || nvml.energyMilliJoules(d)) ? 0 : 1,
          caps.empty() ? "no NVML metrics readable for this device" : "available: " + caps);
      if (tel.throttleReasons && isPerformanceLimiting(*tel.throttleReasons)) {
        std::string r;
        for (const auto& s : decodeThrottleReasons(*tel.throttleReasons)) r += s + " ";
        add("Clock limits", 1, "GPU is currently clock-limited: " + r + "- benchmark results may vary");
      }
    } else {
      add("NVML", 1, nvml.error() + " - thermal/energy features will show N/A");
    }
#ifdef _WIN32
    if (!d.tccDriver) add("Windows TDR", 1, "WDDM mode: kernels running > ~2 s can be reset by Windows; prefer moderate --size for naive kernels");
#endif
  }
  try {
    const std::string dir = dataDirectory();
    const std::string probe = dataFile(".write-test");
    FILE* f = std::fopen(probe.c_str(), "w");
    if (!f) throw Error("not writable");
    std::fclose(f);
    std::remove(probe.c_str());
    add("Data directory", 0, dir);
  } catch (const std::exception& e) {
    add("Data directory", 2, e.what());
  }

  term::Table t;
  t.headers({"Check", "Status", "Details"});
  for (const auto& c : checks) t.row({c.name, c.status, c.detail});
  std::cout << term::banner("") << t.render();
  std::cout << (fails ? term::red(std::to_string(fails) + " check(s) failed") : term::green("All required checks passed"))
            << (warns ? term::yellow(", " + std::to_string(warns) + " warning(s)") : "") << "\n";
  return fails ? 1 : 0;
}

int cmdStatus(Context& ctx) {
  auto& nvml = Nvml::instance();
  std::vector<DeviceInfo> devs;
  if (ctx.args.has("device")) devs.push_back(openDevice(ctx));
  else devs = queryAllDevices();
  Json arr = Json::array();
  for (const auto& d : devs) {
    auto tel = nvml.sample(d);
    if (ctx.json()) {
      Json j = Json::object();
      j["index"] = d.index; j["name"] = d.name;
      if (tel.utilGpuPct) j["utilization_pct"] = *tel.utilGpuPct;
      if (tel.temperatureC) j["temperature_c"] = *tel.temperatureC;
      if (tel.powerW) j["power_w"] = *tel.powerW;
      if (tel.smClockMHz) j["sm_clock_mhz"] = *tel.smClockMHz;
      if (tel.memUsedBytes) j["memory_used_bytes"] = static_cast<double>(*tel.memUsedBytes);
      arr.push(j);
      continue;
    }
    std::cout << term::accent(term::dot()) << " " << term::bold("[" + std::to_string(d.index) + "] " + d.name) << "  ";
    if (!tel.valid) { std::cout << term::dim("telemetry unavailable (" + nvml.error() + ")") << "\n"; continue; }
    std::cout << "util " << opt(tel.utilGpuPct, "%") << "  temp " << opt(tel.temperatureC, "C") << "  power "
              << opt(tel.powerW, "W", 1) << "  sm " << opt(tel.smClockMHz, "MHz");
    if (tel.memUsedBytes && tel.memTotalBytes)
      std::cout << "  vram " << fmtBytes(static_cast<double>(*tel.memUsedBytes)) << "/" << fmtBytes(static_cast<double>(*tel.memTotalBytes));
    std::cout << "\n";
  }
  if (ctx.json()) printJson(arr);
  return 0;
}

int cmdList(Context& ctx) {
  Json arr = Json::array();
  term::Table t;
  t.headers({"Kernel", "Description", "Size", "Default", "Configs", "Baseline", "Fixed default"});
  for (const auto& n : workloadNames()) {
    auto w = makeWorkload(n);
    auto c = w->candidates();
    if (ctx.json()) {
      Json j = Json::object();
      j["name"] = n; j["description"] = w->description(); j["size_meaning"] = w->sizeMeaning();
      j["default_size"] = static_cast<double>(w->defaultSize()); j["max_size"] = static_cast<double>(w->maxSize());
      Json cs = Json::array();
      for (const auto& x : c) cs.push(x.str());
      j["candidates"] = cs;
      arr.push(j);
      continue;
    }
    t.row({term::accent(n), w->description(), w->sizeMeaning(), fmtSize(static_cast<double>(w->defaultSize())),
           std::to_string(c.size()), w->baseline().str(), w->handTuned().str()});
  }
  if (ctx.json()) printJson(arr);
  else std::cout << t.render() << term::dim("Configurations are written variant:block:param - see docs/KERNELS.md.") << "\n";
  return 0;
}

int cmdVersion(Context& ctx) {
  const auto rv = runtimeVersions();
  if (ctx.json()) {
    Json j = Json::object();
    j["version"] = kVersion; j["git_revision"] = kGitRevision; j["build_type"] = kBuildType;
    j["cuda_compiler"] = kCudaCompilerVersion; j["cuda_architectures"] = kCudaArchitectures;
    j["cuda_runtime"] = RuntimeVersions::format(rv.runtime);
    printJson(j);
    return 0;
  }
  std::cout << "gpux " << kVersion << " (" << kGitRevision << ", " << kBuildType << ")\n"
            << "CUDA compiler " << kCudaCompilerVersion << ", runtime " << RuntimeVersions::format(rv.runtime)
            << ", architectures " << kCudaArchitectures << "\n";
  return 0;
}

int cmdConfig(Context& ctx) {
  const std::string dir = dataDirectory();
  auto exists = [](const std::string& p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec) ? fmtBytes(static_cast<double>(std::filesystem::file_size(p, ec))) : std::string("not created yet");
  };
  if (ctx.json()) {
    Json j = Json::object();
    j["data_directory"] = dir;
    j["history"] = dataFile("history.jsonl");
    j["tuning_cache"] = dataFile("tuning-cache.json");
    j["telemetry_log"] = dataFile("telemetry.csv");
    printJson(j);
    return 0;
  }
  term::Table t;
  t.headers({"Setting", "Value"});
  t.row({"Data directory", dir});
  t.row({"Experiment history", dataFile("history.jsonl") + term::dim("  " + exists(dataFile("history.jsonl")))});
  t.row({"Tuning cache", dataFile("tuning-cache.json") + term::dim("  " + exists(dataFile("tuning-cache.json")))});
  t.row({"Telemetry log", dataFile("telemetry.csv") + term::dim("  " + exists(dataFile("telemetry.csv")))});
  t.separator();
  t.row({"GPUX_HOME", "override data directory"});
  t.row({"GPUX_DEVICE", "default --device"});
  t.row({"GPUX_ASCII / NO_COLOR", "ASCII glyphs / disable colour"});
  t.row({"GPUX_DISABLE_NVML", "skip NVML (telemetry shows N/A)"});
  std::cout << t.render();
  return 0;
}

int cmdCache(Context& ctx) {
  auto cache = tuningCache();
  if (ctx.args.has("clear")) {
    std::cout << "Removed " << cache.clear() << " cached tuning decision(s).\n";
    return 0;
  }
  auto entries = cache.entries();
  if (ctx.json()) {
    Json arr = Json::array();
    for (const auto& e : entries) {
      Json j = Json::object();
      j["gpu"] = e.gpuName; j["kernel"] = e.kernel; j["size"] = static_cast<double>(e.size); j["objective"] = e.objective;
      j["config"] = e.config.str(); j["best_ms"] = e.bestMs; j["baseline_ms"] = e.baselineMs; j["driver"] = e.driver;
      j["gpux_version"] = e.gpuxVersion; j["timestamp"] = e.timestamp;
      arr.push(j);
    }
    printJson(arr);
    return 0;
  }
  if (entries.empty()) { std::cout << "Tuning cache is empty. Run 'gpux optimize --kernel matmul' to populate it.\n"; return 0; }
  term::Table t;
  t.headers({"GPU", "Kernel", "Size", "Mode", "Config", "Tuned", "Baseline", "Speedup", "Driver", "When"});
  for (const auto& e : entries)
    t.row({e.gpuName, e.kernel, fmtSize(static_cast<double>(e.size)), e.objective, e.config.str(), fmtTimeMs(e.bestMs),
           fmtTimeMs(e.baselineMs), e.bestMs > 0 ? fmtFixed(e.baselineMs / e.bestMs, 2) + "x" : "-", e.driver, isoTime(e.timestamp)});
  std::cout << t.render() << term::dim(cache.path()) << "\n";
  return 0;
}

int cmdReset(Context& ctx) {
  if (!ctx.args.has("yes")) {
    std::cout << "This deletes GPUX's tuning cache, experiment history and telemetry log in\n  " << dataDirectory()
              << "\nIt does NOT change any GPU, driver or firmware setting. Continue? [y/N] " << std::flush;
    std::string answer;
    if (!std::getline(std::cin, answer) || (answer != "y" && answer != "Y" && answer != "yes")) {
      std::cout << "Aborted.\n";
      return 1;
    }
  }
  const size_t c = tuningCache().clear();
  const size_t h = history().clear();
  std::error_code ec;
  std::filesystem::remove(dataFile("telemetry.csv"), ec);
  std::cout << "Reset complete: " << c << " cache entries and " << h << " history records removed.\n";
  return 0;
}

}  // namespace

void registerSystemCommands() {
  auto& r = registry();
  const OptionSpec fmt{"format", true, "FMT", "table or json"};
  r.push_back({"info", "Detailed hardware, software and live telemetry for one GPU", "gpux info [--device N] [--format json]",
               {fmt}, {"gpux info", "gpux info --device 1 --format json"}, {"scan"}, cmdInfo});
  r.push_back({"device", "Device queries: 'device info --id N' (same as info) or 'device list'",
               "gpux device <info|list> [--id N] [--format json]",
               {{"id", true, "N", "device index (same as --device)"}, fmt},
               {"gpux device info --id 0", "gpux device list"}, {}, cmdDevice});
  r.push_back({"devices", "List all GPUs visible to this backend", "gpux devices [--format json]", {fmt}, {"gpux devices"}, {}, cmdDevices});
  r.push_back({"doctor", "Diagnose driver, runtime, binary compatibility and telemetry support", "gpux doctor", {},
               {"gpux doctor"}, {}, cmdDoctor});
  r.push_back({"status", "One-line live telemetry snapshot per GPU", "gpux status [--device N] [--format json]", {fmt},
               {"gpux status"}, {"utilization", "power"}, cmdStatus});
  r.push_back({"list", "List available kernels, variants and default sizes", "gpux list [--format json]", {fmt},
               {"gpux list"}, {"kernels"}, cmdList});
  r.push_back({"version", "Show GPUX and CUDA versions", "gpux version", {fmt}, {"gpux version"}, {}, cmdVersion});
  r.push_back({"config", "Show data locations and environment variables", "gpux config [--show]",
               {{"show", false, "", "show configuration (default)"}, fmt}, {"gpux config --show"}, {}, cmdConfig});
  r.push_back({"cache", "List or clear cached tuning decisions", "gpux cache [--list | --clear]",
               {{"list", false, "", "list cached decisions (default)"}, {"clear", false, "", "delete the tuning cache"}, fmt},
               {"gpux cache --list", "gpux cache --clear"}, {}, cmdCache});
  r.push_back({"reset", "Delete GPUX cache, history and telemetry (never touches GPU settings)", "gpux reset [--yes]",
               {{"yes", false, "", "do not ask for confirmation"}}, {"gpux reset --yes"}, {}, cmdReset});
}

}  // namespace cli
}  // namespace gpux
