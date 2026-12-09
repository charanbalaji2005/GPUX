#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

#include "cli/app.hpp"
#include "core/format.hpp"
#include "gpux/benchmark.hpp"
#include "gpux/error.hpp"
#include "gpux/memory.hpp"
#include "gpux/platform.hpp"

namespace gpux {
namespace cli {

namespace {
template <class T>
std::string optv(const std::optional<T>& v, const std::string& unit, int dec = 0) {
  return v ? fmtFixed(static_cast<double>(*v), dec) + unit : term::dim("N/A");
}
double nanOr(const std::optional<double>& v) { return v ? *v : NAN; }
template <class T>
double nanOrU(const std::optional<T>& v) { return v ? static_cast<double>(*v) : NAN; }
}  // namespace

void addTelemetryRows(term::Table& t, const Telemetry& tel) {
  t.row({"Temperature", optv(tel.temperatureC, " C")});
  std::string p = optv(tel.powerW, " W", 1);
  if (tel.powerLimitW) p += term::dim(" / " + fmtFixed(*tel.powerLimitW, 0) + " W limit");
  t.row({"Power draw", p});
  std::string sm = optv(tel.smClockMHz, " MHz");
  if (tel.maxSmClockMHz) sm += term::dim(" / " + std::to_string(*tel.maxSmClockMHz) + " MHz max");
  t.row({"SM clock", sm});
  std::string mc = optv(tel.memClockMHz, " MHz");
  if (tel.maxMemClockMHz) mc += term::dim(" / " + std::to_string(*tel.maxMemClockMHz) + " MHz max");
  t.row({"Memory clock", mc});
  t.row({"GPU utilization", optv(tel.utilGpuPct, " %")});
  t.row({"Memory-controller util.", optv(tel.utilMemPct, " %")});
  if (tel.memUsedBytes && tel.memTotalBytes)
    t.row({"VRAM used (all processes)", fmtBytes(static_cast<double>(*tel.memUsedBytes)) + " / " +
                                            fmtBytes(static_cast<double>(*tel.memTotalBytes))});
  t.row({"Performance state", tel.pstate ? "P" + std::to_string(*tel.pstate) : term::dim("N/A")});
  t.row({"Fan", optv(tel.fanPct, " %")});
  if (tel.pcieGen)
    t.row({"PCIe link (current)", "Gen " + std::to_string(*tel.pcieGen) + " x" + (tel.pcieWidth ? std::to_string(*tel.pcieWidth) : "?")});
  if (tel.throttleReasons) {
    std::string r;
    for (const auto& s : decodeThrottleReasons(*tel.throttleReasons)) r += (r.empty() ? "" : ", ") + s;
    t.row({"Clock limit reasons", isPerformanceLimiting(*tel.throttleReasons) ? term::yellow(r) : r});
  } else {
    t.row({"Clock limit reasons", term::dim("N/A")});
  }
}

void appendTelemetryLog(const DeviceInfo& d, const Telemetry& t) {
  if (!t.valid) return;
  const std::string path = dataFile("telemetry.csv");
  std::error_code ec;
  if (std::filesystem::exists(path, ec) && std::filesystem::file_size(path, ec) > (64ull << 20)) {
    std::filesystem::rename(path, dataFile("telemetry.old.csv"), ec);  // bounded log size
  }
  const bool fresh = !std::filesystem::exists(path, ec);
  std::ofstream out(path, std::ios::app);
  if (!out) return;  // telemetry logging is best-effort
  if (fresh) out << "unix_time,gpu_uuid,util_gpu_pct,util_mem_pct,temp_c,power_w,sm_mhz,mem_used_bytes\n";
  auto f = [](double v, int dec) { return std::isfinite(v) ? fmtFixed(v, dec) : std::string(); };
  out << unixTimeNow() << "," << d.uuid << "," << f(nanOrU(t.utilGpuPct), 0) << "," << f(nanOrU(t.utilMemPct), 0) << ","
      << f(nanOr(t.temperatureC), 0) << "," << f(nanOr(t.powerW), 2) << "," << f(nanOrU(t.smClockMHz), 0) << ","
      << f(nanOrU(t.memUsedBytes), 0) << "\n";
}

std::vector<TelemetryRow> readTelemetryLog(const std::string& uuid) {
  std::vector<TelemetryRow> rows;
  for (const char* name : {"telemetry.old.csv", "telemetry.csv"}) {
    std::ifstream in(dataFile(name));
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
      std::vector<std::string> c;
      std::stringstream ss(line);
      std::string cell;
      while (std::getline(ss, cell, ',')) c.push_back(cell);
      if (c.size() < 7) continue;
      while (c.size() < 8) c.emplace_back();
      if (!uuid.empty() && c[1] != uuid) continue;
      auto num = [](const std::string& s) { return s.empty() ? NAN : std::atof(s.c_str()); };
      TelemetryRow r;
      r.time = std::atoll(c[0].c_str());
      r.uuid = c[1];
      r.utilGpu = num(c[2]); r.utilMem = num(c[3]); r.tempC = num(c[4]); r.powerW = num(c[5]);
      r.smMHz = num(c[6]); r.memUsed = num(c[7]);
      rows.push_back(r);
    }
  }
  return rows;
}

namespace {

bool sleepInterruptible(int ms, term::RawKeyboard& kb) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (std::chrono::steady_clock::now() < end) {
    if (term::interrupted()) return false;
    const int k = kb.poll();
    if (k == 'q' || k == 'Q' || k == 27) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  return !term::interrupted();
}

void push(std::deque<double>& q, double v, size_t cap) {
  q.push_back(v);
  while (q.size() > cap) q.pop_front();
}

int cmdMonitor(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  auto& nvml = Nvml::instance();
  if (!nvml.available()) throw Error("monitoring requires NVML, which is unavailable: " + nvml.error());
  const int interval = static_cast<int>(ctx.args.getInt("interval", 1000, 100, 60000));
  const long long count = ctx.args.getInt("count", 0, 0, 100000000);
  const bool record = !ctx.args.has("no-record");
  std::ofstream extra;
  if (ctx.args.has("log")) {
    extra.open(ctx.args.get("log"), std::ios::app);
    if (!extra) throw UsageError("cannot open --log file '" + ctx.args.get("log") + "'");
    extra << "unix_time,util_gpu_pct,temp_c,power_w,sm_mhz,mem_used_bytes\n";
  }
  const bool live = term::settings().interactive && count != 1 && !ctx.args.has("plain");
  term::installInterruptHandler();
  term::RawKeyboard kb;
  std::deque<double> hUtil, hTemp, hPow, hMem, hClk;
  const size_t cap = 48;
  if (live) std::cout << term::hideCursor();
  long long i = 0;
  for (;; ++i) {
    const Telemetry t = nvml.sample(d);
    if (record) appendTelemetryLog(d, t);
    if (extra) extra << unixTimeNow() << "," << optv(t.utilGpuPct, "") << "," << optv(t.temperatureC, "") << ","
                     << optv(t.powerW, "", 2) << "," << optv(t.smClockMHz, "") << "," << optv(t.memUsedBytes, "") << std::endl;
    push(hUtil, nanOrU(t.utilGpuPct), cap);
    push(hTemp, nanOr(t.temperatureC), cap);
    push(hPow, nanOr(t.powerW), cap);
    push(hMem, t.memUsedBytes && t.memTotalBytes ? 100.0 * static_cast<double>(*t.memUsedBytes) / static_cast<double>(*t.memTotalBytes) : NAN, cap);
    push(hClk, nanOrU(t.smClockMHz), cap);
    if (live) {
      std::string o = term::clearScreen();
      o += term::banner(d.name + "  " + isoTime(unixTimeNow()) + "  every " + std::to_string(interval) + " ms  " +
                        (record ? "(recording telemetry)  " : "") + "q / Ctrl+C to quit");
      o += "\n";
      auto line = [&](const std::string& label, double frac, const std::string& val, const std::deque<double>& h, double lo,
                      double hi) {
        o += "  " + term::padRight(label, 14) + term::coloredBar(frac, 28) + " " + term::padLeft(val, 16) + "  " +
             term::cyan(term::sparkline(std::vector<double>(h.begin(), h.end()), lo, hi)) + "\n";
      };
      line("GPU util", nanOrU(t.utilGpuPct) / 100.0, optv(t.utilGpuPct, " %"), hUtil, 0, 100);
      line("VRAM", hMem.back() / 100.0,
           t.memUsedBytes ? fmtBytes(static_cast<double>(*t.memUsedBytes)) : "N/A", hMem, 0, 100);
      line("Temperature", (nanOr(t.temperatureC) - 30.0) / 70.0, optv(t.temperatureC, " C"), hTemp, 30, 100);
      const double plim = t.powerLimitW ? *t.powerLimitW : 0;
      line("Power", plim > 0 ? nanOr(t.powerW) / plim : 0, optv(t.powerW, " W", 1), hPow, 0, plim > 0 ? plim : 100);
      const double cmax = t.maxSmClockMHz ? *t.maxSmClockMHz : 0;
      line("SM clock", cmax > 0 ? nanOrU(t.smClockMHz) / cmax : 0, optv(t.smClockMHz, " MHz"), hClk, 0, cmax > 0 ? cmax : 3000);
      o += "\n  " + term::padRight("Mem ctrl util", 14) + optv(t.utilMemPct, " %") + "    P-state " +
           (t.pstate ? "P" + std::to_string(*t.pstate) : std::string("N/A")) + "    Fan " + optv(t.fanPct, " %") + "\n";
      std::string reasons = "N/A";
      if (t.throttleReasons) {
        reasons.clear();
        for (const auto& s : decodeThrottleReasons(*t.throttleReasons)) reasons += (reasons.empty() ? "" : ", ") + s;
        if (isPerformanceLimiting(*t.throttleReasons)) reasons = term::yellow(reasons);
      }
      o += "  " + term::padRight("Clock limits", 14) + reasons + "\n";
      std::cout << o << std::flush;
    } else {
      std::cout << isoTime(unixTimeNow()) << "  util " << optv(t.utilGpuPct, "%") << "  temp " << optv(t.temperatureC, "C")
                << "  power " << optv(t.powerW, "W", 1) << "  sm " << optv(t.smClockMHz, "MHz") << "  vram "
                << (t.memUsedBytes ? fmtBytes(static_cast<double>(*t.memUsedBytes)) : "N/A") << std::endl;
    }
    if (count > 0 && i + 1 >= count) break;
    if (!sleepInterruptible(interval, kb)) break;
  }
  if (live) std::cout << term::showCursor() << "\n";
  return 0;
}

int cmdThermal(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  auto& nvml = Nvml::instance();
  const Telemetry now = nvml.sample(d);
  std::cout << term::banner("") << term::heading("Thermal & power state - " + d.name);
  term::Table t;
  t.headers({"Metric", "Value"});
  if (!nvml.available()) t.row({"NVML", term::yellow("unavailable: " + nvml.error())});
  else addTelemetryRows(t, now);
  std::cout << t.render();
  std::cout << term::dim("GPUX only observes thermal state and adapts its own kernel choices. It never changes clocks,\n"
                         "power limits, fan curves or firmware, and never bypasses hardware protections.\n");

  const double duration = ctx.args.getDouble("duration", 0.0, 0.0, 3600.0);
  if (duration <= 0) {
    std::cout << "\nRun a sustained-load test with: " << term::accent("gpux thermal --duration 60 --kernel matmul") << "\n";
    return 0;
  }

  // ---- sustained performance test ----------------------------------------
  const std::string kname = ctx.args.get("kernel", "matmul");
  auto w = makeWorkload(kname);
  const size_t size = selectedSize(ctx, *w);
  const uint64_t seed = static_cast<uint64_t>(ctx.args.getInt("seed", 42, 0, (1LL << 62)));
  w->setup(size, seed, d);
  LaunchConfig cfg = w->handTuned();
  std::string cfgSource = "fixed default";
  if (ctx.args.has("config")) { cfg = LaunchConfig::parse(ctx.args.get("config")); cfgSource = "--config"; }
  else if (auto e = tuningCache().lookup(d.uuid, w->name(), size, "performance", driverVersionString())) { cfg = e->config; cfgSource = "tuning cache"; }
  Stream s;
  auto v = runAndValidate(*w, cfg, s);
  if (!v.ok) throw Error("configuration " + cfg.str() + " failed validation: " + v.detail);
  ctx.info("sustained load: " + w->name() + " size " + std::to_string(size) + ", config " + cfg.str() + " (" + cfgSource +
           "), " + fmtFixed(duration, 0) + " s, 1 s windows; Ctrl+C to stop early");

  // Calibrate a batch to ~50 ms so the host checks the clock often without starving the GPU.
  auto cal = timeRuns(*w, cfg, 2, 20.0, 3, s);
  const double perRun = std::max(1e-3, summarize(cal).median);
  const int batch = std::max(1, static_cast<int>(50.0 / perRun));
  const Traffic tr = w->algorithmicTraffic();

  term::installInterruptHandler();
  struct Window { double t, runsPerSec, temp, power, clock; unsigned long long reasons; };
  std::vector<Window> wins;
  const auto e0 = nvml.energyMilliJoules(d);
  long long totalRuns = 0;
  const auto start = std::chrono::steady_clock::now();
  term::Table live;
  std::cout << "\n" << term::padRight("  time", 8) << term::padLeft("runs/s", 10) << term::padLeft(tr.flops > 0 ? "GFLOP/s" : "GB/s", 11)
            << term::padLeft("temp", 7) << term::padLeft("power", 9) << term::padLeft("SM MHz", 9) << "  limits\n";
  while (!term::interrupted()) {
    const auto ws = std::chrono::steady_clock::now();
    long long runs = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - ws).count() < 1.0) {
      for (int k = 0; k < batch; ++k) w->run(cfg, s);
      s.synchronize();
      runs += batch;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ws).count();
    totalRuns += runs;
    const Telemetry tel = nvml.sample(d);
    appendTelemetryLog(d, tel);
    Window win{std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), runs / sec,
               nanOr(tel.temperatureC), nanOr(tel.powerW), nanOrU(tel.smClockMHz), tel.throttleReasons ? *tel.throttleReasons : 0ULL};
    wins.push_back(win);
    const double rate = tr.flops > 0 ? win.runsPerSec * tr.flops / 1e9 : win.runsPerSec * tr.bytes / 1e9;
    std::string reasons;
    if (tel.throttleReasons) for (const auto& r : decodeThrottleReasons(*tel.throttleReasons)) reasons += r + " ";
    std::cout << term::padRight("  " + fmtFixed(win.t, 0) + "s", 8) << term::padLeft(fmtFixed(win.runsPerSec, 1), 10)
              << term::padLeft(fmtFixed(rate, 1), 11) << term::padLeft(std::isfinite(win.temp) ? fmtFixed(win.temp, 0) + "C" : "N/A", 7)
              << term::padLeft(std::isfinite(win.power) ? fmtFixed(win.power, 1) + "W" : "N/A", 9)
              << term::padLeft(std::isfinite(win.clock) ? fmtFixed(win.clock, 0) : "N/A", 9) << "  "
              << (tel.throttleReasons && isPerformanceLimiting(*tel.throttleReasons) ? term::yellow(reasons) : term::dim(reasons)) << "\n";
    if (win.t >= duration) break;
  }
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const auto e1 = nvml.energyMilliJoules(d);
  if (wins.empty()) return 0;

  auto avgRate = [&](size_t from, size_t to) {
    double s2 = 0; size_t n = 0;
    for (size_t k = from; k < to && k < wins.size(); ++k) { s2 += wins[k].runsPerSec; ++n; }
    return n ? s2 / static_cast<double>(n) : 0.0;
  };
  const size_t k = std::min<size_t>(3, wins.size());
  const double first = avgRate(0, k), last = avgRate(wins.size() - k, wins.size());
  double maxT = NAN, sumP = 0, minClk = NAN, maxClk = NAN;
  size_t nP = 0;
  unsigned long long anyReasons = 0;
  for (const auto& x : wins) {
    if (std::isfinite(x.temp)) maxT = std::isfinite(maxT) ? std::max(maxT, x.temp) : x.temp;
    if (std::isfinite(x.power)) { sumP += x.power; ++nP; }
    if (std::isfinite(x.clock)) {
      minClk = std::isfinite(minClk) ? std::min(minClk, x.clock) : x.clock;
      maxClk = std::isfinite(maxClk) ? std::max(maxClk, x.clock) : x.clock;
    }
    anyReasons |= x.reasons;
  }
  std::vector<double> series;
  for (const auto& x : wins) series.push_back(x.runsPerSec);
  term::Table sum;
  sum.headers({"Sustained performance", "Value"});
  sum.row({"Windows measured", std::to_string(wins.size()) + " (" + fmtFixed(elapsed, 1) + " s)"});
  sum.row({"Throughput trend", term::cyan(term::sparkline(series, 0, *std::max_element(series.begin(), series.end())))});
  sum.row({"Initial throughput (first " + std::to_string(k) + " s)", fmtFixed(first, 1) + " runs/s"});
  sum.row({"Final throughput (last " + std::to_string(k) + " s)", fmtFixed(last, 1) + " runs/s"});
  sum.row({"Change", first > 0 ? term::signedChange(last / first - 1.0, false) : "-"});
  sum.row({"Peak temperature", std::isfinite(maxT) ? fmtFixed(maxT, 0) + " C" : "N/A"});
  sum.row({"Average power", nP ? fmtFixed(sumP / static_cast<double>(nP), 1) + " W" : "N/A"});
  sum.row({"SM clock range", std::isfinite(minClk) ? fmtFixed(minClk, 0) + " - " + fmtFixed(maxClk, 0) + " MHz" : "N/A"});
  if (e0 && e1 && *e1 > *e0 && totalRuns > 0)
    sum.row({"Energy per run (measured)", fmtFixed(static_cast<double>(*e1 - *e0) / static_cast<double>(totalRuns), 3) + " mJ"});
  std::string rs;
  for (const auto& r : decodeThrottleReasons(anyReasons)) rs += (rs.empty() ? "" : ", ") + r;
  sum.row({"Clock limit reasons seen", isPerformanceLimiting(anyReasons) ? term::yellow(rs) : rs});
  std::cout << "\n" << sum.render();

  Json rec = Json::object();
  rec["type"] = "thermal"; rec["kernel"] = w->name(); rec["size"] = static_cast<double>(size); rec["config"] = cfg.str();
  rec["gpu"] = d.name; rec["uuid"] = d.uuid; rec["duration_s"] = elapsed; rec["initial_runs_per_s"] = first;
  rec["final_runs_per_s"] = last; if (std::isfinite(maxT)) rec["peak_temp_c"] = maxT;
  if (nP) rec["avg_power_w"] = sumP / static_cast<double>(nP);
  history().append(rec);
  return 0;
}

}  // namespace

void registerMonitorCommands() {
  auto& r = registry();
  r.push_back({"monitor", "Live GPU telemetry with bars and sparklines (records to the telemetry log)",
               "gpux monitor [--interval MS] [--count N] [--log FILE]",
               {{"interval", true, "MS", "sampling interval in milliseconds (default 1000)"},
                {"count", true, "N", "stop after N samples (default: until q / Ctrl+C)"},
                {"log", true, "FILE", "also append samples to this CSV file"},
                {"no-record", false, "", "do not write to the GPUX telemetry log"},
                {"plain", false, "", "one line per sample (no full-screen view)"},
                {"live", false, "", "full-screen live view (default on a terminal)"}},
               {"gpux monitor", "gpux monitor --interval 500", "gpux monitor --count 10 --plain"}, {}, cmdMonitor});
  r.push_back({"thermal", "Thermal/power state and sustained-load performance test",
               "gpux thermal [--duration S --kernel K --size N --config V:B:P]",
               {{"duration", true, "S", "run a sustained-load test for S seconds"},
                {"kernel", true, "NAME", "workload for the load test (default matmul)"},
                {"size", true, "N", "problem size for the load test"},
                {"config", true, "V:B:P", "explicit configuration (default: tuned, else fixed default)"},
                {"seed", true, "N", "input seed"}},
               {"gpux thermal", "gpux thermal --duration 120 --kernel matmul --size 4096"}, {}, cmdThermal});
}

}  // namespace cli
}  // namespace gpux
