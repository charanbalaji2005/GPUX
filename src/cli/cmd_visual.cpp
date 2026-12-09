#include <algorithm>
#include <chrono>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#include "cli/app.hpp"
#include "core/format.hpp"
#include "gpux/cost_model.hpp"
#include "gpux/error.hpp"
#include "gpux/platform.hpp"
#include "visualization/heatmap.hpp"

namespace gpux {
namespace cli {

namespace {

/// Current device if one is usable; history views still work without a GPU.
std::optional<DeviceInfo> tryDevice(const Context& ctx) {
  try { return openDevice(ctx); } catch (const std::exception&) { return std::nullopt; }
}

/// For multi-result records (sweeps) the fastest result is representative.
const Json* bestResult(const Json& r) {
  const Json* best = nullptr;
  for (const auto& x : r.at("results").items())
    if (!best || x.at("median_ms").asNumber(1e300) < best->at("median_ms").asNumber(1e300)) best = &x;
  return best;
}

std::string recConfig(const Json& r) {
  if (r.contains("best_config")) return r.at("best_config").asString();
  if (r.contains("after_config")) return r.at("after_config").asString();
  if (r.contains("config")) return r.at("config").asString();
  const Json* b = bestResult(r);
  return b ? b->at("config").asString() : "";
}
double recBestMs(const Json& r) {
  if (r.contains("best_ms")) return r.at("best_ms").asNumber();
  if (r.contains("after_ms")) return r.at("after_ms").asNumber();
  const Json* b = bestResult(r);
  return b ? b->at("median_ms").asNumber(NAN) : NAN;
}
double recBaselineMs(const Json& r) {
  if (r.contains("baseline_ms")) return r.at("baseline_ms").asNumber();
  if (r.contains("before_ms")) return r.at("before_ms").asNumber();
  return NAN;
}
double recSpeedup(const Json& r) {
  if (r.contains("speedup")) return r.at("speedup").asNumber();
  if (r.at("type").asString() == "sweep") {
    const double b = recBaselineMs(r), m = recBestMs(r);
    if (b > 0 && m > 0) return b / m;
  }
  return NAN;
}
std::string recValid(const Json& r) {
  if (r.contains("valid")) return r.at("valid").asBool() ? "PASS" : "FAIL";
  if (r.contains("after_valid")) return r.at("after_valid").asBool() && r.at("before_valid").asBool() ? "PASS" : "FAIL";
  const auto& res = r.at("results").items();
  if (!res.empty() && res.front().contains("valid")) {
    bool all = true;
    for (const auto& x : res) all = all && x.at("valid").asBool(true);
    return all ? "PASS" : "FAIL";
  }
  return "";
}
std::string recResult(const Json& r) {
  const std::string type = r.at("type").asString();
  if (type == "stream") return fmtFixed(r.at("throughput_gbs").asNumber(), 2) + " GB/s";
  if (type == "thermal") return fmtFixed(r.at("final_runs_per_s").asNumber(), 1) + " runs/s";
  const double ms = recBestMs(r);
  return std::isfinite(ms) ? fmtTimeMs(ms) : "";
}

std::vector<Json> filtered(const Context& ctx) {
  auto recs = history().load();
  const std::string type = ctx.args.get("type");
  const std::string kernel = ctx.args.has("kernel") ? makeWorkload(ctx.args.get("kernel"))->name() : "";
  const double days = ctx.args.getDouble("days", 0, 0, 100000);
  const long long cutoff = days > 0 ? unixTimeNow() - static_cast<long long>(days * 86400) : 0;
  std::vector<Json> out;
  for (auto& r : recs) {
    if (!type.empty() && r.at("type").asString() != type) continue;
    if (!kernel.empty() && r.at("kernel").asString() != kernel) continue;
    if (static_cast<long long>(r.at("time").asNumber()) < cutoff) continue;
    out.push_back(r);
  }
  return out;
}

std::string timeOfDay(long long t) {
  const std::string s = isoTime(t);
  return s.size() >= 19 ? s.substr(11, 8) : s;
}

std::string renderSampleGrid(const std::vector<TelemetryRow>& rows, bool temperature) {
  const int perRow = std::max(10, std::min(60, (term::width() - 14) / 2));
  std::vector<double> v;
  std::vector<std::string> labels;
  for (size_t i = 0; i < rows.size(); ++i) {
    v.push_back(temperature ? rows[i].tempC : rows[i].utilGpu);
    if (i % static_cast<size_t>(perRow) == 0) labels.push_back(timeOfDay(rows[i].time));
  }
  return viz::sampleGrid(v, labels, perRow, temperature ? viz::Scale::Temperature : viz::Scale::Utilization);
}

int cmdHeatmap(Context& ctx) {
  const std::string type = toLower(ctx.args.get("type", "activity"));
  std::cout << term::banner("");
  if (type == "activity") {
    const int days = static_cast<int>(ctx.args.getInt("days", 365, 7, 371));
    std::vector<long long> times;
    for (const auto& r : history().load()) times.push_back(static_cast<long long>(r.at("time").asNumber()));
    std::cout << term::heading("Optimization activity (one cell per day, from the GPUX experiment history)") << "\n";
    std::cout << viz::activityCalendar(times, days, term::width(), "experiments");
    if (times.empty()) std::cout << term::dim("  No experiments recorded yet - run 'gpux benchmark', 'gpux optimize' or 'gpux compare'.") << "\n";
    return 0;
  }
  if (type == "utilization" || type == "temperature") {
    const bool temp = type == "temperature";
    auto dev = tryDevice(ctx);
    const std::string uuid = dev ? dev->uuid : "";
    const size_t samples = static_cast<size_t>(ctx.args.getInt("samples", 600, 10, 1000000));
    if (ctx.args.has("live")) {
      if (!dev) throw Error("--live requires a GPU");
      auto& nvml = Nvml::instance();
      if (!nvml.available()) throw Error("NVML unavailable: " + nvml.error());
      const int interval = static_cast<int>(ctx.args.getInt("interval", 1000, 100, 60000));
      term::installInterruptHandler();
      term::RawKeyboard kb;
      std::deque<TelemetryRow> buf;
      for (const auto& r : readTelemetryLog(uuid)) buf.push_back(r);
      while (!term::interrupted()) {
        const Telemetry t = nvml.sample(*dev);
        appendTelemetryLog(*dev, t);
        TelemetryRow r;
        r.time = unixTimeNow();
        r.utilGpu = t.utilGpuPct ? *t.utilGpuPct : NAN;
        r.tempC = t.temperatureC ? *t.temperatureC : NAN;
        buf.push_back(r);
        while (buf.size() > samples) buf.pop_front();
        std::cout << term::clearScreen() << term::banner(dev->name + "  live " + type + " heatmap  -  q / Ctrl+C to quit") << "\n"
                  << renderSampleGrid(std::vector<TelemetryRow>(buf.begin(), buf.end()), temp) << std::flush;
        bool stop = false;
        for (int waited = 0; waited < interval && !stop; waited += 25) {
          const int k = kb.poll();
          stop = term::interrupted() || k == 'q' || k == 'Q';
          std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        if (stop) break;
      }
      return 0;
    }
    auto rows = readTelemetryLog(uuid);
    if (rows.size() > samples) rows.erase(rows.begin(), rows.end() - static_cast<long>(samples));
    std::cout << term::heading(std::string(temp ? "GPU temperature" : "GPU utilization") + " samples (telemetry log" +
                               (dev ? ", " + dev->name : "") + ")") << "\n";
    if (rows.empty()) {
      std::cout << "  No telemetry recorded yet. Telemetry is recorded by " << term::accent("gpux monitor") << ", "
                << term::accent("gpux dashboard") << " and " << term::accent("gpux thermal --duration N") << ",\n"
                << "  or run " << term::accent("gpux heatmap --type " + type + " --live") << ".\n";
      return 0;
    }
    std::cout << renderSampleGrid(rows, temp);
    std::cout << term::dim("\n  " + std::to_string(rows.size()) + " samples from " + isoTime(rows.front().time) + " to " + isoTime(rows.back().time) +
                           (temp ? ". The warning colour is informational; the GPU's own thermal protection is always in control." : ""))
              << "\n";
    return 0;
  }
  if (type == "speedup") {
    auto w = makeWorkload(ctx.args.get("kernel", "matmul"));
    auto dev = tryDevice(ctx);
    // Latest measurement per (size, config): prefer full sweeps, then tuning searches.
    std::map<size_t, std::map<std::string, double>> grid;
    std::map<size_t, int> sourceRank;
    for (const auto& r : history().load()) {
      if (r.at("kernel").asString() != w->name()) continue;
      if (dev && r.contains("uuid") && r.at("uuid").asString() != dev->uuid) continue;
      const std::string t = r.at("type").asString();
      const int rank = t == "sweep" ? 2 : (t == "autotune" ? 1 : 0);
      if (!rank) continue;
      const size_t size = static_cast<size_t>(r.at("size").asNumber());
      const double base = r.at("baseline_ms").asNumber(NAN);
      if (!std::isfinite(base) || base <= 0) continue;
      if (sourceRank.count(size) && sourceRank[size] > rank) continue;
      sourceRank[size] = rank;
      auto& row = grid[size];
      row.clear();
      if (t == "sweep") {
        for (const auto& x : r.at("results").items())
          if (x.at("median_ms").asNumber() > 0) row[x.at("config").asString()] = base / x.at("median_ms").asNumber();
      } else {
        for (const auto& x : r.at("candidates").items())
          if (x.contains("search_ms") && x.at("search_ms").asNumber() > 0) row[x.at("config").asString()] = base / x.at("search_ms").asNumber();
      }
    }
    std::cout << term::heading("Measured speedup by configuration and size - " + w->name()) << "\n";
    if (grid.empty()) {
      std::cout << "  No measurements yet. Populate with e.g.\n    " << term::accent("gpux benchmark --kernel " + w->name() + " --sweep --size <N>")
                << "  (repeat for several sizes)\n";
      return 0;
    }
    std::vector<std::string> rows, cols;
    std::vector<size_t> sizes;
    for (const auto& kv : grid) { sizes.push_back(kv.first); cols.push_back(fmtSize(static_cast<double>(kv.first))); }
    std::set<std::string> seen;
    for (const auto& c : w->candidates()) {
      for (const auto& kv : grid) if (kv.second.count(c.str())) { rows.push_back(c.str()); break; }
      seen.insert(c.str());
    }
    std::vector<std::vector<std::optional<double>>> cells;
    for (const auto& rname : rows) {
      std::vector<std::optional<double>> line;
      for (size_t s : sizes) {
        auto it = grid[s].find(rname);
        line.push_back(it == grid[s].end() ? std::nullopt : std::optional<double>(it->second));
      }
      cells.push_back(line);
    }
    std::cout << viz::speedupMatrix(rows, cols, cells);
    bool anyTune = false;
    for (auto& kv : sourceRank) anyTune |= kv.second == 1;
    if (anyTune) std::cout << term::dim("  Columns from 'autotune' use search-phase medians; '-' = not evaluated. Use --sweep for full rows.") << "\n";
    return 0;
  }
  if (type == "occupancy") {
    const DeviceInfo d = openDevice(ctx);
    auto w = makeWorkload(ctx.args.get("kernel", "matmul"));
    const size_t size = selectedSize(ctx, *w);
    w->setup(std::min<size_t>(size, w->defaultSize()), 1, d);
    std::cout << term::heading("Theoretical occupancy per configuration - " + w->name() + " on " + d.name) << "\n";
    term::Table t;
    t.headers({"Config", "Occupancy (estimated)", "", "Blocks/SM", "Regs/thread", "Static smem"});
    for (const auto& c : w->candidates()) {
      auto p = predict(*w, c, d);
      if (!p.feasible) { t.row({c.str(), term::dim("infeasible: " + p.reason), "", "", "", ""}); continue; }
      t.row({c.str(), term::coloredBar(p.occupancy, 24, 101, 101), fmtPercent(p.occupancy, 0), std::to_string(p.activeBlocksPerSM),
             std::to_string(p.registersPerThread), fmtBytes(static_cast<double>(p.staticSmemBytes))});
    }
    std::cout << t.render()
              << term::dim("  Estimated with cudaOccupancyMaxActiveBlocksPerMultiprocessor from the compiled kernels' real register and\n"
                           "  shared-memory usage. Per-SM *measured* activity requires profiler counters (Nsight Compute) and is not shown.")
              << "\n";
    return 0;
  }
  throw UsageError("unknown heatmap type '" + type + "' (activity, utilization, temperature, speedup, occupancy)");
}

int cmdHistory(Context& ctx) {
  auto recs = filtered(ctx);
  const size_t limit = static_cast<size_t>(ctx.args.getInt("limit", 25, 1, 1000000));
  if (ctx.json()) {
    Json arr = Json::array();
    for (size_t i = recs.size() > limit ? recs.size() - limit : 0; i < recs.size(); ++i) arr.push(recs[i]);
    printJson(arr);
    return 0;
  }
  if (recs.empty()) { std::cout << "No matching experiments recorded yet.\n"; return 0; }
  std::map<std::string, int> byType;
  for (const auto& r : recs) ++byType[r.at("type").asString()];
  term::Table t;
  t.headers({"When", "Type", "Kernel", "Size", "Config", "Result", "Speedup", "Valid"});
  for (size_t i = recs.size() > limit ? recs.size() - limit : 0; i < recs.size(); ++i) {
    const auto& r = recs[i];
    const double sp = recSpeedup(r);
    const std::string v = recValid(r);
    t.row({isoTime(static_cast<long long>(r.at("time").asNumber())), r.at("type").asString(), r.at("kernel").asString(),
           r.contains("size") ? fmtSize(r.at("size").asNumber()) : "", recConfig(r), recResult(r),
           std::isfinite(sp) ? (sp > 1.02 ? term::green(fmtFixed(sp, 2) + "x") : fmtFixed(sp, 2) + "x") : "",
           v == "PASS" ? term::green(v) : (v == "FAIL" ? term::red(v) : v)});
  }
  std::cout << t.render();
  std::string summary;
  for (const auto& kv : byType) summary += kv.first + ": " + std::to_string(kv.second) + "  ";
  std::cout << term::dim("  " + std::to_string(recs.size()) + " record(s) - " + summary + "| " + history().path()) << "\n";
  return 0;
}

std::string csvEscape(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string o = "\"";
  for (char c : s) { if (c == '"') o += '"'; o += c; }
  return o + "\"";
}
std::string latexEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '_' || c == '%' || c == '&' || c == '#' || c == '$') o += '\\';
    o += c;
  }
  return o;
}

int cmdReport(Context& ctx) {
  auto recs = filtered(ctx);
  const std::string fmt = toLower(ctx.args.get("format", "markdown"));
  std::ostringstream out;
  const std::vector<std::string> cols = {"id", "time", "type", "kernel", "size", "gpu", "strategy", "objective", "config",
                                         "baseline_ms", "result_ms", "speedup", "valid", "tuning_s", "evaluations"};
  auto num = [](double v, int dec) { return std::isfinite(v) ? fmtFixed(v, dec) : std::string(); };
  auto rowOf = [&](const Json& r) {
    return std::vector<std::string>{
        r.at("id").asString(), isoTime(static_cast<long long>(r.at("time").asNumber()), false), r.at("type").asString(),
        r.at("kernel").asString(), r.contains("size") ? num(r.at("size").asNumber(), 0) : "", r.at("gpu").asString(),
        r.at("strategy").asString(), r.at("objective").asString(), recConfig(r), num(recBaselineMs(r), 6), num(recBestMs(r), 6),
        num(recSpeedup(r), 4), recValid(r), r.contains("tuning_s") ? num(r.at("tuning_s").asNumber(), 3) : "",
        r.contains("evaluations") ? num(r.at("evaluations").asNumber(), 0) : ""};
  };
  if (fmt == "json") {
    Json arr = Json::array();
    for (const auto& r : recs) arr.push(r);
    out << arr.dump(2) << "\n";
  } else if (fmt == "csv") {
    for (size_t i = 0; i < cols.size(); ++i) out << (i ? "," : "") << cols[i];
    out << "\n";
    for (const auto& r : recs) {
      auto row = rowOf(r);
      for (size_t i = 0; i < row.size(); ++i) out << (i ? "," : "") << csvEscape(row[i]);
      out << "\n";
    }
  } else if (fmt == "markdown" || fmt == "md") {
    out << "# GPUX experiment report\n\nGenerated " << isoTime(unixTimeNow()) << " from " << recs.size()
        << " recorded experiment(s). All values are measurements recorded by GPUX on the listed GPU.\n\n";
    out << "| When (UTC) | Type | Kernel | Size | GPU | Config | Baseline | Result | Speedup | Valid |\n|---|---|---|---|---|---|---|---|---|---|\n";
    for (const auto& r : recs) {
      auto row = rowOf(r);
      out << "| " << row[1] << " | " << row[2] << " | " << row[3] << " | " << row[4] << " | " << row[5] << " | `" << row[8] << "` | "
          << (row[9].empty() ? "" : fmtTimeMs(recBaselineMs(r))) << " | " << recResult(r) << " | "
          << (row[11].empty() ? "" : fmtFixed(recSpeedup(r), 2) + "x") << " | " << row[12] << " |\n";
    }
  } else if (fmt == "latex" || fmt == "tex") {
    out << "% Generated by gpux report - measured values only\n\\begin{table}[t]\n\\centering\n\\small\n"
        << "\\begin{tabular}{llrlrrrl}\n\\toprule\nType & Kernel & Size & Config & Baseline (ms) & Result (ms) & Speedup & Valid \\\\\n\\midrule\n";
    for (const auto& r : recs) {
      auto row = rowOf(r);
      out << latexEscape(row[2]) << " & " << latexEscape(row[3]) << " & " << row[4] << " & \\texttt{" << latexEscape(row[8]) << "} & "
          << num(recBaselineMs(r), 4) << " & " << num(recBestMs(r), 4) << " & " << num(recSpeedup(r), 2) << " & " << row[12] << " \\\\\n";
    }
    out << "\\bottomrule\n\\end{tabular}\n\\caption{GPUX measurements.}\n\\label{tab:gpux}\n\\end{table}\n";
  } else {
    throw UsageError("--format must be csv, json, markdown or latex");
  }
  if (ctx.args.has("out")) {
    std::ofstream f(ctx.args.get("out"));
    if (!f) throw UsageError("cannot write '" + ctx.args.get("out") + "'");
    f << out.str();
    std::cout << "Wrote " << recs.size() << " record(s) to " << ctx.args.get("out") << "\n";
  } else {
    std::cout << out.str();
  }
  return 0;
}

int cmdDashboard(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  auto& nvml = Nvml::instance();
  const int interval = static_cast<int>(ctx.args.getInt("interval", 1000, 200, 60000));
  const bool live = term::settings().interactive && !ctx.args.has("once");
  term::installInterruptHandler();
  term::RawKeyboard kb;
  std::deque<double> hU, hT, hP;
  if (live) std::cout << term::hideCursor();
  for (;;) {
    const Telemetry t = nvml.sample(d);
    appendTelemetryLog(d, t);
    auto pushq = [](std::deque<double>& q, double v) { q.push_back(v); while (q.size() > 40) q.pop_front(); };
    pushq(hU, t.utilGpuPct ? *t.utilGpuPct : NAN);
    pushq(hT, t.temperatureC ? *t.temperatureC : NAN);
    pushq(hP, t.powerW ? *t.powerW : NAN);
    auto recs = history().load();

    std::string o = live ? term::clearScreen() : "";
    o += term::banner("Dashboard  " + term::dim(isoTime(unixTimeNow())) + (live ? term::dim("   q / Ctrl+C to quit") : ""));
    o += "\n " + term::accent(term::dot()) + " " + term::bold(d.name) + term::dim("  " + d.architecture + "  cc " + std::to_string(d.ccMajor) + "." +
         std::to_string(d.ccMinor) + "  " + std::to_string(d.smCount) + " SMs  " + fmtBytes(static_cast<double>(d.totalMemBytes)) +
         "  driver " + driverVersionString()) + "\n";
    o += term::heading("Live GPU resources");
    if (!t.valid) o += term::dim("  telemetry unavailable (" + nvml.error() + ")\n");
    else {
      auto line = [&](const std::string& l, double f, const std::string& v, const std::deque<double>& h, double lo, double hi) {
        o += "  " + term::padRight(l, 13) + term::coloredBar(f, 26) + " " + term::padLeft(v, 14) + "  " +
             term::cyan(term::sparkline(std::vector<double>(h.begin(), h.end()), lo, hi)) + "\n";
      };
      line("Utilization", t.utilGpuPct ? *t.utilGpuPct / 100.0 : 0, t.utilGpuPct ? std::to_string(*t.utilGpuPct) + " %" : "N/A", hU, 0, 100);
      line("Temperature", t.temperatureC ? (*t.temperatureC - 30) / 70.0 : 0, t.temperatureC ? fmtFixed(*t.temperatureC, 0) + " C" : "N/A", hT, 30, 100);
      const double lim = t.powerLimitW ? *t.powerLimitW : 100;
      line("Power", t.powerW ? *t.powerW / lim : 0, t.powerW ? fmtFixed(*t.powerW, 1) + " W" : "N/A", hP, 0, lim);
      if (t.memUsedBytes && t.memTotalBytes) {
        const double f = static_cast<double>(*t.memUsedBytes) / static_cast<double>(*t.memTotalBytes);
        o += "  " + term::padRight("VRAM", 13) + term::coloredBar(f, 26) + " " +
             term::padLeft(fmtBytes(static_cast<double>(*t.memUsedBytes)), 14) + "\n";
      }
    }
    // Optimization engine summary from the most recent tuning record.
    o += term::heading("Optimization engine");
    const Json* lastTune = nullptr;
    std::map<std::string, double> bestSpeedup;
    for (const auto& r : recs) {
      if (r.at("uuid").asString() != d.uuid) continue;
      if (r.at("type").asString() == "autotune") lastTune = &r;
      const std::string ty = r.at("type").asString();
      if ((ty == "compare" || ty == "autotune") && r.at("speedup").asNumber() > bestSpeedup[r.at("kernel").asString()])
        bestSpeedup[r.at("kernel").asString()] = r.at("speedup").asNumber();
    }
    if (lastTune) {
      const auto& r = *lastTune;
      o += "  Last tuning   " + term::bold(r.at("kernel").asString()) + " size " + fmtSize(r.at("size").asNumber()) + "  -> " +
           term::accent(r.at("best_config").asString()) + "  (" + r.at("strategy").asString() + ", " + r.at("objective").asString() + ")  " +
           term::green(fmtFixed(r.at("speedup").asNumber(), 2) + "x") + term::dim("  " + isoTime(static_cast<long long>(r.at("time").asNumber()))) + "\n";
    } else {
      o += term::dim("  No tuning yet on this GPU - run 'gpux optimize --all'.\n");
    }
    if (!bestSpeedup.empty()) {
      o += "  Best measured kernel speedups: ";
      for (const auto& kv : bestSpeedup) o += kv.first + " " + term::green(fmtFixed(kv.second, 2) + "x") + "  ";
      o += "\n";
    }
    o += term::heading("Recent experiments");
    size_t shown = 0;
    for (auto it = recs.rbegin(); it != recs.rend() && shown < 5; ++it, ++shown) {
      const auto& r = *it;
      o += "  " + term::dim(isoTime(static_cast<long long>(r.at("time").asNumber()))) + "  " + term::padRight(r.at("type").asString(), 10) +
           term::padRight(r.at("kernel").asString(), 15) + term::padRight(recConfig(r), 18) + term::padLeft(recResult(r), 14) + "\n";
    }
    if (recs.empty()) o += term::dim("  none yet\n");
    o += term::heading("Activity (last 16 weeks)");
    std::vector<long long> times;
    for (const auto& r : recs) times.push_back(static_cast<long long>(r.at("time").asNumber()));
    o += viz::activityCalendar(times, 112, term::width(), "experiments");
    std::cout << o << std::flush;
    if (!live) break;
    bool stop = false;
    for (int waited = 0; waited < interval && !stop; waited += 25) {
      const int k = kb.poll();
      stop = term::interrupted() || k == 'q' || k == 'Q';
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    if (stop) break;
  }
  if (live) std::cout << term::showCursor() << "\n";
  return 0;
}

}  // namespace

void registerVisualCommands() {
  auto& r = registry();
  r.push_back({"heatmap", "GitHub-style activity, telemetry, speedup and occupancy heatmaps",
               "gpux heatmap --type activity|utilization|temperature|speedup|occupancy",
               {{"type", true, "T", "activity (default), utilization, temperature, speedup, occupancy"},
                {"days", true, "N", "days shown in the activity calendar (default 365)"},
                {"kernel", true, "K", "kernel for speedup / occupancy maps (default matmul)"},
                {"size", true, "N", "problem size for the occupancy map"},
                {"samples", true, "N", "telemetry samples shown (default 600)"},
                {"live", false, "", "sample and redraw continuously (utilization / temperature)"},
                {"interval", true, "MS", "sampling interval for --live (default 1000)"}},
               {"gpux heatmap", "gpux heatmap --type activity --days 365", "gpux heatmap --type utilization --live",
                "gpux heatmap --type temperature", "gpux heatmap --type speedup --kernel matmul", "gpux heatmap --type occupancy --kernel reduction"},
               {}, cmdHeatmap});
  const std::vector<OptionSpec> filters = {{"type", true, "T", "only records of this type (benchmark, sweep, autotune, compare, stream, thermal)"},
                                           {"kernel", true, "K", "only this kernel"},
                                           {"days", true, "N", "only the last N days"}};
  auto ho = filters;
  ho.push_back({"limit", true, "N", "show at most N records (default 25)"});
  ho.push_back({"format", true, "FMT", "table or json"});
  r.push_back({"history", "Recorded experiments (benchmarks, tuning, comparisons, streaming)", "gpux history [--days N] [--limit N]",
               ho, {"gpux history", "gpux history --days 365 --type compare"}, {}, cmdHistory});
  auto ro = filters;
  ro.push_back({"format", true, "FMT", "markdown (default), csv, json, latex"});
  ro.push_back({"out", true, "FILE", "write to a file instead of stdout"});
  r.push_back({"report", "Export recorded measurements as CSV, JSON, Markdown or LaTeX", "gpux report --format csv [--out FILE]",
               ro, {"gpux report --format csv --out results.csv", "gpux report --format latex --type compare"}, {}, cmdReport});
  r.push_back({"dashboard", "Full-screen terminal dashboard (telemetry, tuning, history, activity)", "gpux dashboard [--interval MS]",
               {{"interval", true, "MS", "refresh interval (default 1000)"}, {"once", false, "", "render once and exit"}},
               {"gpux dashboard"}, {"dash"}, cmdDashboard});
}

}  // namespace cli
}  // namespace gpux
