#include "cli/app.hpp"

#include <algorithm>
#include <cstdio>
#include <iostream>

#include "core/format.hpp"
#include "gpux/benchmark.hpp"
#include "gpux/error.hpp"
#include "gpux/nvml.hpp"
#include "gpux/platform.hpp"
#include "gpux/version.hpp"
#include "visualization/terminal.hpp"

namespace gpux {
namespace cli {

namespace {
std::vector<OptionSpec> globalOptions() {
  return {{"device", true, "N", "CUDA device index (default 0, or $GPUX_DEVICE)"},
          {"no-color", false, "", "disable ANSI colours (also: NO_COLOR env)"},
          {"ascii", false, "", "ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)"},
          {"quiet", false, "", "suppress progress messages on stderr"},
          {"help", false, "", "show help for this command"}};
}
}  // namespace

void Context::info(const std::string& m) const {
  if (!quiet) std::cerr << term::dim(m) << std::endl;
}
void Context::warn(const std::string& m) const { std::cerr << term::yellow("warning: ") << m << std::endl; }
std::string Context::format(const std::string& def) const { return toLower(args.get("format", def)); }

std::vector<Command>& registry() {
  static std::vector<Command> r;
  return r;
}

DeviceInfo openDevice(const Context& ctx) {
  selectDevice(ctx.device);
  return queryDevice(ctx.device);
}

std::string driverVersionString() {
  auto& n = Nvml::instance();
  if (n.available()) return n.driverVersion();
  return "CUDA " + RuntimeVersions::format(runtimeVersions().driverApi);
}

Json deviceJson(const DeviceInfo& d) {
  Json j = Json::object();
  j["index"] = d.index; j["name"] = d.name; j["uuid"] = d.uuid; j["pci_bus_id"] = d.pciBusId;
  j["architecture"] = d.architecture;
  j["compute_capability"] = std::to_string(d.ccMajor) + "." + std::to_string(d.ccMinor);
  j["sm_count"] = d.smCount;
  if (d.coresPerSM) j["fp32_cores_derived"] = d.smCount * d.coresPerSM;
  j["total_memory_bytes"] = static_cast<double>(d.totalMemBytes);
  j["memory_bus_width_bits"] = d.memBusWidthBits;
  j["memory_clock_khz"] = d.memClockKHz;
  j["sm_clock_khz"] = d.smClockKHz;
  j["theoretical_bandwidth_gbs"] = d.theoreticalBandwidthGBs();
  j["theoretical_fp32_gflops"] = d.theoreticalFp32Gflops();
  j["l2_cache_bytes"] = static_cast<double>(d.l2Bytes);
  j["shared_mem_per_block"] = static_cast<double>(d.sharedPerBlock);
  j["shared_mem_per_block_optin"] = static_cast<double>(d.sharedPerBlockOptin);
  j["shared_mem_per_sm"] = static_cast<double>(d.sharedPerSM);
  j["registers_per_sm"] = d.regsPerSM;
  j["max_threads_per_block"] = d.maxThreadsPerBlock;
  j["max_threads_per_sm"] = d.maxThreadsPerSM;
  j["max_blocks_per_sm"] = d.maxBlocksPerSM;
  j["async_engines"] = d.asyncEngines;
  j["concurrent_kernels"] = d.concurrentKernels;
  j["cooperative_launch"] = d.cooperativeLaunch;
  j["managed_memory"] = d.managedMemory;
  j["memory_pools"] = d.memoryPools;
  j["ecc_enabled"] = d.eccEnabled;
  j["integrated"] = d.integrated;
  j["tensor_cores_by_architecture"] = d.tensorCoresByArch;
  return j;
}

Json environmentJson(const DeviceInfo& d) {
  Json j = Json::object();
  auto rv = runtimeVersions();
  j["gpux_version"] = kVersion;
  j["git_revision"] = kGitRevision;
  j["build_type"] = kBuildType;
  j["cuda_compiler"] = kCudaCompilerVersion;
  j["cuda_architectures"] = kCudaArchitectures;
  j["cuda_runtime"] = RuntimeVersions::format(rv.runtime);
  j["cuda_driver_api"] = RuntimeVersions::format(rv.driverApi);
  j["driver"] = driverVersionString();
  j["os"] = osDescription();
  j["host"] = hostName();
  j["host_memory_bytes"] = static_cast<double>(hostMemoryBytes());
  j["timestamp"] = unixTimeNow();
  j["device"] = deviceJson(d);
  return j;
}

History history() { return History(dataFile("history.jsonl")); }
TuningCache tuningCache() { return TuningCache(dataFile("tuning-cache.json")); }

std::vector<std::string> selectedKernels(const Context& ctx, const std::vector<std::string>& fallback) {
  if (ctx.args.has("all")) return workloadNames();
  auto list = ctx.args.getList("kernel");
  if (list.empty()) return fallback.empty() ? workloadNames() : fallback;
  for (auto& k : list) k = makeWorkload(k)->name();  // validates + normalises aliases
  return list;
}

size_t selectedSize(const Context& ctx, const Workload& w) {
  const uint64_t s = ctx.args.getCount("size", w.defaultSize());
  if (s < w.minSize() || s > w.maxSize())
    throw UsageError("--size for " + w.name() + " must be in [" + std::to_string(w.minSize()) + ", " +
                     std::to_string(w.maxSize()) + "] (" + w.sizeMeaning() + ")");
  return static_cast<size_t>(s);
}

std::string techniqueOf(const std::string& k, const std::string& v) {
  if (k == "matmul") {
    if (v == "naive") return "direct global-memory dot products";
    if (v == "tiled") return "shared-memory tiling";
    if (v == "regtile") return "2-D register tiling + shared-memory staging";
  } else if (k == "reduction") {
    if (v == "naive") return "interleaved shared-memory tree (divergent)";
    if (v == "seq") return "sequential addressing + grid-stride accumulation";
    if (v == "warp") return "warp-shuffle reduction + grid-stride";
    if (v == "warp4") return "warp-shuffle reduction + 128-bit vector loads";
  } else if (k == "transpose") {
    if (v == "naive") return "direct copy with strided stores";
    if (v == "tiled") return "shared-memory staging (coalesced both ways)";
    if (v == "padded") return "shared-memory staging + bank-conflict padding";
  } else if (k == "saxpy") {
    if (v == "scalar") return "one element per thread";
    if (v == "stride") return "grid-stride loop";
    if (v == "vec4") return "grid-stride loop + 128-bit vector access";
  } else if (k == "histogram") {
    if (v == "global") return "global-memory atomics";
    if (v == "shared") return "privatised shared-memory histogram";
    if (v == "shared4") return "privatised shared-memory histogram + vector loads";
  } else if (k == "scan") {
    if (v == "hillis") return "Hillis-Steele shared-memory scan";
    if (v == "warp") return "register + warp-shuffle work-efficient scan";
  }
  return v;
}

void printJson(const Json& j) { std::cout << j.dump(2) << std::endl; }

std::vector<OptionSpec> workloadOptions() {
  return {{"kernel", true, "NAME[,NAME]", "kernel(s): matmul, reduction, transpose, saxpy, histogram, scan"},
          {"all", false, "", "run every kernel"},
          {"size", true, "N", "problem size (e.g. 2048, 16M, 2^24); see 'gpux list'"},
          {"seed", true, "N", "random seed for reproducible inputs (default 42)"},
          {"format", true, "FMT", "output format: table, json, csv"}};
}

Json benchJson(const BenchResult& r) {
  Json j = Json::object();
  j["config"] = r.config.str();
  j["median_ms"] = r.ms.median; j["mean_ms"] = r.ms.mean; j["stddev_ms"] = r.ms.stddev;
  j["min_ms"] = r.ms.min; j["max_ms"] = r.ms.max; j["p95_ms"] = r.ms.p95; j["ci95_ms"] = r.ms.ci95;
  j["samples"] = static_cast<double>(r.ms.n);
  j["gflops"] = r.gflops; j["gbps"] = r.gbps;
  if (r.validated) { j["valid"] = r.validation.ok; j["max_error_over_tolerance"] = r.validation.maxErrorOverTol; }
  if (r.energy.joulesPerRun) j["joules_per_run"] = *r.energy.joulesPerRun;
  if (r.energy.avgPowerW) j["avg_power_w"] = *r.energy.avgPowerW;
  if (!r.energy.source.empty()) j["energy_source"] = r.energy.source;
  return j;
}

namespace {

const Command* findCommand(const std::string& name) {
  for (const auto& c : registry()) {
    if (c.name == name) return &c;
    for (const auto& a : c.aliases) if (a == name) return &c;
  }
  return nullptr;
}

void printCommandHelp(const Command& c) {
  std::cout << term::banner("") << "\n" << term::bold("gpux " + c.name) << " - " << c.summary << "\n\n";
  std::cout << term::bold("Usage: ") << c.usage << "\n";
  if (!c.aliases.empty()) {
    std::cout << term::bold("Aliases: ");
    for (size_t i = 0; i < c.aliases.size(); ++i) std::cout << (i ? ", " : "") << c.aliases[i];
    std::cout << "\n";
  }
  auto print = [](const std::vector<OptionSpec>& opts) {
    for (const auto& o : opts) {
      std::string lhs = "  --" + o.name + (o.takesValue ? " <" + o.valueName + ">" : "");
      std::cout << term::padRight(term::accent(lhs), 30) << " " << o.help << "\n";
    }
  };
  if (!c.options.empty()) { std::cout << "\n" << term::bold("Options:") << "\n"; print(c.options); }
  std::cout << "\n" << term::bold("Global options:") << "\n";
  print(globalOptions());
  if (!c.examples.empty()) {
    std::cout << "\n" << term::bold("Examples:") << "\n";
    for (const auto& e : c.examples) std::cout << "  " << term::dim("$ ") << e << "\n";
  }
}

void printOverview() {
  std::cout << term::banner("v" + std::string(kVersion) + "  -  CLI-only CUDA kernel optimisation, benchmarking and telemetry") << "\n";
  std::cout << term::bold("Usage: ") << "gpux <command> [options]\n";
  struct Group { const char* title; std::vector<const char*> cmds; };
  const Group groups[] = {
      {"System", {"info", "devices", "doctor", "status", "list", "version"}},
      {"Monitoring", {"monitor", "thermal", "dashboard"}},
      {"Performance", {"benchmark", "autotune", "optimize", "compare"}},
      {"Memory", {"memory"}},
      {"History & visualisation", {"heatmap", "history", "report"}},
      {"Research", {"research"}},
      {"Configuration", {"config", "cache", "reset", "help"}},
  };
  for (const auto& g : groups) {
    std::cout << "\n" << term::bold(g.title) << "\n";
    for (const char* n : g.cmds)
      if (const Command* c = findCommand(n)) std::cout << "  " << term::padRight(term::accent(c->name), 14) << c->summary << "\n";
  }
  std::cout << "\nRun " << term::accent("gpux help <command>") << " for command options.\n";
}

}  // namespace

int runApp(int argc, char** argv) {
  registerSystemCommands();
  registerMonitorCommands();
  registerBenchmarkCommands();
  registerOptimizeCommands();
  registerMemoryCommands();
  registerVisualCommands();
  registerResearchCommands();

  std::vector<std::string> raw(argv + 1, argv + argc);
  // Pre-scan for presentation flags so even usage errors honour them.
  const bool noColor = std::find(raw.begin(), raw.end(), "--no-color") != raw.end();
  const bool ascii = std::find(raw.begin(), raw.end(), "--ascii") != raw.end();
  term::init(noColor, ascii);

  if (raw.empty() || raw[0] == "--help" || raw[0] == "-h") { printOverview(); return 0; }
  if (raw[0] == "--version" || raw[0] == "-V") raw[0] = "version";

  std::string cmdName = raw[0];
  if (cmdName == "help") {
    if (raw.size() > 1) {
      if (const Command* c = findCommand(raw[1])) { printCommandHelp(*c); return 0; }
      throw UsageError("unknown command '" + raw[1] + "'");
    }
    printOverview();
    return 0;
  }
  const Command* cmd = findCommand(cmdName);
  if (!cmd) {
    std::vector<std::string> names;
    for (const auto& c : registry()) names.push_back(c.name);
    std::string msg = "unknown command '" + cmdName + "'";
    const std::string s = suggest(cmdName, names);
    if (!s.empty()) msg += " (did you mean '" + s + "'?)";
    throw UsageError(msg + "\nRun 'gpux help' for the list of commands.");
  }
  std::vector<OptionSpec> allowed = cmd->options;
  for (auto& g : globalOptions()) allowed.push_back(g);
  Context ctx;
  ctx.args = parse(std::vector<std::string>(raw.begin() + 1, raw.end()), cmd->name, allowed);
  if (ctx.args.has("help")) { printCommandHelp(*cmd); return 0; }
  ctx.quiet = ctx.args.has("quiet");
  long long defDevice = 0;
  if (const char* e = std::getenv("GPUX_DEVICE")) defDevice = std::atoll(e);
  ctx.device = static_cast<int>(ctx.args.getInt("device", defDevice, 0, 63));
  return cmd->run(ctx);
}

}  // namespace cli
}  // namespace gpux
