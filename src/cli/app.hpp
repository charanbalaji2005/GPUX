#pragma once
// CLI application context, command registry and shared helpers.
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cli/args.hpp"
#include "gpux/benchmark.hpp"
#include "gpux/cache.hpp"
#include "gpux/device.hpp"
#include "gpux/history.hpp"
#include "gpux/json.hpp"
#include "gpux/nvml.hpp"
#include "gpux/workload.hpp"
#include "visualization/terminal.hpp"

namespace gpux {
namespace cli {

struct Context {
  Args args;
  bool quiet = false;
  int device = 0;
  /// Progress / diagnostics go to stderr so stdout stays machine-readable.
  void info(const std::string& msg) const;
  void warn(const std::string& msg) const;
  std::string format(const std::string& def = "table") const;
  bool json() const { return format() == "json"; }
};

struct Command {
  std::string name;
  std::string summary;
  std::string usage;
  std::vector<OptionSpec> options;
  std::vector<std::string> examples;
  std::vector<std::string> aliases;
  std::function<int(Context&)> run;
};

std::vector<Command>& registry();
void registerSystemCommands();
void registerMonitorCommands();
void registerBenchmarkCommands();
void registerOptimizeCommands();
void registerMemoryCommands();
void registerVisualCommands();
void registerResearchCommands();
void registerProfileCommands();

int runApp(int argc, char** argv);

// ---- shared helpers ------------------------------------------------------
DeviceInfo openDevice(const Context& ctx);
std::string driverVersionString();
Json deviceJson(const DeviceInfo& d);
Json environmentJson(const DeviceInfo& d);
History history();
TuningCache tuningCache();
/// Kernels selected by --kernel a,b / --all (default: `fallback`, empty = all).
std::vector<std::string> selectedKernels(const Context& ctx, const std::vector<std::string>& fallback);
/// --size for this workload (default if absent); validates the range.
size_t selectedSize(const Context& ctx, const Workload& w);
std::string techniqueOf(const std::string& kernel, const std::string& variant);
/// True for compute-bound workloads (>= 4 FLOP per DRAM byte): report GFLOP/s instead of GB/s.
bool reportsFlops(const Workload& w);
/// Throws UsageError if --backend names a backend this binary was not built for.
void checkBackend(const Context& ctx);
void printJson(const Json& j);
/// Options shared by commands that run workloads.
std::vector<OptionSpec> workloadOptions();
Json benchJson(const BenchResult& r);
void addTelemetryRows(term::Table& t, const Telemetry& tel);

/// Telemetry log (CSV in the data directory) feeding the utilization/temperature heatmaps.
struct TelemetryRow {
  long long time = 0;
  std::string uuid;
  double utilGpu = NAN, utilMem = NAN, tempC = NAN, powerW = NAN, smMHz = NAN, memUsed = NAN;
};
void appendTelemetryLog(const DeviceInfo& d, const Telemetry& t);
std::vector<TelemetryRow> readTelemetryLog(const std::string& uuidFilter);

}  // namespace cli
}  // namespace gpux
