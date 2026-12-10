// gpux profile: measured, roofline-based bottleneck analysis of kernel configurations.
//
// For each configuration it combines
//   * static facts about the compiled kernel (registers, shared memory, occupancy and
//     which resource limits it) from the runtime's function-attribute and occupancy APIs,
//   * measured kernel time (GPU events), achieved bandwidth and FLOP rate, and where that
//     sits on the device's roofline,
//   * a measured split of one end-to-end execution into upload, kernel and download.
// Hardware performance counters (CUPTI / ROCprofiler) are not used; the output says which
// external profiler to run for counter-level detail.
#include <algorithm>
#include <cmath>
#include <iostream>

#include "cli/app.hpp"
#include "core/format.hpp"
#include "gpux/benchmark.hpp"
#include "gpux/cost_model.hpp"
#include "gpux/error.hpp"
#include "gpux/memory.hpp"

namespace gpux {
namespace cli {

namespace {

struct Limits {
  int byThreads = 0, byRegisters = 0, bySharedMemory = 0, byBlockLimit = 0;
  std::string limiter;
};

// Approximate blocks/SM each resource allows (register allocation granularity ignored).
Limits occupancyLimits(const DeviceInfo& d, const Prediction& p, const ResourceInfo& r) {
  Limits l;
  const int threads = std::max(1, r.threadsPerBlock);
  l.byThreads = d.maxThreadsPerSM > 0 ? d.maxThreadsPerSM / threads : 0;
  l.byRegisters = (p.registersPerThread > 0 && d.regsPerSM > 0) ? d.regsPerSM / (p.registersPerThread * threads) : l.byThreads;
  const size_t smem = p.staticSmemBytes + r.dynamicSmemBytes;
  l.bySharedMemory = smem > 0 && d.sharedPerSM > 0 ? static_cast<int>(d.sharedPerSM / smem) : l.byThreads;
  l.byBlockLimit = d.maxBlocksPerSM > 0 ? d.maxBlocksPerSM : l.byThreads;
  const int m = std::min({l.byThreads, l.byRegisters, l.bySharedMemory, l.byBlockLimit});
  if (m == l.byRegisters && l.byRegisters < l.byThreads) l.limiter = "registers";
  else if (m == l.bySharedMemory && l.bySharedMemory < l.byThreads) l.limiter = "shared memory";
  else if (m == l.byBlockLimit && l.byBlockLimit < l.byThreads) l.limiter = "blocks per SM";
  else l.limiter = "threads per SM";
  return l;
}

struct Split {
  double uploadMs = 0, kernelMs = 0, downloadMs = 0;
};

Split endToEndSplit(Workload& w, const LaunchConfig& cfg, gpuStream_t s, int reps) {
  Event a, b, c, e;
  std::vector<double> up, k, down;
  for (int i = 0; i < reps; ++i) {
    a.record(s);
    w.uploadInputs(s);
    b.record(s);
    w.run(cfg, s);
    c.record(s);
    w.downloadOutputs(s);
    e.record(s);
    e.synchronize();
    up.push_back(b.elapsedSince(a));
    k.push_back(c.elapsedSince(b));
    down.push_back(e.elapsedSince(c));
  }
  return {summarize(up).median, summarize(k).median, summarize(down).median};
}

std::string diagnose(const Prediction& p, const Limits& lim, const ResourceInfo& r, double medianMs, double rooflineFraction,
                     bool computeBound) {
  const double perLaunchMs = medianMs / std::max(1, r.launches);
  if (r.launches > 1 && perLaunchMs < 0.010)
    return "launch-overhead bound: " + std::to_string(r.launches) + " launches of ~" + fmtTimeMs(perLaunchMs) +
           " each. Fewer, larger launches (kernel fusion) would help.";
  if (rooflineFraction >= 0.6)
    return std::string("near the ") + (computeBound ? "compute" : "memory-bandwidth") +
           " roofline: further gains need less " + (computeBound ? "arithmetic" : "DRAM traffic") + " (an algorithmic change).";
  if (p.occupancy < 0.25)
    return "low occupancy (" + fmtPercent(p.occupancy, 0) + ") limited by " + lim.limiter +
           (lim.limiter == "registers" ? " (" + std::to_string(p.registersPerThread) + " per thread)" : "") +
           ": too few warps to hide memory latency.";
  if (p.waveEfficiency < 0.7)
    return "tail effect: the last wave of blocks is only " + fmtPercent(p.waveEfficiency, 0) +
           " full; a different block count per SM would balance it.";
  return std::string("latency bound at ") + fmtPercent(rooflineFraction, 0) +
         " of the roofline: likely uncoalesced or dependent memory accesses. Use " +
#if defined(GPUX_BACKEND_HIP)
         "rocprofv3"
#else
         "Nsight Compute (ncu)"
#endif
         " for counter-level detail.";
}

int cmdProfile(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  const uint64_t seed = static_cast<uint64_t>(ctx.args.getInt("seed", 42, 0, (1LL << 62)));
  const int iterations = static_cast<int>(ctx.args.getInt("iterations", 20, 3, 100000));
  const std::string driver = driverVersionString();
  auto cache = tuningCache();
  double peakBw = d.theoreticalBandwidthGBs();
  double peakFlops = d.theoreticalFp32Gflops();
  Json all = Json::array();

  for (const auto& kname : selectedKernels(ctx, {"matmul"})) {
    auto w = makeWorkload(kname);
    const size_t size = selectedSize(ctx, *w);
    ctx.info("setting up " + w->name() + " (" + w->sizeMeaning() + " = " + std::to_string(size) + ")");
    w->setup(size, seed, d);
    Stream s;

    // Configurations: --config, else --variants (fastest-predicted per variant), else baseline + tuned.
    std::vector<std::pair<LaunchConfig, std::string>> configs;
    if (ctx.args.has("config")) {
      configs.push_back({LaunchConfig::parse(ctx.args.get("config")), "--config"});
    } else if (ctx.args.has("variants")) {
      std::vector<std::string> seen;
      std::vector<std::pair<double, LaunchConfig>> ranked;
      for (const auto& c : w->candidates()) {
        const Prediction p = predict(*w, c, d);
        if (p.feasible) ranked.push_back({p.ms, c});
      }
      std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for (const auto& [ms, c] : ranked) {
        if (std::find(seen.begin(), seen.end(), c.variant) != seen.end()) continue;
        seen.push_back(c.variant);
        configs.push_back({c, "best-predicted " + c.variant});
      }
    } else {
      configs.push_back({w->baseline(), "baseline"});
      if (auto e = cache.lookup(d.uuid, w->name(), size, "performance", driver); e && e->config != w->baseline())
        configs.push_back({e->config, "tuned (cache)"});
      else if (!e)
        ctx.info("  no tuned configuration cached for this size - run 'gpux optimize --kernel " + w->name() + "' to profile it too");
    }

    const Traffic alg = w->algorithmicTraffic();
    const double intensity = alg.bytes > 0 ? alg.flops / alg.bytes : 0.0;  // FLOP per DRAM byte
    const double ridge = peakBw > 0 ? peakFlops / peakBw : 0.0;
    const bool computeBound = ridge > 0 && intensity >= ridge;

    term::Table t;
    t.headers({"Metric", "Value"}, {term::Table::Left, term::Table::Left});
    if (!ctx.json())
      std::cout << term::heading("Profile - " + w->name() + "  " + term::dim(w->sizeMeaning() + " = " + std::to_string(size) +
                                                                         " | " + d.name));
    for (const auto& [cfg, origin] : configs) {
      const Prediction p = predict(*w, cfg, d);
      if (!p.feasible) {
        ctx.warn(w->name() + " " + cfg.str() + " is not runnable on this GPU: " + p.reason);
        continue;
      }
      const ResourceInfo r = w->resources(cfg);
      const Limits lim = occupancyLimits(d, p, r);
      const Validation v = runAndValidate(*w, cfg, s);
      const Summary ms = summarize(timeRuns(*w, cfg, 3, 20.0, iterations, s));
      const Split split = endToEndSplit(*w, cfg, s, 5);
      const double gbps = ms.median > 0 ? alg.bytes / (ms.median * 1e6) : 0.0;
      const double gflops = ms.median > 0 ? alg.flops / (ms.median * 1e6) : 0.0;
      const double attainable = peakBw > 0 ? std::min(peakFlops > 0 ? peakFlops : 1e30, intensity * peakBw) : 0.0;
      // Roofline fraction in the bound resource: bandwidth for memory-bound kernels, FLOP rate otherwise.
      const double rf = computeBound ? (peakFlops > 0 ? gflops / peakFlops : 0.0) : (peakBw > 0 ? gbps / peakBw : 0.0);
      const std::string verdict = diagnose(p, lim, r, ms.median, rf, computeBound);

      if (ctx.json()) {
        Json j = Json::object();
        j["kernel"] = w->name(); j["size"] = static_cast<double>(size); j["config"] = cfg.str(); j["origin"] = origin;
        j["valid"] = v.ok; j["median_ms"] = ms.median; j["p95_ms"] = ms.p95; j["launches"] = r.launches;
        j["threads_per_block"] = r.threadsPerBlock; j["grid_blocks"] = static_cast<double>(r.gridBlocks);
        j["registers_per_thread"] = p.registersPerThread;
        j["shared_bytes_per_block"] = static_cast<double>(p.staticSmemBytes + r.dynamicSmemBytes);
        j["theoretical_occupancy"] = p.occupancy; j["occupancy_limiter"] = lim.limiter; j["wave_efficiency"] = p.waveEfficiency;
        j["effective_gbs"] = gbps; j["gflops"] = gflops; j["arithmetic_intensity"] = intensity; j["ridge_point"] = ridge;
        j["bound"] = computeBound ? "compute" : "memory"; j["roofline_fraction"] = rf; j["attainable_gflops"] = attainable;
        j["upload_ms"] = split.uploadMs; j["kernel_ms"] = split.kernelMs; j["download_ms"] = split.downloadMs;
        j["diagnosis"] = verdict;
        all.push(j);
        continue;
      }
      t.row({term::bold(cfg.str()), term::dim(origin + "  -  " + techniqueOf(w->name(), cfg.variant))});
      t.row({"  Correctness", term::ok(v.ok)});
      t.row({"  Kernel time (median / p95)", fmtTimeMs(ms.median) + " / " + fmtTimeMs(ms.p95) + term::dim("  (" + std::to_string(r.launches) + " launch(es) per run)")});
      t.row({"  Launch shape", std::to_string(r.gridBlocks) + " blocks x " + std::to_string(r.threadsPerBlock) + " threads"});
      t.row({"  Registers / shared memory", std::to_string(p.registersPerThread) + " per thread, " +
                                                fmtBytes(static_cast<double>(p.staticSmemBytes + r.dynamicSmemBytes)) + " per block"});
      t.row({"  Occupancy (theoretical)", fmtPercent(p.occupancy, 0) + term::dim("  " + std::to_string(p.activeBlocksPerSM) +
                                                                                   " blocks/SM, limited by " + lim.limiter)});
      t.row({"  Wave efficiency", fmtPercent(p.waveEfficiency, 0)});
      t.row({"  Effective bandwidth", fmtFixed(gbps, 1) + " GB/s" + (peakBw > 0 ? term::dim("  (" + fmtPercent(gbps / peakBw, 0) + " of " + fmtFixed(peakBw, 0) + " GB/s theoretical)") : "")});
      if (alg.flops > 0)
        t.row({"  Arithmetic rate", fmtFixed(gflops, 1) + " GFLOP/s" + (peakFlops > 0 ? term::dim("  (" + fmtPercent(gflops / peakFlops, 1) + " of FP32 peak)") : "")});
      t.row({"  Roofline", std::string(computeBound ? "compute" : "memory") + "-bound kernel" +
                               term::dim("  (intensity " + fmtFixed(intensity, 2) + " FLOP/B, ridge " + fmtFixed(ridge, 1) + "), at " +
                                         fmtPercent(rf, 0) + " of the roof")});
      const double e2e = split.uploadMs + split.kernelMs + split.downloadMs;
      if (e2e > 0)
        t.row({"  One end-to-end run", fmtTimeMs(e2e) + term::dim("  = upload " + fmtPercent(split.uploadMs / e2e, 0) + " + kernel " +
                                                                    fmtPercent(split.kernelMs / e2e, 0) + " + download " +
                                                                    fmtPercent(split.downloadMs / e2e, 0))});
      t.row({"  Diagnosis", term::yellow(verdict)});
    }
    if (!ctx.json()) {
      std::cout << t.render();
      std::cout << term::dim("  Occupancy, limiter and roofline peaks are theoretical; times and rates are measured. "
                             "Effective bandwidth uses the algorithm's minimum DRAM traffic.") << "\n";
    }
    w->release();
  }
  if (ctx.json()) printJson(all);
  return 0;
}

}  // namespace

void registerProfileCommands() {
  auto o = workloadOptions();
  for (auto& x : o) if (x.name == "format") x.help = "table (default) or json";
  o.push_back({"config", true, "V:B:P", "profile this configuration only"});
  o.push_back({"variants", false, "", "profile the best-predicted configuration of every variant"});
  o.push_back({"iterations", true, "N", "timed runs per configuration (default 20)"});
  registry().push_back({"profile", "Measure kernels and explain the bottleneck (roofline, occupancy, transfers)",
                        "gpux profile [--kernel K | --all] [--size N] [--config V:B:P | --variants]", o,
                        {"gpux profile --kernel reduction", "gpux profile --kernel matmul --variants",
                         "gpux profile --kernel spmv --config vector:256:8 --format json"},
                        {"prof"}, cmdProfile});
}

}  // namespace cli
}  // namespace gpux
