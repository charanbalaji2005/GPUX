#include <algorithm>
#include <chrono>
#include <cmath>

#include "gpux/benchmark.hpp"
#include "gpux/memory.hpp"
#include "gpux/nvml.hpp"
#include "gpux/telemetry.hpp"

namespace gpux {

std::vector<double> timeRuns(Workload& w, const LaunchConfig& cfg, int warmup, double warmupMinMs,
                             int iterations, cudaStream_t s) {
  Event a, b;
  int done = 0;
  double elapsed = 0.0;
  // Warm up until both the launch count and the GPU-time budget are met, so boost
  // clocks have ramped and caches/TLBs are populated before timing starts.
  while (done < warmup || (elapsed < warmupMinMs && done < 1000)) {
    a.record(s);
    w.run(cfg, s);
    b.record(s);
    b.synchronize();
    elapsed += b.elapsedSince(a);
    ++done;
  }
  std::vector<double> t;
  t.reserve(static_cast<size_t>(std::max(iterations, 0)));
  for (int i = 0; i < iterations; ++i) {
    a.record(s);
    w.run(cfg, s);
    b.record(s);
    b.synchronize();
    t.push_back(b.elapsedSince(a));
  }
  return t;
}

Validation runAndValidate(Workload& w, const LaunchConfig& cfg, cudaStream_t s) {
  w.poisonOutputs(s);
  w.run(cfg, s);
  GPUX_CUDA_CHECK(cudaStreamSynchronize(s));
  return w.validate();
}

EnergyResult measureEnergy(Workload& w, const DeviceInfo& dev, const LaunchConfig& cfg, double minSeconds,
                           cudaStream_t s) {
  EnergyResult r;
  auto& nvml = Nvml::instance();
  if (!nvml.available()) { r.source = "unavailable (" + nvml.error() + ")"; return r; }
  // Calibrate the number of runs needed to cover the window.
  auto calib = timeRuns(w, cfg, 1, 0.0, 3, s);
  const double perRunMs = std::max(1e-3, summarize(calib).median);
  const long long runs = std::max<long long>(3, static_cast<long long>(std::ceil(minSeconds * 1000.0 / perRunMs)));

  TelemetrySampler sampler(dev, 20);
  const auto e0 = nvml.energyMilliJoules(dev);
  sampler.start();
  const auto t0 = std::chrono::steady_clock::now();
  for (long long i = 0; i < runs; ++i) w.run(cfg, s);
  GPUX_CUDA_CHECK(cudaStreamSynchronize(s));
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  sampler.stop();
  const auto e1 = nvml.energyMilliJoules(dev);

  if (e0 && e1 && *e1 > *e0) {
    const double joules = static_cast<double>(*e1 - *e0) / 1000.0;
    r.joulesPerRun = joules / static_cast<double>(runs);
    r.avgPowerW = joules / sec;
    r.source = "nvml-energy-counter";
  } else {
    const double joules = sampler.integratedEnergyJ();
    if (joules > 0) {
      r.joulesPerRun = joules / static_cast<double>(runs);
      r.avgPowerW = joules / sec;
      r.source = "nvml-power-samples (estimated)";
    } else {
      r.source = "unavailable (no energy counter or power readings on this GPU)";
    }
  }
  return r;
}

BenchResult benchmarkConfig(Workload& w, const DeviceInfo& dev, const LaunchConfig& cfg, const BenchOptions& opt,
                            cudaStream_t s) {
  BenchResult r;
  r.config = cfg;
  if (opt.validate) {
    r.validation = runAndValidate(w, cfg, s);
    r.validated = true;
  }
  r.ms = summarize(timeRuns(w, cfg, opt.warmup, opt.warmupMinMs, opt.iterations, s));
  const Traffic t = w.algorithmicTraffic();
  if (r.ms.median > 0) {
    r.gflops = t.flops / (r.ms.median * 1e6);
    r.gbps = t.bytes / (r.ms.median * 1e6);
  }
  if (opt.measureEnergy) r.energy = measureEnergy(w, dev, cfg, opt.energyMinSeconds, s);
  return r;
}

std::vector<double> timeEndToEnd(Workload& w, const LaunchConfig& cfg, int iterations, cudaStream_t s) {
  auto once = [&] {
    const auto t0 = std::chrono::steady_clock::now();
    w.uploadInputs(s);
    w.run(cfg, s);
    w.downloadOutputs(s);
    GPUX_CUDA_CHECK(cudaStreamSynchronize(s));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  once();  // warm-up
  std::vector<double> t;
  for (int i = 0; i < std::max(iterations, 1); ++i) t.push_back(once());
  return t;
}

}  // namespace gpux
