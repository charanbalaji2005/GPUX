#include <algorithm>
#include <iostream>

#include "cli/app.hpp"
#include "core/format.hpp"
#include "gpux/benchmark.hpp"
#include "gpux/cost_model.hpp"
#include "gpux/error.hpp"
#include "gpux/memory.hpp"
#include "gpux/platform.hpp"
#include "gpux/reference.hpp"
#include "gpux/version.hpp"

namespace gpux {
namespace cli {

namespace {

int cmdBenchmark(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  const auto kernels = selectedKernels(ctx, {"matmul"});
  const int iterations = static_cast<int>(ctx.args.getInt("iterations", 30, 1, 100000));
  const int warmup = static_cast<int>(ctx.args.getInt("warmup", 5, 0, 10000));
  const uint64_t seed = static_cast<uint64_t>(ctx.args.getInt("seed", 42, 0, (1LL << 62)));
  const std::string mode = toLower(ctx.args.get("mode", "baseline"));
  if (mode != "baseline" && mode != "optimized" && mode != "fixed")
    throw UsageError("--mode must be baseline, optimized or fixed");
  const bool sweep = ctx.args.has("sweep");
  const bool csv = ctx.format() == "csv";
  const bool json = ctx.json();
  auto cache = tuningCache();
  const std::string driver = driverVersionString();
  Json out = Json::array();
  if (csv) std::cout << "kernel,size,config,valid,median_ms,mean_ms,stddev_ms,p95_ms,ci95_ms,gflops,gbps,speedup_vs_baseline,joules_per_run\n";

  for (const auto& kname : kernels) {
    auto w = makeWorkload(kname);
    const size_t size = selectedSize(ctx, *w);
    ctx.info("setting up " + w->name() + " (" + w->sizeMeaning() + " = " + std::to_string(size) + ", seed " + std::to_string(seed) + ")");
    w->setup(size, seed, d);
    Stream s;

    std::vector<LaunchConfig> configs;
    std::string source;
    if (ctx.args.has("config")) {
      configs.push_back(LaunchConfig::parse(ctx.args.get("config")));
      source = "--config";
    } else if (sweep) {
      configs.push_back(w->baseline());
      for (const auto& c : w->candidates())
        if (c != w->baseline() && predict(*w, c, d).feasible) configs.push_back(c);
      source = "sweep of all feasible configurations";
    } else if (mode == "optimized") {
      if (auto e = cache.lookup(d.uuid, w->name(), size, "performance", driver)) {
        configs.push_back(e->config);
        source = "tuning cache (" + isoTime(e->timestamp) + ")";
      } else {
        configs.push_back(w->handTuned());
        source = "fixed default - not tuned yet, run 'gpux optimize --kernel " + w->name() + "'";
      }
    } else if (mode == "fixed") {
      configs.push_back(w->handTuned());
      source = "fixed hand-tuned default";
    } else {
      configs.push_back(w->baseline());
      source = "naive baseline";
    }
    for (const auto& c : configs) {
      auto p = predict(*w, c, d);
      if (!p.feasible) throw UsageError(w->name() + ": configuration " + c.str() + " is not runnable here: " + p.reason);
    }

    BenchOptions bo;
    bo.warmup = warmup;
    bo.iterations = iterations;
    bo.validate = !ctx.args.has("no-validate");
    bo.measureEnergy = ctx.args.has("energy");
    std::vector<BenchResult> results;
    for (size_t i = 0; i < configs.size(); ++i) {
      ctx.info("  [" + std::to_string(i + 1) + "/" + std::to_string(configs.size()) + "] " + configs[i].str());
      results.push_back(benchmarkConfig(*w, d, configs[i], bo, s));
    }
    const double baseMs = sweep ? results.front().ms.median : 0.0;
    const double peakBw = d.theoreticalBandwidthGBs();

    std::vector<double> e2e;
    if (ctx.args.has("e2e")) e2e = timeEndToEnd(*w, configs.front(), std::max(3, iterations / 3), s);
    ReferenceResult ref;
    if (ctx.args.has("reference")) ref = benchmarkReference(*w, warmup, iterations);

    Json rec = Json::object();
    rec["type"] = sweep ? "sweep" : "benchmark";
    rec["kernel"] = w->name(); rec["size"] = static_cast<double>(size); rec["seed"] = static_cast<double>(seed);
    rec["gpu"] = d.name; rec["uuid"] = d.uuid; rec["driver"] = driver; rec["gpux_version"] = kVersion;
    rec["iterations"] = iterations; rec["config_source"] = source;
    Json rs = Json::array();
    for (const auto& r : results) rs.push(benchJson(r));
    rec["results"] = rs;
    if (sweep) rec["baseline_ms"] = baseMs;
    if (!e2e.empty()) rec["end_to_end_median_ms"] = summarize(e2e).median;
    if (ref.available) { rec["reference"] = ref.library; rec["reference_median_ms"] = ref.ms.median; }
    history().append(rec);

    if (json) { out.push(rec); continue; }
    if (csv) {
      for (const auto& r : results)
        std::cout << w->name() << "," << size << "," << r.config.str() << "," << (r.validated ? (r.validation.ok ? "true" : "false") : "")
                  << "," << r.ms.median << "," << r.ms.mean << "," << r.ms.stddev << "," << r.ms.p95 << "," << r.ms.ci95 << ","
                  << r.gflops << "," << r.gbps << "," << (sweep && r.ms.median > 0 ? baseMs / r.ms.median : 1.0) << ","
                  << (r.energy.joulesPerRun ? fmtFixed(*r.energy.joulesPerRun, 6) : "") << "\n";
      continue;
    }
    std::cout << term::heading(w->name() + "  " + term::dim(w->sizeMeaning() + " = " + std::to_string(size)));
    std::cout << term::dim("  configuration source: " + source + " | " + std::to_string(iterations) +
                           " timed runs after warm-up | kernel time via CUDA events") << "\n";
    term::Table t;
    std::vector<std::string> h = {"Config", "Valid", "Median", "Mean +/- CI95", "p95", "CV"};
    std::vector<term::Table::Align> a = {term::Table::Left, term::Table::Left, term::Table::Right, term::Table::Right,
                                         term::Table::Right, term::Table::Right};
    const bool flopsKernel = w->algorithmicTraffic().flops > 0 && w->name() == "matmul";
    h.push_back(flopsKernel ? "GFLOP/s" : "Eff. GB/s"); a.push_back(term::Table::Right);
    if (!flopsKernel && peakBw > 0) { h.push_back("% peak BW"); a.push_back(term::Table::Right); }
    if (sweep) { h.push_back("Speedup"); a.push_back(term::Table::Right); }
    if (bo.measureEnergy) { h.push_back("Energy/run"); a.push_back(term::Table::Right); h.push_back("Avg power"); a.push_back(term::Table::Right); }
    t.headers(h, a);
    for (const auto& r : results) {
      std::vector<std::string> row = {r.config.str(), r.validated ? term::ok(r.validation.ok) : term::dim("skipped"),
                                      fmtTimeMs(r.ms.median), fmtTimeMs(r.ms.mean) + " +/- " + fmtTimeMs(r.ms.ci95),
                                      fmtTimeMs(r.ms.p95), fmtPercent(r.ms.cv())};
      row.push_back(flopsKernel ? fmtFixed(r.gflops, 1) : fmtFixed(r.gbps, 1));
      if (!flopsKernel && peakBw > 0) row.push_back(fmtPercent(r.gbps / peakBw));
      if (sweep) {
        const double sp = r.ms.median > 0 ? baseMs / r.ms.median : 0;
        const std::string txt = fmtFixed(sp, 2) + "x";
        row.push_back(sp > 1.05 ? term::green(txt) : (sp < 0.95 ? term::red(txt) : term::dim(txt)));
      }
      if (bo.measureEnergy) {
        row.push_back(r.energy.joulesPerRun ? fmtFixed(*r.energy.joulesPerRun * 1e3, 3) + " mJ" : term::dim("N/A"));
        row.push_back(r.energy.avgPowerW ? fmtFixed(*r.energy.avgPowerW, 1) + " W" : term::dim("N/A"));
      }
      t.row(row);
    }
    std::cout << t.render();
    if (bo.measureEnergy && !results.empty()) std::cout << term::dim("  energy source: " + results.front().energy.source) << "\n";
    if (!e2e.empty()) {
      const Summary e = summarize(e2e);
      std::cout << "  End-to-end (upload + kernel + download, " << configs.front().str() << "): median "
                << term::bold(fmtTimeMs(e.median)) << ", p95 " << fmtTimeMs(e.p95) << term::dim("  [steady_clock]") << "\n";
    }
    if (ctx.args.has("reference")) {
      if (ref.available)
        std::cout << "  Library reference " << term::cyan(ref.library) << ": median " << term::bold(fmtTimeMs(ref.ms.median))
                  << (ref.validated ? "  validation " + term::ok(ref.validation.ok) : std::string()) << "\n";
      else
        std::cout << term::dim("  Library reference: " + ref.note) << "\n";
    }
    if (peakBw > 0 && !flopsKernel) std::cout << term::dim("  % peak BW = effective bandwidth (algorithmic bytes) / theoretical DRAM bandwidth") << "\n";
    w->release();
  }
  if (json) printJson(out);
  return 0;
}

}  // namespace

void registerBenchmarkCommands() {
  auto opts = workloadOptions();
  opts.push_back({"iterations", true, "N", "timed runs per configuration (default 30)"});
  opts.push_back({"warmup", true, "N", "minimum warm-up runs (default 5, plus >= 50 ms of GPU time)"});
  opts.push_back({"mode", true, "MODE", "baseline (default), optimized (tuned config from cache), fixed"});
  opts.push_back({"config", true, "V:B:P", "benchmark an explicit configuration, e.g. tiled:256:16"});
  opts.push_back({"sweep", false, "", "benchmark every feasible configuration (with speedup column)"});
  opts.push_back({"energy", false, "", "also measure energy per run via NVML"});
  opts.push_back({"e2e", false, "", "also measure end-to-end latency incl. host<->device copies"});
  opts.push_back({"reference", false, "", "also time the cuBLAS / CUB / Thrust equivalent"});
  opts.push_back({"no-validate", false, "", "skip the CPU correctness check"});
  registry().push_back({"benchmark", "Measure kernel latency, throughput and (optionally) energy",
                        "gpux benchmark [--kernel K | --all] [--size N] [--mode M | --config V:B:P | --sweep]",
                        opts,
                        {"gpux benchmark --kernel matmul --size 2048", "gpux benchmark --all --iterations 100",
                         "gpux benchmark --kernel reduction --sweep", "gpux benchmark --kernel matmul --mode optimized --reference --e2e",
                         "gpux benchmark --kernel saxpy --format csv"},
                        {"bench"}, cmdBenchmark});
}

}  // namespace cli
}  // namespace gpux
