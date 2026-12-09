#include <algorithm>
#include <iostream>

#include "cli/app.hpp"
#include "core/format.hpp"
#include "gpux/autotuner.hpp"
#include "gpux/error.hpp"
#include "gpux/memory.hpp"
#include "gpux/platform.hpp"
#include "gpux/reference.hpp"
#include "gpux/version.hpp"

namespace gpux {
namespace cli {

namespace {

uint64_t seedOf(const Context& ctx) { return static_cast<uint64_t>(ctx.args.getInt("seed", 42, 0, (1LL << 62))); }

TuneOptions tuneOptions(const Context& ctx) {
  TuneOptions o;
  o.strategy = parseStrategy(ctx.args.get("strategy", "adaptive"));
  o.objective = parseObjective(ctx.args.get("mode", "performance"));
  o.budget = static_cast<int>(ctx.args.getInt("budget", 0, 0, 10000));
  o.finalIterations = static_cast<int>(ctx.args.getInt("iterations", 30, 3, 100000));
  o.seed = seedOf(ctx);
  o.progress = [&ctx](const std::string& m) { ctx.info(m); };
  return o;
}

Json tuneJson(const Workload& w, const DeviceInfo& d, const TuneOptions& o, const TuneResult& r) {
  Json rec = Json::object();
  rec["type"] = "autotune";
  rec["kernel"] = w.name(); rec["size"] = static_cast<double>(w.size());
  rec["gpu"] = d.name; rec["uuid"] = d.uuid; rec["driver"] = driverVersionString(); rec["gpux_version"] = kVersion;
  rec["strategy"] = toString(o.strategy); rec["objective"] = toString(o.objective); rec["seed"] = static_cast<double>(o.seed);
  rec["best_config"] = r.best.str(); rec["baseline_config"] = r.baselineResult.config.str();
  rec["best_ms"] = r.bestResult.ms.median; rec["baseline_ms"] = r.baselineResult.ms.median;
  rec["best_ci95_ms"] = r.bestResult.ms.ci95; rec["baseline_ci95_ms"] = r.baselineResult.ms.ci95;
  rec["speedup"] = r.speedup(); rec["valid"] = r.bestResult.validation.ok;
  rec["tuning_s"] = r.tuningSeconds; rec["evaluations"] = r.evaluations; rec["feasible"] = r.feasibleCandidates;
  rec["candidates_total"] = static_cast<double>(r.candidates.size());
  rec["timed_launches"] = static_cast<double>(r.timedLaunches); rec["fell_back"] = r.fellBackToBaseline;
  if (!r.objectiveNote.empty()) rec["objective_note"] = r.objectiveNote;
  Json cs = Json::array();
  for (const auto& c : r.candidates) {
    Json j = Json::object();
    j["config"] = c.config.str();
    j["feasible"] = c.prediction.feasible;
    if (c.prediction.feasible) { j["predicted_ms"] = c.prediction.ms; j["occupancy"] = c.prediction.occupancy; }
    if (c.measured) j["valid"] = c.valid;
    if (c.iterations > 0) { j["search_ms"] = c.medianMs; j["search_runs"] = c.iterations; }
    cs.push(j);
  }
  rec["candidates"] = cs;
  return rec;
}

void printTune(const Context& ctx, const Workload& w, const DeviceInfo& d, const TuneOptions& o, const TuneResult& r) {
  std::cout << term::heading(w.name() + "  " + term::dim(w.sizeMeaning() + " = " + std::to_string(w.size()) + " | strategy " +
                                                      toString(o.strategy) + " | objective " + toString(o.objective)));
  std::vector<const CandidateRecord*> rows;
  for (const auto& c : r.candidates) if (c.prediction.feasible || ctx.args.has("verbose")) rows.push_back(&c);
  std::stable_sort(rows.begin(), rows.end(), [](const CandidateRecord* a, const CandidateRecord* b) {
    if (a->prediction.feasible != b->prediction.feasible) return a->prediction.feasible;
    return a->prediction.ms < b->prediction.ms;
  });
  term::Table t;
  t.headers({"#", "Config", "Model est.", "Occupancy", "Regs", "Search median", "Runs", "Status"},
            {term::Table::Right, term::Table::Left, term::Table::Right, term::Table::Right, term::Table::Right,
             term::Table::Right, term::Table::Right, term::Table::Left});
  int rank = 0;
  for (const auto* c : rows) {
    std::string status;
    if (!c->prediction.feasible) status = term::dim(c->note);
    else if (c->config == r.best) status = term::green("selected");
    else if (c->measured && !c->valid) status = term::red(c->note);
    else if (!c->note.empty()) status = term::dim(c->note);
    else if (!c->measured) status = term::dim("not evaluated");
    else status = "evaluated";
    t.row({std::to_string(++rank), c->config.str(), c->prediction.feasible ? fmtTimeMs(c->prediction.ms) : "-",
           c->prediction.feasible ? fmtPercent(c->prediction.occupancy, 0) : "-",
           c->prediction.feasible ? std::to_string(c->prediction.registersPerThread) : "-",
           c->iterations ? fmtTimeMs(c->medianMs) : "-", c->iterations ? std::to_string(c->iterations) : "-", status});
  }
  std::cout << t.render();
  std::cout << term::dim("  Model est. = roofline/occupancy estimate used only for ranking (not a measurement).") << "\n";

  term::Table s;
  s.headers({"Result (independent re-measurement)", "Value"});
  s.row({"Selected configuration", term::bold(r.best.str()) + term::dim("  " + techniqueOf(w.name(), r.best.variant))});
  s.row({"Baseline " + r.baselineResult.config.str(), fmtTimeMs(r.baselineResult.ms.median) + term::dim(" +/- " + fmtTimeMs(r.baselineResult.ms.ci95))});
  s.row({"Selected", fmtTimeMs(r.bestResult.ms.median) + term::dim(" +/- " + fmtTimeMs(r.bestResult.ms.ci95))});
  const double sp = r.speedup();
  s.row({"Kernel speedup", (sp > 1.02 ? term::green(fmtFixed(sp, 2) + "x") : term::dim(fmtFixed(sp, 2) + "x"))});
  s.row({"Latency change", term::signedChange(r.bestResult.ms.median / r.baselineResult.ms.median - 1.0, true)});
  const bool flops = w.name() == "matmul";
  s.row({flops ? "Throughput" : "Effective bandwidth",
         flops ? fmtFixed(r.bestResult.gflops, 1) + " GFLOP/s" : fmtFixed(r.bestResult.gbps, 1) + " GB/s"});
  s.row({"Correctness (CPU reference)", term::ok(r.bestResult.validation.ok) + term::dim("  " + r.bestResult.validation.detail)});
  s.row({"Search cost", std::to_string(r.evaluations) + " of " + std::to_string(r.feasibleCandidates) + " feasible configs evaluated, " +
                            std::to_string(r.timedLaunches) + " launches, " + fmtFixed(r.tuningSeconds, 2) + " s"});
  const double gain = r.baselineResult.ms.median - r.bestResult.ms.median;
  if (gain > 0)
    s.row({"Break-even", "tuning cost recovered after ~" + fmtCount(r.tuningSeconds * 1000.0 / gain) + " runs"});
  if (r.fellBackToBaseline) s.row({"Note", term::yellow("no configuration beat the baseline by > 2% - baseline kept")});
  if (!r.objectiveNote.empty()) s.row({"Objective", r.objectiveNote});
  std::cout << s.render();
  (void)d;
}

void storeCache(const DeviceInfo& d, const Workload& w, const TuneOptions& o, const TuneResult& r) {
  CacheEntry e;
  e.gpuUuid = d.uuid; e.gpuName = d.name; e.kernel = w.name(); e.objective = toString(o.objective);
  e.driver = driverVersionString(); e.size = w.size(); e.config = r.best;
  e.bestMs = r.bestResult.ms.median; e.baselineMs = r.baselineResult.ms.median;
  auto tel = Nvml::instance().sample(d);
  if (tel.smClockMHz) e.smClockMHzAtTune = *tel.smClockMHz;
  tuningCache().store(e);
}

int runTuning(Context& ctx, bool useCache) {
  const DeviceInfo d = openDevice(ctx);
  TuneOptions o = tuneOptions(ctx);
  auto cache = tuningCache();
  const std::string driver = driverVersionString();
  const double maxAgeDays = ctx.args.getDouble("max-age", 30.0, 0.0, 36500.0);
  Json all = Json::array();
  for (const auto& kname : selectedKernels(ctx, {"matmul"})) {
    auto w = makeWorkload(kname);
    const size_t size = selectedSize(ctx, *w);
    ctx.info("setting up " + w->name() + " (" + w->sizeMeaning() + " = " + std::to_string(size) + ")");
    w->setup(size, o.seed, d);
    Stream s;

    if (useCache && !ctx.args.has("retune")) {
      auto e = cache.lookup(d.uuid, w->name(), size, toString(o.objective), driver);
      const bool fresh = e && (unixTimeNow() - e->timestamp) <= static_cast<long long>(maxAgeDays * 86400.0);
      if (e && fresh) {
        // Drift check: the cached choice must still validate and still beat the baseline.
        ctx.info("found cached configuration " + e->config.str() + " - verifying it is still correct and faster");
        auto v = runAndValidate(*w, e->config, s);
        std::vector<double> tc, tb;
        for (int round = 0; round < 3; ++round) {
          auto a = timeRuns(*w, e->config, 1, 5.0, 5, s);
          auto b = timeRuns(*w, w->baseline(), 1, 5.0, 5, s);
          tc.insert(tc.end(), a.begin(), a.end());
          tb.insert(tb.end(), b.begin(), b.end());
        }
        const double mc = summarize(tc).median, mb = summarize(tb).median;
        const bool stillGood = v.ok && (e->config == w->baseline() || mc < mb * 0.98);
        if (stillGood) {
          if (ctx.json()) {
            Json j = Json::object();
            j["kernel"] = w->name(); j["size"] = static_cast<double>(size); j["config"] = e->config.str();
            j["source"] = "cache"; j["median_ms"] = mc; j["baseline_ms"] = mb; j["speedup"] = mc > 0 ? mb / mc : 0;
            all.push(j);
          } else {
            std::cout << term::heading(w->name() + "  " + term::dim("size " + std::to_string(size)));
            std::cout << "  Using cached configuration " << term::bold(e->config.str()) << term::dim(" (tuned " + isoTime(e->timestamp) + ")") << "\n"
                      << "  Verified now: " << fmtTimeMs(mc) << " vs baseline " << fmtTimeMs(mb) << " -> "
                      << term::green(fmtFixed(mb / mc, 2) + "x") << ", correctness " << term::ok(v.ok) << "\n"
                      << term::dim("  Use --retune to search again.") << "\n";
          }
          w->release();
          continue;
        }
        ctx.warn("cached configuration " + e->config.str() + (v.ok ? " is no longer faster than the baseline" : " failed validation") +
                 " - retuning");
      } else if (e) {
        ctx.info("cached configuration is older than " + fmtFixed(maxAgeDays, 0) + " days - retuning");
      }
    }

    TuneResult r = autotune(*w, d, o, s);
    Json rec = tuneJson(*w, d, o, r);
    history().append(rec);
    if (!ctx.args.has("no-cache") && o.strategy != Strategy::Fixed) storeCache(d, *w, o, r);
    if (ctx.json()) all.push(rec);
    else printTune(ctx, *w, d, o, r);
    w->release();
  }
  if (ctx.json()) printJson(all);
  return 0;
}

int cmdAutotune(Context& ctx) { return runTuning(ctx, false); }
int cmdOptimize(Context& ctx) { return runTuning(ctx, true); }

// --------------------------------------------------------------------------
int cmdCompare(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  const uint64_t seed = seedOf(ctx);
  const int rounds = static_cast<int>(ctx.args.getInt("rounds", 6, 2, 1000));
  const int perRound = static_cast<int>(ctx.args.getInt("iterations", 10, 1, 100000));
  const std::string fmt = ctx.format();
  const std::string driver = driverVersionString();
  auto cache = tuningCache();
  Json all = Json::array();
  if (fmt == "csv") std::cout << "kernel,size,before_config,after_config,before_ms,after_ms,speedup,before_e2e_ms,after_e2e_ms,e2e_speedup,before_valid,after_valid\n";

  for (const auto& kname : selectedKernels(ctx, {"matmul"})) {
    auto w = makeWorkload(kname);
    const size_t size = selectedSize(ctx, *w);
    ctx.info("setting up " + w->name() + " (" + w->sizeMeaning() + " = " + std::to_string(size) + ")");
    w->setup(size, seed, d);
    Stream s;
    const LaunchConfig before = w->baseline();
    LaunchConfig after;
    std::string source;
    double tuningSeconds = -1;
    if (ctx.args.has("after")) {
      after = LaunchConfig::parse(ctx.args.get("after"));
      source = "--after";
    } else if (auto e = cache.lookup(d.uuid, w->name(), size, "performance", driver)) {
      after = e->config;
      source = "tuning cache (" + isoTime(e->timestamp) + ")";
    } else {
      ctx.info("no cached tuning for this size - running the adaptive optimizer first");
      TuneOptions o;
      o.seed = seed;
      o.progress = [&ctx](const std::string& m) { ctx.info(m); };
      TuneResult r = autotune(*w, d, o, s);
      after = r.best;
      tuningSeconds = r.tuningSeconds;
      source = "tuned now (adaptive)";
      history().append(tuneJson(*w, d, o, r));
      CacheEntry ce;
      ce.gpuUuid = d.uuid; ce.gpuName = d.name; ce.kernel = w->name(); ce.objective = "performance"; ce.driver = driver;
      ce.size = size; ce.config = r.best; ce.bestMs = r.bestResult.ms.median; ce.baselineMs = r.baselineResult.ms.median;
      cache.store(ce);
    }

    // Independent measurement after selection: correctness first, then
    // interleaved rounds in randomised order so drift affects both equally.
    ctx.info("measuring before/after: " + std::to_string(rounds) + " interleaved rounds x " + std::to_string(perRound) + " runs");
    const Validation vb = runAndValidate(*w, before, s);
    const Validation va = runAndValidate(*w, after, s);
    std::vector<double> tb, ta;
    Rng rng(seed ^ 0xABCDEFull);
    for (int k = 0; k < rounds; ++k) {
      const bool beforeFirst = (rng.next() & 1) != 0;
      for (int pass = 0; pass < 2; ++pass) {
        const bool isBefore = (pass == 0) == beforeFirst;
        auto t = timeRuns(*w, isBefore ? before : after, 1, 5.0, perRound, s);
        auto& dst = isBefore ? tb : ta;
        dst.insert(dst.end(), t.begin(), t.end());
      }
    }
    const Summary sb = summarize(tb), sa = summarize(ta);
    const Summary eb = summarize(timeEndToEnd(*w, before, std::max(3, rounds), s));
    const Summary ea = summarize(timeEndToEnd(*w, after, std::max(3, rounds), s));
    EnergyResult enb, ena;
    if (ctx.args.has("energy")) {
      enb = measureEnergy(*w, d, before, 1.0, s);
      ena = measureEnergy(*w, d, after, 1.0, s);
    }
    ReferenceResult ref;
    if (ctx.args.has("reference")) ref = benchmarkReference(*w, 3, rounds * perRound);
    const Traffic tr = w->algorithmicTraffic();
    const bool flops = w->name() == "matmul";
    auto thr = [&](const Summary& x) { return x.median > 0 ? (flops ? tr.flops : tr.bytes) / (x.median * 1e6) : 0.0; };
    const double speedup = sa.median > 0 ? sb.median / sa.median : 0;
    const double e2eSpeedup = ea.median > 0 ? eb.median / ea.median : 0;

    Json rec = Json::object();
    rec["type"] = "compare"; rec["kernel"] = w->name(); rec["size"] = static_cast<double>(size); rec["seed"] = static_cast<double>(seed);
    rec["gpu"] = d.name; rec["uuid"] = d.uuid; rec["driver"] = driver; rec["gpux_version"] = kVersion;
    rec["before_config"] = before.str(); rec["after_config"] = after.str(); rec["after_source"] = source;
    rec["before_ms"] = sb.median; rec["after_ms"] = sa.median; rec["before_ci95_ms"] = sb.ci95; rec["after_ci95_ms"] = sa.ci95;
    rec["speedup"] = speedup; rec["before_e2e_ms"] = eb.median; rec["after_e2e_ms"] = ea.median; rec["e2e_speedup"] = e2eSpeedup;
    rec["before_valid"] = vb.ok; rec["after_valid"] = va.ok; rec["samples_each"] = static_cast<double>(tb.size());
    if (enb.joulesPerRun && ena.joulesPerRun) { rec["before_j"] = *enb.joulesPerRun; rec["after_j"] = *ena.joulesPerRun; }
    if (ref.available) { rec["reference"] = ref.library; rec["reference_ms"] = ref.ms.median; }
    if (tuningSeconds >= 0) rec["tuning_s"] = tuningSeconds;
    history().append(rec);

    if (fmt == "json") { all.push(rec); w->release(); continue; }
    if (fmt == "csv") {
      std::cout << w->name() << "," << size << "," << before.str() << "," << after.str() << "," << sb.median << "," << sa.median << ","
                << speedup << "," << eb.median << "," << ea.median << "," << e2eSpeedup << "," << (vb.ok ? "true" : "false") << ","
                << (va.ok ? "true" : "false") << "\n";
      w->release();
      continue;
    }
    const bool md = fmt == "markdown";
    if (md) {
      std::cout << "\n### " << w->name() << " (" << w->sizeMeaning() << " = " << size << ")\n\n"
                << "| Metric | Before (baseline) | After (GPUX) | Change |\n|---|---|---|---|\n"
                << "| Configuration | `" << before.str() << "` | `" << after.str() << "` | " << techniqueOf(w->name(), after.variant) << " |\n"
                << "| Kernel latency (median) | " << fmtTimeMs(sb.median) << " | " << fmtTimeMs(sa.median) << " | " << fmtPercent(sa.median / sb.median - 1, 1, true) << " |\n"
                << "| Throughput | " << fmtFixed(thr(sb), 1) << (flops ? " GFLOP/s" : " GB/s") << " | " << fmtFixed(thr(sa), 1) << (flops ? " GFLOP/s" : " GB/s") << " | " << fmtPercent(thr(sa) / thr(sb) - 1, 1, true) << " |\n"
                << "| End-to-end latency | " << fmtTimeMs(eb.median) << " | " << fmtTimeMs(ea.median) << " | " << fmtPercent(ea.median / eb.median - 1, 1, true) << " |\n"
                << "| Correctness | " << (vb.ok ? "PASS" : "FAIL") << " | " << (va.ok ? "PASS" : "FAIL") << " | |\n\n"
                << "Kernel speedup **" << fmtFixed(speedup, 2) << "x**, end-to-end speedup **" << fmtFixed(e2eSpeedup, 2) << "x** ("
                << tb.size() << " interleaved samples each, " << d.name << ").\n";
      w->release();
      continue;
    }

    std::cout << term::heading("GPUX performance comparison - " + w->name() + "  " +
                               term::dim(w->sizeMeaning() + " = " + std::to_string(size)));
    term::Table t;
    t.headers({"Metric", "Before (baseline)", "After (GPUX)", "Change"},
              {term::Table::Left, term::Table::Right, term::Table::Right, term::Table::Right});
    t.row({"Configuration", before.str(), after.str(), term::dim(techniqueOf(w->name(), after.variant))});
    t.row({"Kernel latency (median)", fmtTimeMs(sb.median), fmtTimeMs(sa.median), term::signedChange(sa.median / sb.median - 1, true)});
    t.row({"Kernel latency (p95)", fmtTimeMs(sb.p95), fmtTimeMs(sa.p95), term::signedChange(sa.p95 / sb.p95 - 1, true)});
    t.row({"95% CI of mean", "+/- " + fmtTimeMs(sb.ci95), "+/- " + fmtTimeMs(sa.ci95), ""});
    t.row({flops ? "Throughput (GFLOP/s)" : "Effective bandwidth (GB/s)", fmtFixed(thr(sb), 1), fmtFixed(thr(sa), 1),
           term::signedChange(thr(sa) / thr(sb) - 1, false)});
    t.row({"End-to-end latency (H2D+kernel+D2H)", fmtTimeMs(eb.median), fmtTimeMs(ea.median), term::signedChange(ea.median / eb.median - 1, true)});
    if (enb.joulesPerRun && ena.joulesPerRun) {
      t.row({"Energy per run", fmtFixed(*enb.joulesPerRun * 1e3, 3) + " mJ", fmtFixed(*ena.joulesPerRun * 1e3, 3) + " mJ",
             term::signedChange(*ena.joulesPerRun / *enb.joulesPerRun - 1, true)});
      t.row({"Average power", fmtFixed(*enb.avgPowerW, 1) + " W", fmtFixed(*ena.avgPowerW, 1) + " W", term::dim("(informational)")});
    } else if (ctx.args.has("energy")) {
      t.row({"Energy per run", term::dim("N/A"), term::dim("N/A"), term::dim(enb.source)});
    }
    t.row({"Device memory (buffers)", fmtBytes(static_cast<double>(w->deviceBytesRequired(size))),
           fmtBytes(static_cast<double>(w->deviceBytesRequired(size))), term::dim("unchanged")});
    t.row({"Correctness vs CPU reference", term::ok(vb.ok), term::ok(va.ok), ""});
    if (ref.available) t.row({"Library reference: " + ref.library, "", fmtTimeMs(ref.ms.median), term::dim(fmtFixed(ref.ms.median / sa.median * 100, 0) + "% of GPUX time")});
    std::cout << t.render();

    // Visual bars (latency, scaled to the slower of the two).
    const double mx = std::max(sb.median, sa.median);
    const int bw = 40;
    std::cout << "  " << term::padRight("Before", 8) << term::red(term::bar(sb.median / mx, bw)) << " " << fmtTimeMs(sb.median) << "\n";
    std::cout << "  " << term::padRight("After", 8) << term::accent(term::bar(sa.median / mx, bw)) << " " << fmtTimeMs(sa.median) << "\n\n";
    const std::string sp = fmtFixed(speedup, 2) + "x";
    std::cout << "  Kernel speedup " << term::bold(speedup >= 1.02 ? term::green(sp) : (speedup < 0.98 ? term::red(sp) : sp))
              << "   end-to-end speedup " << term::bold(fmtFixed(e2eSpeedup, 2) + "x")
              << term::dim("   (" + std::to_string(tb.size()) + " interleaved samples each; after-config from " + source + ")") << "\n";
    if (tuningSeconds >= 0 && sb.median > sa.median)
      std::cout << term::dim("  Optimization overhead: " + fmtFixed(tuningSeconds, 2) + " s, recovered after ~" +
                             fmtCount(tuningSeconds * 1000.0 / (sb.median - sa.median)) + " runs") << "\n";
    if (e2eSpeedup < speedup * 0.8)
      std::cout << term::dim("  Note: host<->device transfers dominate end-to-end time for this size, so the end-to-end gain is smaller.") << "\n";
    w->release();
  }
  if (fmt == "json") printJson(all);
  return 0;
}

std::vector<OptionSpec> tuneOpts() {
  auto o = workloadOptions();
  o.push_back({"strategy", true, "S", "adaptive (default), exhaustive, random, fixed, adaptive-nohalving, adaptive-nomodel"});
  o.push_back({"mode", true, "M", "objective: performance (default), energy, balanced (EDP), thermal"});
  o.push_back({"budget", true, "N", "configurations to evaluate (default: ~sqrt(feasible)+2)"});
  o.push_back({"iterations", true, "N", "runs for the final independent measurement (default 30)"});
  o.push_back({"no-cache", false, "", "do not store the decision in the tuning cache"});
  o.push_back({"verbose", false, "", "also list infeasible configurations"});
  return o;
}

}  // namespace

void registerOptimizeCommands() {
  auto& r = registry();
  r.push_back({"autotune", "Search kernel configurations (always runs a fresh search)",
               "gpux autotune [--kernel K | --all] [--size N] [--strategy S] [--mode M]", tuneOpts(),
               {"gpux autotune --kernel matmul --size 2048", "gpux autotune --kernel reduction --strategy exhaustive",
                "gpux autotune --all --mode energy"},
               {"tune"}, cmdAutotune});
  auto oo = tuneOpts();
  oo.push_back({"retune", false, "", "ignore the cache and search again"});
  oo.push_back({"max-age", true, "DAYS", "retune if the cached decision is older (default 30)"});
  r.push_back({"optimize", "Select the best configuration, reusing and re-verifying cached decisions",
               "gpux optimize [--kernel K | --all] [--size N] [--mode M] [--retune]", oo,
               {"gpux optimize --kernel matmul", "gpux optimize --all --mode balanced", "gpux optimize --kernel scan --retune"},
               {"opt"}, cmdOptimize});
  auto co = workloadOptions();
  co.push_back({"rounds", true, "N", "interleaved measurement rounds (default 6)"});
  co.push_back({"iterations", true, "N", "runs per configuration per round (default 10)"});
  co.push_back({"after", true, "V:B:P", "compare the baseline against this configuration"});
  co.push_back({"energy", false, "", "also compare energy per run (NVML)"});
  co.push_back({"reference", false, "", "also show the cuBLAS / CUB / Thrust time"});
  co.push_back({"visual", false, "", "show latency bars (default in table mode)"});
  for (auto& x : co) if (x.name == "format") x.help = "table (default), json, csv, markdown";
  r.push_back({"compare", "Before/after comparison: baseline vs GPUX-selected configuration",
               "gpux compare [--kernel K | --all] [--size N] [--energy] [--reference] [--format F]", co,
               {"gpux compare --kernel matmul --size 2048", "gpux compare --all --visual", "gpux compare --all --format markdown",
                "gpux compare --kernel matmul --energy --reference"},
               {}, cmdCompare});
}

}  // namespace cli
}  // namespace gpux
