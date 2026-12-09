// GARA - GPUX Adaptive Resource-aware Autotuning (see docs/ALGORITHM.md).
//
//  1. Enumerate the workload's candidate configurations.
//  2. Prune infeasible ones using the compiled kernel's real resource usage
//     (registers, shared memory, thread limits, occupancy > 0).
//  3. Rank the rest with a roofline + occupancy + wave-quantisation model.
//  4. Validate the top-k against an independent CPU reference (drop failures).
//  5. Successive halving: measure survivors with a small iteration budget,
//     keep the faster half, double the budget, repeat.
//  6. Select by objective (time, energy, energy-delay product, power).
//  7. Re-measure winner and baseline independently (interleaved), and fall
//     back to the baseline unless the winner is measurably faster.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

#include "core/format.hpp"
#include "gpux/autotuner.hpp"
#include "gpux/error.hpp"
#include "gpux/nvml.hpp"

namespace gpux {

std::string toString(Strategy s) {
  switch (s) {
    case Strategy::Adaptive: return "adaptive";
    case Strategy::Exhaustive: return "exhaustive";
    case Strategy::Random: return "random";
    case Strategy::Fixed: return "fixed";
    case Strategy::AdaptiveNoHalving: return "adaptive-nohalving";
    case Strategy::AdaptiveNoModel: return "adaptive-nomodel";
  }
  return "?";
}
std::string toString(Objective o) {
  switch (o) {
    case Objective::Performance: return "performance";
    case Objective::Energy: return "energy";
    case Objective::Balanced: return "balanced";
    case Objective::Thermal: return "thermal";
  }
  return "?";
}
Strategy parseStrategy(const std::string& in) {
  const std::string s = toLower(in);
  if (s == "adaptive" || s == "gara") return Strategy::Adaptive;
  if (s == "exhaustive" || s == "grid") return Strategy::Exhaustive;
  if (s == "random") return Strategy::Random;
  if (s == "fixed" || s == "default") return Strategy::Fixed;
  if (s == "adaptive-nohalving") return Strategy::AdaptiveNoHalving;
  if (s == "adaptive-nomodel") return Strategy::AdaptiveNoModel;
  throw UsageError("unknown strategy '" + in + "' (adaptive, exhaustive, random, fixed, adaptive-nohalving, adaptive-nomodel)");
}
Objective parseObjective(const std::string& in) {
  const std::string s = toLower(in);
  if (s == "performance" || s == "perf" || s == "speed" || s == "auto" || s == "automatic") return Objective::Performance;
  if (s == "energy") return Objective::Energy;
  if (s == "balanced" || s == "edp") return Objective::Balanced;
  if (s == "thermal" || s == "power") return Objective::Thermal;
  throw UsageError("unknown mode '" + in + "' (performance, energy, balanced, thermal)");
}

namespace {

struct Tracker {
  Workload& w;
  cudaStream_t s;
  long long launches = 0;
  int evaluations = 0;
  std::vector<std::vector<double>> samples;  // per candidate index

  // Validate once; returns false (and records why) if the candidate is wrong or crashes recoverably.
  bool validate(CandidateRecord& c) {
    ++evaluations;
    try {
      Validation v = runAndValidate(w, c.config, s);
      ++launches;
      c.measured = true;
      c.valid = v.ok;
      if (!v.ok) c.note = "validation failed: " + v.detail;
      return v.ok;
    } catch (const CudaError& e) {
      if (e.sticky()) throw;  // context is corrupted - cannot continue safely
      c.measured = true;
      c.valid = false;
      c.note = std::string("launch failed: ") + e.what();
      return false;
    }
  }
  void measure(size_t idx, CandidateRecord& c, int iterations) {
    auto t = timeRuns(w, c.config, 1, 2.0, iterations, s);
    launches += iterations + 1;
    auto& acc = samples[idx];
    acc.insert(acc.end(), t.begin(), t.end());
    c.iterations = static_cast<int>(acc.size());
    c.medianMs = summarize(acc).median;
  }
};

int autoBudget(int n) {
  if (n <= 3) return n;
  return std::clamp(static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n)))) + 2, 3, n);
}

}  // namespace

TuneResult autotune(Workload& w, const DeviceInfo& dev, const TuneOptions& opt, cudaStream_t stream) {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  auto say = [&](const std::string& m) { if (opt.progress) opt.progress(m); };

  TuneResult res;
  for (const auto& c : w.candidates()) {
    CandidateRecord r;
    r.config = c;
    r.prediction = predict(w, c, dev);
    if (!r.prediction.feasible) r.note = "infeasible: " + r.prediction.reason;
    res.candidates.push_back(r);
  }
  std::vector<size_t> feasible;
  for (size_t i = 0; i < res.candidates.size(); ++i)
    if (res.candidates[i].prediction.feasible) feasible.push_back(i);
  res.feasibleCandidates = static_cast<int>(feasible.size());
  if (feasible.empty()) throw Error(w.name() + ": no candidate configuration is runnable on " + dev.name);
  say(std::to_string(feasible.size()) + "/" + std::to_string(res.candidates.size()) + " candidate configurations feasible");

  LaunchConfig baseline = w.baseline();
  if (!predict(w, baseline, dev).feasible) baseline = res.candidates[feasible.front()].config;

  Tracker tr{w, stream, 0, 0, std::vector<std::vector<double>>(res.candidates.size())};
  const int n = static_cast<int>(feasible.size());
  const int budget = opt.budget > 0 ? std::min(opt.budget, n) : autoBudget(n);
  const int searchIters = 10;
  const int finalists = opt.objective == Objective::Performance ? 1 : 3;

  std::vector<size_t> order = feasible;
  Rng rng(opt.seed);
  auto shuffle = [&] {
    for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[static_cast<size_t>(rng.below(i))]);
  };
  auto byPrediction = [&] {
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return res.candidates[a].prediction.ms < res.candidates[b].prediction.ms;
    });
  };

  std::vector<size_t> selected;
  bool halving = false;
  switch (opt.strategy) {
    case Strategy::Fixed: {
      LaunchConfig fixed = w.handTuned();
      auto it = std::find_if(feasible.begin(), feasible.end(), [&](size_t i) { return res.candidates[i].config == fixed; });
      selected.push_back(it != feasible.end() ? *it : feasible.front());
      break;
    }
    case Strategy::Exhaustive: selected = order; break;
    case Strategy::Random: shuffle(); selected.assign(order.begin(), order.begin() + budget); break;
    case Strategy::Adaptive: byPrediction(); selected.assign(order.begin(), order.begin() + budget); halving = true; break;
    case Strategy::AdaptiveNoHalving: byPrediction(); selected.assign(order.begin(), order.begin() + budget); break;
    case Strategy::AdaptiveNoModel: shuffle(); selected.assign(order.begin(), order.begin() + budget); halving = true; break;
  }
  say("strategy " + toString(opt.strategy) + ": evaluating " + std::to_string(selected.size()) + " configuration(s)");

  // Validate every selected candidate before trusting its timing.
  std::vector<size_t> alive;
  for (size_t idx : selected) {
    auto& c = res.candidates[idx];
    if (tr.validate(c)) alive.push_back(idx);
    else say("  rejected " + c.config.str() + " - " + c.note);
  }
  if (alive.empty()) throw Error(w.name() + ": every evaluated configuration failed validation");

  auto medianOf = [&](size_t i) { return res.candidates[i].medianMs; };
  if (halving) {
    int iters = 3;
    while (alive.size() > static_cast<size_t>(finalists)) {
      for (size_t idx : alive) tr.measure(idx, res.candidates[idx], iters);
      std::stable_sort(alive.begin(), alive.end(), [&](size_t a, size_t b) { return medianOf(a) < medianOf(b); });
      size_t keep = std::max<size_t>(static_cast<size_t>(finalists), (alive.size() + 1) / 2);
      for (size_t k = keep; k < alive.size(); ++k) res.candidates[alive[k]].note = "eliminated after " + std::to_string(res.candidates[alive[k]].iterations) + " runs";
      alive.resize(keep);
      say("  halving round: " + std::to_string(alive.size()) + " survivor(s), best so far " +
          res.candidates[alive.front()].config.str() + " (" + fmtTimeMs(medianOf(alive.front())) + ")");
      iters *= 2;
    }
    if (alive.size() == 1 && res.candidates[alive[0]].iterations == 0) tr.measure(alive[0], res.candidates[alive[0]], searchIters);
  } else {
    for (size_t idx : alive) tr.measure(idx, res.candidates[idx], searchIters);
    std::stable_sort(alive.begin(), alive.end(), [&](size_t a, size_t b) { return medianOf(a) < medianOf(b); });
  }

  // Objective-based choice among the fastest finalists.
  size_t chosen = alive.front();
  if (opt.objective != Objective::Performance) {
    if (!Nvml::instance().available()) {
      res.objectiveNote = "NVML unavailable - fell back to the performance objective";
    } else {
      std::vector<size_t> fin(alive.begin(), alive.begin() + std::min<size_t>(alive.size(), 3));
      double bestScore = std::numeric_limits<double>::infinity();
      const double fastest = medianOf(fin.front());
      bool any = false;
      for (size_t idx : fin) {
        auto e = measureEnergy(w, dev, res.candidates[idx].config, 0.75, stream);
        if (!e.joulesPerRun || !e.avgPowerW) continue;
        any = true;
        const double ms = medianOf(idx);
        double score = 0;
        if (opt.objective == Objective::Energy) score = *e.joulesPerRun;
        else if (opt.objective == Objective::Balanced) score = *e.joulesPerRun * ms;
        else score = ms <= fastest * 1.10 ? *e.avgPowerW : std::numeric_limits<double>::infinity();
        res.candidates[idx].note = "energy " + fmtFixed(*e.joulesPerRun * 1e3, 3) + " mJ/run, " +
                                   fmtFixed(*e.avgPowerW, 1) + " W (" + e.source + ")";
        if (score < bestScore) { bestScore = score; chosen = idx; }
      }
      res.objectiveNote = any ? "selected by " + toString(opt.objective) + " objective among " +
                                    std::to_string(fin.size()) + " fastest finalists"
                              : "no energy readings available - fell back to the performance objective";
    }
  }
  res.best = res.candidates[chosen].config;
  res.evaluations = tr.evaluations;
  res.tuningSeconds = std::chrono::duration<double>(clock::now() - t0).count();

  // Independent final measurement: interleave winner and baseline in 3 rounds to
  // cancel slow drift (clocks, temperature), validate both again.
  say("re-measuring winner and baseline independently");
  BenchOptions bo;
  bo.iterations = 0;
  bo.validate = true;
  res.bestResult = benchmarkConfig(w, dev, res.best, bo, stream);
  res.baselineResult = benchmarkConfig(w, dev, baseline, bo, stream);
  std::vector<double> tb, tbase;
  const int per = std::max(3, opt.finalIterations / 3);
  for (int round = 0; round < 3; ++round) {
    auto x = timeRuns(w, res.best, 1, 5.0, per, stream);
    auto y = timeRuns(w, baseline, 1, 5.0, per, stream);
    tb.insert(tb.end(), x.begin(), x.end());
    tbase.insert(tbase.end(), y.begin(), y.end());
  }
  res.timedLaunches = tr.launches + 6LL * (per + 1) + 2;
  auto finish = [&](BenchResult& br, std::vector<double>& t) {
    br.ms = summarize(t);
    const Traffic tt = w.algorithmicTraffic();
    br.gflops = br.ms.median > 0 ? tt.flops / (br.ms.median * 1e6) : 0;
    br.gbps = br.ms.median > 0 ? tt.bytes / (br.ms.median * 1e6) : 0;
  };
  finish(res.bestResult, tb);
  finish(res.baselineResult, tbase);

  if (opt.objective == Objective::Performance && res.best != baseline &&
      res.bestResult.ms.median > res.baselineResult.ms.median * (1.0 - opt.fallbackThreshold)) {
    res.fellBackToBaseline = true;
    res.best = baseline;
    res.bestResult = res.baselineResult;
    say("no measurable improvement over the baseline - keeping the baseline configuration");
  }
  if (!res.bestResult.validation.ok)
    throw Error(w.name() + ": selected configuration " + res.best.str() + " failed final validation: " +
                res.bestResult.validation.detail);
  return res;
}

}  // namespace gpux
