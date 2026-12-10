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
//
// GARA-X (Strategy::GaraX, see docs/ALGORITHM.md) replaces steps 3-6 with a
// sequential search on the normalised cost C = aT + bE + gM + dO: the cost model is
// calibrated against every measurement, and the search stops as soon as even a
// perfect (roofline-bound) kernel could not save more than measuring the next
// candidate costs, amortised over the expected number of runs.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>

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
    case Strategy::GaraX: return "gara-x";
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
  if (s == "gara-x" || s == "garax") return Strategy::GaraX;
  throw UsageError("unknown strategy '" + in + "' (gara-x, adaptive, exhaustive, random, fixed, adaptive-nohalving, adaptive-nomodel)");
}
Objective parseObjective(const std::string& in) {
  const std::string s = toLower(in);
  if (s == "performance" || s == "perf" || s == "speed" || s == "auto" || s == "automatic") return Objective::Performance;
  if (s == "energy") return Objective::Energy;
  if (s == "balanced" || s == "edp") return Objective::Balanced;
  if (s == "thermal" || s == "power") return Objective::Thermal;
  throw UsageError("unknown mode '" + in + "' (performance, energy, balanced, thermal)");
}

CostWeights CostWeights::parse(const std::string& in) {
  CostWeights w;
  double* slots[] = {&w.alpha, &w.beta, &w.gamma, &w.delta};
  std::string t = in;
  std::replace(t.begin(), t.end(), ':', ',');
  const auto parts = split(t, ',');
  if (parts.empty() || parts.size() > 4)
    throw UsageError("invalid --weights '" + in + "' (expected alpha,beta,gamma,delta, e.g. 1,0,0,1)");
  for (size_t i = 0; i < parts.size(); ++i) {
    if (parts[i].empty()) continue;
    try {
      size_t used = 0;
      const double v = std::stod(parts[i], &used);
      if (used != parts[i].size() || !(v >= 0) || !std::isfinite(v)) throw std::invalid_argument("x");
      *slots[i] = v;
    } catch (const std::exception&) {
      throw UsageError("invalid --weights '" + in + "': weights must be non-negative numbers");
    }
  }
  if (w.alpha + w.beta + w.gamma <= 0) throw UsageError("--weights: at least one of alpha, beta, gamma must be > 0");
  return w;
}

CostWeights CostWeights::forObjective(Objective o) {
  CostWeights w;
  switch (o) {
    case Objective::Performance: w = {1.0, 0.0, 0.0, 1.0}; break;
    case Objective::Energy: w = {0.0, 1.0, 0.0, 1.0}; break;
    case Objective::Balanced: w = {1.0, 1.0, 0.0, 1.0}; break;
    case Objective::Thermal: w = {0.5, 1.0, 0.0, 1.0}; break;
  }
  return w;
}

std::string CostWeights::str() const {
  return fmtFixed(alpha, 2) + "," + fmtFixed(beta, 2) + "," + fmtFixed(gamma, 2) + "," + fmtFixed(delta, 2);
}

namespace {

struct Tracker {
  Workload& w;
  gpuStream_t s;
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

// ---------------------------------------------------------------------------
// GARA-X
// ---------------------------------------------------------------------------
struct GaraXOutcome {
  size_t chosen = 0;
  std::optional<double> chosenJ, baselineJ;  // energy per run, if the beta term was measured
  std::string energySource;
};

GaraXOutcome garaxSelect(Workload& w, const DeviceInfo& dev, const TuneOptions& opt, TuneResult& res,
                         const std::vector<size_t>& feasible, size_t baseIdx, Tracker& tr,
                         const std::function<void(const std::string&)>& say) {
  using clock = std::chrono::steady_clock;
  const CostWeights& cw = res.weights;
  const double runs = std::max(1.0, opt.expectedRuns);
  const bool energyOn = cw.beta > 0 && Nvml::instance().available();
  // While searching, energy is not measured (it needs ~1 s per configuration).
  // Time is its proxy (E = P*T), so the search ranks by time even if alpha = 0.
  const double aRank = cw.alpha > 0 ? cw.alpha : 1.0;
  auto& C = res.candidates;
  const double baseFoot = std::max<double>(1.0, static_cast<double>(w.footprintBytes(C[baseIdx].config)));
  auto mHat = [&](size_t i) { return static_cast<double>(w.footprintBytes(C[i].config)) / baseFoot; };
  auto medianOf = [&](size_t i) { return C[i].medianMs; };

  // 1. Measure the baseline: every normalised term is relative to it.
  auto tEval = clock::now();
  if (!tr.validate(C[baseIdx])) throw Error(w.name() + ": baseline configuration failed validation: " + C[baseIdx].note);
  tr.measure(baseIdx, C[baseIdx], 5);
  double evalSeconds = std::chrono::duration<double>(clock::now() - tEval).count();
  const double tb = std::max(medianOf(baseIdx), 1e-6);

  // Model calibration: geometric mean of measured/predicted over every measurement.
  // The most optimistic ratio seen (capped at 1) scales the best-case bound: a lower
  // bound must never be inflated by the inefficiency of the kernels measured so far.
  double logSum = 0.0, minRatio = 1.0;
  int logCount = 0;
  auto learn = [&](size_t i) {
    if (C[i].prediction.ms > 0 && medianOf(i) > 0) {
      const double ratio = medianOf(i) / C[i].prediction.ms;
      logSum += std::log(ratio);
      ++logCount;
      minRatio = std::min(minRatio, ratio);
    }
  };
  auto scale = [&] { return logCount ? std::exp(logSum / logCount) : 1.0; };
  learn(baseIdx);

  auto partial = [&](size_t i, double ms) { return aRank * ms / tb + cw.gamma * mHat(i); };
  auto predicted = [&](size_t i) { return partial(i, scale() * C[i].prediction.ms); };

  size_t incumbent = baseIdx;
  double incCost = partial(baseIdx, tb);
  std::vector<size_t> remaining;
  for (size_t i : feasible) if (i != baseIdx) remaining.push_back(i);
  const int n = static_cast<int>(feasible.size());
  const int maxEvals = opt.budget > 0 ? std::min(opt.budget, n)
                                      : std::min(n, static_cast<int>(std::ceil(3.0 * std::sqrt(static_cast<double>(n)))) + 3);
  const int patience = 4;
  int evals = 1, noImprove = 0;
  res.stopReason = "every feasible configuration evaluated";

  // 2. Sequential search in order of calibrated predicted cost.
  while (!remaining.empty()) {
    if (evals >= maxEvals) { res.stopReason = "evaluation budget reached (" + std::to_string(maxEvals) + ")"; break; }
    if (noImprove >= patience) { res.stopReason = std::to_string(patience) + " evaluations in a row without a >1% improvement"; break; }
    std::stable_sort(remaining.begin(), remaining.end(), [&](size_t a, size_t b) { return predicted(a) < predicted(b); });
    // Best case for ANY remaining candidate: its roofline bound and the smallest footprint.
    double boundMin = std::numeric_limits<double>::infinity(), memMin = std::numeric_limits<double>::infinity();
    for (size_t i : remaining) { boundMin = std::min(boundMin, C[i].prediction.boundMs); memMin = std::min(memMin, mHat(i)); }
    const double bestCase = aRank * minRatio * boundMin / tb + cw.gamma * memMin;
    const double nextOverhead = cw.delta * evalSeconds / (runs * tb * 1e-3);
    if (incCost - bestCase <= nextOverhead) {
      res.stopReason = "remaining possible gain (" + fmtFixed(std::max(0.0, incCost - bestCase), 4) +
                       ") below the cost of another evaluation (" + fmtFixed(nextOverhead, 4) + ")";
      break;
    }
    const size_t c = remaining.front();
    remaining.erase(remaining.begin());
    ++evals;
    tEval = clock::now();
    if (!tr.validate(C[c])) { say("  rejected " + C[c].config.str() + " - " + C[c].note); ++noImprove; continue; }
    tr.measure(c, C[c], 5);
    learn(c);
    evalSeconds = 0.5 * evalSeconds + 0.5 * std::chrono::duration<double>(clock::now() - tEval).count();
    const double pc = partial(c, medianOf(c));
    if (pc < incCost * 0.99) {
      incumbent = c;
      incCost = pc;
      noImprove = 0;
      say("  new best " + C[c].config.str() + " (" + fmtTimeMs(medianOf(c)) + ", cost " + fmtFixed(pc, 3) + ")");
    } else {
      ++noImprove;
    }
  }
  res.modelCalibration = scale();
  for (size_t i : remaining) if (C[i].note.empty()) C[i].note = "skipped (search stopped)";
  say("search stopped: " + res.stopReason);

  // 3. Confirm: successive halving among the best measured candidates.
  std::vector<size_t> pool;
  for (size_t i : feasible) if (C[i].measured && C[i].valid && C[i].iterations > 0) pool.push_back(i);
  auto byPartial = [&](std::vector<size_t>& v) {
    std::stable_sort(v.begin(), v.end(), [&](size_t a, size_t b) { return partial(a, medianOf(a)) < partial(b, medianOf(b)); });
  };
  byPartial(pool);
  if (pool.size() > 4) pool.resize(4);
  const size_t finalists = energyOn ? 3 : 1;
  int iters = 6;
  while (pool.size() > finalists) {
    for (size_t i : pool) tr.measure(i, C[i], iters);
    byPartial(pool);
    pool.resize(std::max(finalists, (pool.size() + 1) / 2));
    iters *= 2;
  }
  (void)incumbent;

  GaraXOutcome out;
  out.chosen = pool.front();
  // 4. Energy term: measure the finalists and the baseline, then minimise the full cost.
  if (energyOn) {
    auto eb = measureEnergy(w, dev, C[baseIdx].config, 0.75, tr.s);
    if (eb.joulesPerRun && *eb.joulesPerRun > 0) {
      out.baselineJ = eb.joulesPerRun;
      out.energySource = eb.source;
      double best = std::numeric_limits<double>::infinity();
      for (size_t i : pool) {
        auto e = (i == baseIdx) ? eb : measureEnergy(w, dev, C[i].config, 0.75, tr.s);
        if (!e.joulesPerRun) continue;
        const double full = cw.alpha * medianOf(i) / tb + cw.beta * (*e.joulesPerRun / *eb.joulesPerRun) + cw.gamma * mHat(i);
        C[i].note = "energy " + fmtFixed(*e.joulesPerRun * 1e3, 3) + " mJ/run (" + e.source + ")";
        if (full < best) { best = full; out.chosen = i; out.chosenJ = e.joulesPerRun; }
      }
    }
    if (!out.baselineJ) res.objectiveNote = "energy readings unavailable - the beta (energy) term was left out";
  } else if (cw.beta > 0) {
    res.objectiveNote = "NVML unavailable - the beta (energy) term was left out";
  }
  return out;
}

}  // namespace

TuneResult autotune(Workload& w, const DeviceInfo& dev, const TuneOptions& opt, gpuStream_t stream) {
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
  // Hardware/user constraint: device memory footprint of the configuration.
  if (opt.memoryLimitBytes > 0) {
    for (auto& c : res.candidates) {
      if (!c.prediction.feasible) continue;
      const size_t foot = w.footprintBytes(c.config);
      if (foot > opt.memoryLimitBytes) {
        c.prediction.feasible = false;
        c.prediction.reason = "footprint " + fmtBytes(static_cast<double>(foot)) + " exceeds --mem-limit";
        c.note = "infeasible: " + c.prediction.reason;
      }
    }
  }
  std::vector<size_t> feasible;
  for (size_t i = 0; i < res.candidates.size(); ++i)
    if (res.candidates[i].prediction.feasible) feasible.push_back(i);
  res.feasibleCandidates = static_cast<int>(feasible.size());
  if (feasible.empty()) throw Error(w.name() + ": no candidate configuration is runnable on " + dev.name);
  say(std::to_string(feasible.size()) + "/" + std::to_string(res.candidates.size()) + " candidate configurations feasible");

  LaunchConfig baseline = w.baseline();
  size_t baseIdx = feasible.front();
  {
    auto it = std::find_if(feasible.begin(), feasible.end(), [&](size_t i) { return res.candidates[i].config == baseline; });
    if (it != feasible.end()) baseIdx = *it;
    else baseline = res.candidates[baseIdx].config;
  }

  Tracker tr{w, stream, 0, 0, std::vector<std::vector<double>>(res.candidates.size())};
  res.weights = opt.weightsSet ? opt.weights : CostWeights::forObjective(opt.objective);
  GaraXOutcome gx;
  const bool garax = opt.strategy == Strategy::GaraX;
  size_t chosen = baseIdx;
  if (garax) {
    say("GARA-X: weights alpha,beta,gamma,delta = " + res.weights.str() + ", amortised over " +
        fmtCount(opt.expectedRuns) + " runs");
    gx = garaxSelect(w, dev, opt, res, feasible, baseIdx, tr, say);
    chosen = gx.chosen;
  } else {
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
      case Strategy::GaraX: break;  // handled above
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
    chosen = alive.front();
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
  }  // non-GARA-X strategies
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

  if (garax) {
    const CostWeights& cw = res.weights;
    const double tBase = std::max(res.baselineResult.ms.median, 1e-9);
    const double runs = std::max(1.0, opt.expectedRuns);
    const double baseFoot = std::max<double>(1.0, static_cast<double>(w.footprintBytes(baseline)));
    auto terms = [&](const LaunchConfig& c, const BenchResult& br, std::optional<double> joules, double overheadS) {
      CostTerms t;
      t.timeMs = br.ms.median;
      t.memoryBytes = static_cast<double>(w.footprintBytes(c));
      t.overheadS = overheadS;
      t.tHat = br.ms.median / tBase;
      t.mHat = t.memoryBytes / baseFoot;
      t.oHat = overheadS / (runs * tBase * 1e-3);
      t.cost = cw.alpha * t.tHat + cw.gamma * t.mHat + cw.delta * t.oHat;
      if (joules && gx.baselineJ) {
        t.energyJ = *joules;
        t.eHat = *joules / *gx.baselineJ;
        t.cost += cw.beta * t.eHat;
      }
      return t;
    };
    const bool sameAsBase = res.best == baseline;
    res.baselineCost = terms(baseline, res.baselineResult, gx.baselineJ, 0.0);
    res.bestCost = terms(res.best, res.bestResult, sameAsBase ? gx.baselineJ : gx.chosenJ, res.tuningSeconds);
    // Keep the baseline unless the chosen configuration is measurably cheaper (search overhead excluded: it is spent either way).
    const double runCost = res.bestCost.cost - cw.delta * res.bestCost.oHat;
    const double baseRunCost = res.baselineCost.cost;
    if (!sameAsBase && runCost > baseRunCost * (1.0 - opt.fallbackThreshold)) {
      res.fellBackToBaseline = true;
      res.best = baseline;
      res.bestResult = res.baselineResult;
      res.bestCost = terms(baseline, res.baselineResult, gx.baselineJ, res.tuningSeconds);
      say("no configuration is measurably cheaper than the baseline - keeping the baseline configuration");
    }
  } else if (opt.objective == Objective::Performance && res.best != baseline &&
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
