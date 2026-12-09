#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "gpux/benchmark.hpp"
#include "gpux/cost_model.hpp"

namespace gpux {

enum class Strategy {
  Adaptive,           ///< GARA: model ranking + validated successive halving
  Exhaustive,         ///< measure every feasible candidate
  Random,             ///< measure a random subset (budget)
  Fixed,              ///< hand-tuned default, no search
  AdaptiveNoHalving,  ///< ablation: model top-k, each measured fully
  AdaptiveNoModel     ///< ablation: random ranking + successive halving
};

enum class Objective {
  Performance,  ///< minimise median kernel time
  Energy,       ///< minimise joules per run
  Balanced,     ///< minimise energy-delay product (J * s)
  Thermal       ///< lowest average power among configs within 10% of the fastest
};

std::string toString(Strategy s);
std::string toString(Objective o);
Strategy parseStrategy(const std::string& s);  ///< throws UsageError
Objective parseObjective(const std::string& s);

struct TuneOptions {
  Strategy strategy = Strategy::Adaptive;
  Objective objective = Objective::Performance;
  int budget = 0;              ///< candidates to measure (0 = automatic)
  int finalIterations = 30;    ///< independent re-measurement of winner and baseline
  double fallbackThreshold = 0.02;  ///< keep baseline unless winner is >2% faster
  uint64_t seed = 42;
  std::function<void(const std::string&)> progress;  ///< optional progress messages
};

struct CandidateRecord {
  LaunchConfig config;
  Prediction prediction;
  bool measured = false;
  bool valid = false;
  int iterations = 0;          ///< timed iterations accumulated during search
  double medianMs = 0.0;       ///< during-search estimate (biased; not reported as result)
  std::string note;
};

struct TuneResult {
  LaunchConfig best;
  BenchResult bestResult;      ///< independent final measurement
  BenchResult baselineResult;  ///< independent final measurement
  std::vector<CandidateRecord> candidates;
  int feasibleCandidates = 0;
  int evaluations = 0;         ///< distinct configurations executed
  long long timedLaunches = 0;
  double tuningSeconds = 0.0;  ///< wall time of the search (excludes final re-measurement)
  bool fellBackToBaseline = false;
  std::string objectiveNote;
  double speedup() const {
    return bestResult.ms.median > 0 ? baselineResult.ms.median / bestResult.ms.median : 0.0;
  }
};

TuneResult autotune(Workload& w, const DeviceInfo& dev, const TuneOptions& opt, cudaStream_t stream);

}  // namespace gpux
