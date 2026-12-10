#pragma once
#include "gpux/gpu_runtime.hpp"

#include <cmath>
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
  AdaptiveNoModel,    ///< ablation: random ranking + successive halving
  GaraX               ///< GARA-X: cost-function search with a calibrated model and an overhead-aware stopping rule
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

/// Weights of the GARA-X cost  C = alpha*T + beta*E + gamma*M + delta*O, where every
/// term is normalised to the baseline configuration (baseline = 1, O = 0):
///   T = kernel time / baseline time, E = energy per run / baseline energy,
///   M = device memory footprint / baseline footprint,
///   O = search time / (expectedRuns * baseline time).
/// With alpha = delta = 1, C is the total time of tuning plus expectedRuns runs,
/// relative to simply running the baseline expectedRuns times.
struct CostWeights {
  double alpha = 1.0;  ///< execution time
  double beta = 0.0;   ///< energy
  double gamma = 0.0;  ///< memory
  double delta = 1.0;  ///< optimisation overhead
  /// "a,b,g,d" (missing trailing values keep their defaults); throws UsageError.
  static CostWeights parse(const std::string& s);
  /// Preset for an objective: performance (1,0,0,1), energy (0,1,0,1), balanced (1,1,0,1), thermal (0.5,1,0,1).
  static CostWeights forObjective(Objective o);
  std::string str() const;
};

/// One configuration's GARA-X cost, raw and normalised.
struct CostTerms {
  double timeMs = 0.0;       ///< T (median kernel time)
  double energyJ = NAN;      ///< E (joules per run; NaN = not measured)
  double memoryBytes = 0.0;  ///< M (device footprint)
  double overheadS = 0.0;    ///< O (search seconds attributed to this decision)
  double tHat = 1.0, eHat = NAN, mHat = 1.0, oHat = 0.0;
  double cost = 0.0;         ///< alpha*tHat + beta*eHat + gamma*mHat + delta*oHat (terms that were not measured are left out)
};

struct TuneOptions {
  Strategy strategy = Strategy::Adaptive;
  Objective objective = Objective::Performance;
  int budget = 0;              ///< candidates to measure (0 = automatic)
  int finalIterations = 30;    ///< independent re-measurement of winner and baseline
  double fallbackThreshold = 0.02;  ///< keep baseline unless winner is >2% faster
  uint64_t seed = 42;
  // GARA-X only
  CostWeights weights;          ///< used when weightsSet, otherwise CostWeights::forObjective(objective)
  bool weightsSet = false;
  double expectedRuns = 10000;  ///< executions the decision is amortised over (normalises O)
  size_t memoryLimitBytes = 0;  ///< hardware constraint: reject configurations with a larger footprint (0 = none)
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
  // GARA-X only
  CostWeights weights;
  CostTerms bestCost, baselineCost;
  std::string stopReason;      ///< why the search stopped
  double modelCalibration = 0; ///< measured/predicted time ratio learned during the search
  double speedup() const {
    return bestResult.ms.median > 0 ? baselineResult.ms.median / bestResult.ms.median : 0.0;
  }
};

TuneResult autotune(Workload& w, const DeviceInfo& dev, const TuneOptions& opt, gpuStream_t stream);

}  // namespace gpux
