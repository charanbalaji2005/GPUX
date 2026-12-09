#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gpux {

/// Descriptive statistics of a sample of measurements.
struct Summary {
  size_t n = 0;
  double mean = 0, median = 0, stddev = 0, min = 0, max = 0;
  double p05 = 0, p95 = 0;
  double ci95 = 0;  ///< half-width of the 95% confidence interval of the mean (Student t)
  double cv() const { return mean > 0 ? stddev / mean : 0.0; }
};

Summary summarize(std::vector<double> samples);
double percentile(const std::vector<double>& sorted, double p);  ///< p in [0,100], linear interp.
double studentT975(size_t degreesOfFreedom);

/// Deterministic, platform-independent PRNG (SplitMix64) for reproducible inputs.
class Rng {
 public:
  explicit Rng(uint64_t seed) : s_(seed) {}
  uint64_t next() {
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  /// Uniform float in [lo, hi) with 24 bits of randomness.
  float uniform(float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(next() >> 40) * (1.0f / 16777216.0f);
  }
  /// Uniform integer in [0, n).
  uint64_t below(uint64_t n) { return n ? next() % n : 0; }

 private:
  uint64_t s_;
};

}  // namespace gpux
