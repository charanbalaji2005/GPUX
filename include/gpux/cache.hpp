#pragma once
#include <optional>
#include <string>
#include <vector>

#include "gpux/workload.hpp"

namespace gpux {

/// Persisted tuning decision, keyed by device UUID, kernel, size bucket and objective.
struct CacheEntry {
  std::string key;
  std::string gpuUuid, gpuName, kernel, objective, driver, gpuxVersion;
  size_t size = 0;
  LaunchConfig config;
  double bestMs = 0.0, baselineMs = 0.0;
  double smClockMHzAtTune = 0.0;  ///< 0 if unknown
  long long timestamp = 0;        ///< unix seconds
};

class TuningCache {
 public:
  explicit TuningCache(std::string path);
  /// Entry for this exact key, or nullopt if absent / produced by another driver or GPUX version.
  std::optional<CacheEntry> lookup(const std::string& uuid, const std::string& kernel, size_t size,
                                   const std::string& objective, const std::string& driver) const;
  void store(const CacheEntry& e);
  std::vector<CacheEntry> entries() const;
  size_t clear();
  const std::string& path() const { return path_; }
  /// Sizes within a factor of ~1.41 share a bucket.
  static int sizeBucket(size_t size);
  static std::string makeKey(const std::string& uuid, const std::string& kernel, size_t size,
                             const std::string& objective);

 private:
  void load();
  void save() const;
  std::string path_;
  std::vector<CacheEntry> entries_;
};

}  // namespace gpux
