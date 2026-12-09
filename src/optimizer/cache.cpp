#include "gpux/cache.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "gpux/error.hpp"
#include "gpux/json.hpp"
#include "gpux/platform.hpp"
#include "gpux/version.hpp"

namespace gpux {

TuningCache::TuningCache(std::string path) : path_(std::move(path)) { load(); }

int TuningCache::sizeBucket(size_t size) {
  if (size == 0) return 0;
  return static_cast<int>(std::lround(2.0 * std::log2(static_cast<double>(size))));
}

std::string TuningCache::makeKey(const std::string& uuid, const std::string& kernel, size_t size,
                                 const std::string& objective) {
  return uuid + "|" + kernel + "|b" + std::to_string(sizeBucket(size)) + "|" + objective;
}

void TuningCache::load() {
  entries_.clear();
  std::ifstream in(path_);
  if (!in) return;
  std::stringstream ss;
  ss << in.rdbuf();
  Json doc;
  try {
    doc = Json::parse(ss.str());
  } catch (const Error&) {
    return;  // corrupt cache is ignored and rewritten on next store
  }
  for (const auto& j : doc.at("entries").items()) {
    CacheEntry e;
    e.key = j.at("key").asString();
    e.gpuUuid = j.at("gpu_uuid").asString();
    e.gpuName = j.at("gpu_name").asString();
    e.kernel = j.at("kernel").asString();
    e.objective = j.at("objective").asString();
    e.driver = j.at("driver").asString();
    e.gpuxVersion = j.at("gpux_version").asString();
    e.size = static_cast<size_t>(j.at("size").asNumber());
    e.config.variant = j.at("variant").asString();
    e.config.block = static_cast<int>(j.at("block").asNumber());
    e.config.param = static_cast<int>(j.at("param").asNumber());
    e.bestMs = j.at("best_ms").asNumber();
    e.baselineMs = j.at("baseline_ms").asNumber();
    e.smClockMHzAtTune = j.at("sm_clock_mhz").asNumber();
    e.timestamp = static_cast<long long>(j.at("timestamp").asNumber());
    if (!e.key.empty()) entries_.push_back(e);
  }
}

void TuningCache::save() const {
  Json doc = Json::object();
  doc["format"] = 1;
  Json arr = Json::array();
  for (const auto& e : entries_) {
    Json j = Json::object();
    j["key"] = e.key; j["gpu_uuid"] = e.gpuUuid; j["gpu_name"] = e.gpuName; j["kernel"] = e.kernel;
    j["objective"] = e.objective; j["driver"] = e.driver; j["gpux_version"] = e.gpuxVersion;
    j["size"] = static_cast<double>(e.size); j["variant"] = e.config.variant; j["block"] = e.config.block;
    j["param"] = e.config.param; j["best_ms"] = e.bestMs; j["baseline_ms"] = e.baselineMs;
    j["sm_clock_mhz"] = e.smClockMHzAtTune; j["timestamp"] = e.timestamp;
    arr.push(j);
  }
  doc["entries"] = arr;
  // Write-then-rename so an interrupted write never corrupts the cache.
  const std::string tmp = path_ + ".tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (!out) throw Error("cannot write tuning cache " + tmp);
    out << doc.dump(2) << "\n";
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path_, ec);
  if (ec) {
    std::filesystem::remove(path_, ec);
    std::filesystem::rename(tmp, path_, ec);
    if (ec) throw Error("cannot replace tuning cache " + path_ + ": " + ec.message());
  }
}

std::optional<CacheEntry> TuningCache::lookup(const std::string& uuid, const std::string& kernel, size_t size,
                                              const std::string& objective, const std::string& driver) const {
  const std::string key = makeKey(uuid, kernel, size, objective);
  for (const auto& e : entries_)
    if (e.key == key && e.driver == driver && e.gpuxVersion == kVersion) return e;
  return std::nullopt;
}

void TuningCache::store(const CacheEntry& in) {
  CacheEntry e = in;
  e.key = makeKey(e.gpuUuid, e.kernel, e.size, e.objective);
  e.gpuxVersion = kVersion;
  if (e.timestamp == 0) e.timestamp = unixTimeNow();
  bool replaced = false;
  for (auto& x : entries_)
    if (x.key == e.key) { x = e; replaced = true; }
  if (!replaced) entries_.push_back(e);
  save();
}

std::vector<CacheEntry> TuningCache::entries() const { return entries_; }

size_t TuningCache::clear() {
  size_t n = entries_.size();
  entries_.clear();
  std::error_code ec;
  std::filesystem::remove(path_, ec);
  return n;
}

}  // namespace gpux
