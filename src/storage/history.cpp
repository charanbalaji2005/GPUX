#include "gpux/history.hpp"

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "gpux/error.hpp"
#include "gpux/platform.hpp"
#include "gpux/stats.hpp"

namespace gpux {

History::History(std::string path) : path_(std::move(path)) {}

std::string History::append(Json record) const {
  static std::atomic<uint64_t> counter{0};
  const long long now = unixTimeNow();
  if (!record.contains("time")) record["time"] = now;
  if (!record.contains("id")) {
    Rng rng(static_cast<uint64_t>(now) * 1000003ULL + counter.fetch_add(1));
    char buf[32];
    std::snprintf(buf, sizeof buf, "%llx-%04llx", static_cast<unsigned long long>(now),
                  static_cast<unsigned long long>(rng.next() & 0xFFFF));
    record["id"] = std::string(buf);
  }
  std::ofstream out(path_, std::ios::app);
  if (!out) throw Error("cannot append to history file " + path_);
  out << record.dump() << "\n";
  return record.at("id").asString();
}

std::vector<Json> History::load() const {
  std::vector<Json> v;
  std::ifstream in(path_);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    try {
      Json j = Json::parse(line);
      if (j.isObject()) v.push_back(std::move(j));
    } catch (const Error&) {
      // skip malformed / truncated lines (e.g. after a crash mid-write)
    }
  }
  return v;
}

size_t History::clear() const {
  size_t n = load().size();
  std::error_code ec;
  std::filesystem::remove(path_, ec);
  return n;
}

}  // namespace gpux
