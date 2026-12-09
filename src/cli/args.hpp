#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace gpux {
namespace cli {

struct OptionSpec {
  std::string name;       ///< without leading dashes
  bool takesValue = false;
  std::string valueName;  ///< e.g. "N" (help text)
  std::string help;
};

class Args {
 public:
  std::string command;
  std::vector<std::string> positional;
  std::map<std::string, std::string> values;
  std::set<std::string> flags;

  bool has(const std::string& name) const { return flags.count(name) || values.count(name); }
  std::string get(const std::string& name, const std::string& def = "") const;
  long long getInt(const std::string& name, long long def, long long min, long long max) const;
  double getDouble(const std::string& name, double def, double min, double max) const;
  uint64_t getCount(const std::string& name, uint64_t def) const;  ///< 4096, 16M, 2^24
  uint64_t getBytes(const std::string& name, uint64_t def) const;  ///< 512MB, 12GB, 4GiB
  std::vector<std::string> getList(const std::string& name) const;  ///< comma separated
};

/// Parse argv[start..] against the allowed options (command + global).
/// Throws UsageError for unknown options or missing values (with suggestions).
Args parse(const std::vector<std::string>& argv, const std::string& command, const std::vector<OptionSpec>& allowed);

size_t editDistance(const std::string& a, const std::string& b);
std::string suggest(const std::string& word, const std::vector<std::string>& candidates);

}  // namespace cli
}  // namespace gpux
