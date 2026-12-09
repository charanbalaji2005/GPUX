#include "cli/args.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "core/format.hpp"
#include "gpux/error.hpp"

namespace gpux {
namespace cli {

std::string Args::get(const std::string& name, const std::string& def) const {
  auto it = values.find(name);
  return it == values.end() ? def : it->second;
}

long long Args::getInt(const std::string& name, long long def, long long min, long long max) const {
  auto it = values.find(name);
  if (it == values.end()) return def;
  char* end = nullptr;
  const long long v = std::strtoll(it->second.c_str(), &end, 10);
  if (end == it->second.c_str() || *end != '\0')
    throw UsageError("--" + name + " expects an integer, got '" + it->second + "'");
  if (v < min || v > max)
    throw UsageError("--" + name + " must be between " + std::to_string(min) + " and " + std::to_string(max));
  return v;
}

double Args::getDouble(const std::string& name, double def, double min, double max) const {
  auto it = values.find(name);
  if (it == values.end()) return def;
  char* end = nullptr;
  const double v = std::strtod(it->second.c_str(), &end);
  if (end == it->second.c_str() || *end != '\0' || !std::isfinite(v))
    throw UsageError("--" + name + " expects a number, got '" + it->second + "'");
  if (v < min || v > max)
    throw UsageError("--" + name + " must be between " + fmtFixed(min, 1) + " and " + fmtFixed(max, 1));
  return v;
}

uint64_t Args::getCount(const std::string& name, uint64_t def) const {
  auto it = values.find(name);
  return it == values.end() ? def : parseCount(it->second);
}

uint64_t Args::getBytes(const std::string& name, uint64_t def) const {
  auto it = values.find(name);
  return it == values.end() ? def : parseBytes(it->second);
}

std::vector<std::string> Args::getList(const std::string& name) const {
  auto it = values.find(name);
  return it == values.end() ? std::vector<std::string>{} : split(it->second, ',');
}

size_t editDistance(const std::string& a, const std::string& b) {
  std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
  for (size_t j = 0; j <= b.size(); ++j) prev[j] = j;
  for (size_t i = 1; i <= a.size(); ++i) {
    cur[0] = i;
    for (size_t j = 1; j <= b.size(); ++j)
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0u : 1u)});
    std::swap(prev, cur);
  }
  return prev[b.size()];
}

std::string suggest(const std::string& word, const std::vector<std::string>& candidates) {
  std::string best;
  size_t bestD = 3;
  for (const auto& c : candidates) {
    const size_t d = editDistance(word, c);
    if (d < bestD) { bestD = d; best = c; }
  }
  return best;
}

Args parse(const std::vector<std::string>& argv, const std::string& command, const std::vector<OptionSpec>& allowed) {
  Args a;
  a.command = command;
  std::vector<std::string> names;
  for (const auto& o : allowed) names.push_back(o.name);
  for (size_t i = 0; i < argv.size(); ++i) {
    const std::string& tok = argv[i];
    if (tok == "-h") { a.flags.insert("help"); continue; }
    if (tok.size() > 2 && tok.compare(0, 2, "--") == 0) {
      std::string name = tok.substr(2), value;
      bool hasValue = false;
      const auto eq = name.find('=');
      if (eq != std::string::npos) { value = name.substr(eq + 1); name = name.substr(0, eq); hasValue = true; }
      auto it = std::find_if(allowed.begin(), allowed.end(), [&](const OptionSpec& o) { return o.name == name; });
      if (it == allowed.end()) {
        std::string msg = "unknown option --" + name + " for 'gpux " + command + "'";
        const std::string s = suggest(name, names);
        if (!s.empty()) msg += " (did you mean --" + s + "?)";
        throw UsageError(msg + "\nRun 'gpux help " + command + "' for the list of options.");
      }
      if (it->takesValue) {
        if (!hasValue) {
          if (i + 1 >= argv.size()) throw UsageError("option --" + name + " requires a value (" + it->valueName + ")");
          value = argv[++i];
        }
        a.values[name] = value;
      } else {
        if (hasValue) throw UsageError("option --" + name + " does not take a value");
        a.flags.insert(name);
      }
    } else {
      a.positional.push_back(tok);
    }
  }
  return a;
}

}  // namespace cli
}  // namespace gpux
