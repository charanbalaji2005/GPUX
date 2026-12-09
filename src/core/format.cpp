#include "core/format.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "gpux/error.hpp"

namespace gpux {

std::string fmtFixed(double v, int decimals) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*f", decimals, v);
  return buf;
}

std::string fmtTimeMs(double ms) {
  if (!std::isfinite(ms)) return "n/a";
  double a = std::fabs(ms);
  if (a < 1e-3) return fmtFixed(ms * 1e6, 1) + " ns";
  if (a < 1.0) return fmtFixed(ms * 1e3, a < 0.01 ? 2 : 1) + " us";
  if (a < 1000.0) return fmtFixed(ms, a < 10 ? 3 : 2) + " ms";
  return fmtFixed(ms / 1000.0, 2) + " s";
}

std::string fmtBytes(double b) {
  const char* units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  int u = 0;
  while (std::fabs(b) >= 1024.0 && u < 4) { b /= 1024.0; ++u; }
  return fmtFixed(b, u == 0 ? 0 : (b < 10 ? 2 : 1)) + " " + units[u];
}

std::string fmtRate(double v, const std::string& unit) {
  if (!std::isfinite(v)) return "n/a";
  return fmtFixed(v, v < 10 ? 2 : (v < 1000 ? 1 : 0)) + " " + unit;
}

std::string fmtPercent(double f, int decimals, bool sign) {
  std::string s = fmtFixed(f * 100.0, decimals) + "%";
  if (sign && f > 0) s = "+" + s;
  return s;
}

std::string fmtCount(double v) {
  const char* suf[] = {"", "K", "M", "G", "T"};
  int u = 0;
  while (std::fabs(v) >= 1000.0 && u < 4) { v /= 1000.0; ++u; }
  return fmtFixed(v, (u == 0 || v >= 100) ? 0 : 1) + suf[u];
}

std::string fmtSize(double d) {
  if (!(d >= 0) || d > 9e18) return "?";
  const unsigned long long v = static_cast<unsigned long long>(d);
  if (v >= (1ULL << 30) && v % (1ULL << 30) == 0) return std::to_string(v >> 30) + "G";
  if (v >= (1ULL << 20) && v % (1ULL << 20) == 0) return std::to_string(v >> 20) + "M";
  if (v >= 16384 && v % 1024 == 0) return std::to_string(v >> 10) + "K";
  return std::to_string(v);
}

std::string toLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::string trim(const std::string& s) {
  size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == sep) { out.push_back(trim(cur)); cur.clear(); }
    else cur += c;
  }
  out.push_back(trim(cur));
  out.erase(std::remove(out.begin(), out.end(), std::string()), out.end());
  return out;
}

namespace {
double parseNumberPrefix(const std::string& s, std::string& rest) {
  const char* b = s.c_str();
  char* e = nullptr;
  double v = std::strtod(b, &e);
  if (e == b || !std::isfinite(v) || v < 0) throw UsageError("invalid number: '" + s + "'");
  rest = toLower(trim(std::string(e)));
  return v;
}
uint64_t toU64(double v, const std::string& orig) {
  if (v > 1.8e19) throw UsageError("value too large: '" + orig + "'");
  return static_cast<uint64_t>(std::llround(v));
}
}  // namespace

uint64_t parseCount(const std::string& in) {
  std::string s = trim(in);
  if (s.empty()) throw UsageError("empty count");
  auto caret = s.find('^');
  if (caret != std::string::npos) {
    std::string r1, r2;
    double base = parseNumberPrefix(s.substr(0, caret), r1);
    double exp = parseNumberPrefix(s.substr(caret + 1), r2);
    if (!r1.empty() || !r2.empty() || exp > 62) throw UsageError("invalid count: '" + in + "'");
    return toU64(std::pow(base, exp), in);
  }
  std::string rest;
  double v = parseNumberPrefix(s, rest);
  double mul = 1;
  if (rest.empty()) mul = 1;
  else if (rest == "k") mul = 1024.0;
  else if (rest == "m") mul = 1024.0 * 1024.0;
  else if (rest == "g") mul = 1024.0 * 1024.0 * 1024.0;
  else throw UsageError("invalid count suffix in '" + in + "' (use K, M, G or 2^N)");
  return toU64(v * mul, in);
}

uint64_t parseBytes(const std::string& in) {
  std::string rest;
  double v = parseNumberPrefix(trim(in), rest);
  double mul;
  if (rest.empty() || rest == "b") mul = 1;
  else if (rest == "kb") mul = 1e3;
  else if (rest == "mb") mul = 1e6;
  else if (rest == "gb") mul = 1e9;
  else if (rest == "tb") mul = 1e12;
  else if (rest == "k" || rest == "kib") mul = 1024.0;
  else if (rest == "m" || rest == "mib") mul = 1024.0 * 1024.0;
  else if (rest == "g" || rest == "gib") mul = 1024.0 * 1024.0 * 1024.0;
  else if (rest == "t" || rest == "tib") mul = 1024.0 * 1024.0 * 1024.0 * 1024.0;
  else throw UsageError("invalid byte size '" + in + "' (examples: 512MB, 12GB, 4GiB)");
  return toU64(v * mul, in);
}

}  // namespace gpux
