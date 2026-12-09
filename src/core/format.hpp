#pragma once
// Internal formatting and parsing helpers.
#include <cstdint>
#include <string>
#include <vector>

namespace gpux {

std::string fmtFixed(double v, int decimals);
std::string fmtTimeMs(double ms);         ///< auto unit: ns/us/ms/s
std::string fmtBytes(double bytes);       ///< binary units: KiB, MiB, GiB
std::string fmtRate(double v, const std::string& unit);  ///< 1234.5 GFLOP/s style
std::string fmtPercent(double fraction, int decimals = 1, bool sign = false);
std::string fmtCount(double v);
std::string fmtSize(double v);           ///< exact problem size: 2048, 64K, 32M (binary, only if exact)           ///< 16.8M, 4.2K
std::string toLower(std::string s);
std::string trim(const std::string& s);
std::vector<std::string> split(const std::string& s, char sep);

/// "4096", "16M" (binary: 16*2^20), "2^24", "64K" -> element count. Throws UsageError.
uint64_t parseCount(const std::string& s);
/// "12GB" (1e9), "12GiB" (2^30), "512MB", "1.5G" (2^30) -> bytes. Throws UsageError.
uint64_t parseBytes(const std::string& s);

}  // namespace gpux
