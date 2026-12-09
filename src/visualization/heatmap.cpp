#include "visualization/heatmap.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <map>

#include "core/format.hpp"
#include "gpux/platform.hpp"
#include "gpux/stats.hpp"
#include "visualization/terminal.hpp"

namespace gpux {
namespace viz {

namespace {
struct RGB { int r, g, b; };
const RGB kGreens[5] = {{45, 51, 59}, {14, 68, 41}, {0, 109, 50}, {38, 166, 65}, {57, 211, 83}};

std::string cell(int level, const RGB* palette) {
  const auto& s = term::settings();
  static const char* uni[5] = {"\xC2\xB7", "\xE2\x96\x91", "\xE2\x96\x92", "\xE2\x96\x93", "\xE2\x96\x88"};
  static const char* asc[5] = {".", "-", "+", "*", "#"};
  level = std::clamp(level, 0, 4);
  if (s.color) {
    const RGB c = palette[level];
    return term::rgb(c.r, c.g, c.b, s.unicode ? "\xE2\x96\xA0" : "#");
  }
  return s.unicode ? uni[level] : asc[level];
}

std::time_t localNoon(std::time_t t) {
  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  tm.tm_hour = 12; tm.tm_min = 0; tm.tm_sec = 0; tm.tm_isdst = -1;
  return std::mktime(&tm);
}
std::tm toLocal(std::time_t t) {
  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  return tm;
}
}  // namespace

std::string activityCalendar(const std::vector<long long>& times, int days, int maxWidth, const std::string& unit) {
  days = std::clamp(days, 7, 371);
  std::map<std::string, int> perDay;
  for (long long t : times) ++perDay[localDate(t)];

  const std::time_t today = localNoon(std::time(nullptr));
  std::time_t start = today - static_cast<std::time_t>(days - 1) * 86400;
  start -= static_cast<std::time_t>(toLocal(start).tm_wday) * 86400;  // align to Sunday
  int totalDays = static_cast<int>(std::lround(std::difftime(today, start) / 86400.0)) + 1;
  int weeks = (totalDays + 6) / 7;
  const int maxWeeks = std::max(4, (maxWidth - 6) / 2);
  bool truncated = false;
  if (weeks > maxWeeks) {
    start += static_cast<std::time_t>(weeks - maxWeeks) * 7 * 86400;
    weeks = maxWeeks;
    truncated = true;
  }

  // Grid + levels
  std::vector<std::vector<int>> counts(7, std::vector<int>(static_cast<size_t>(weeks), -1));
  std::vector<double> nonzero;
  int totalEvents = 0, activeDays = 0, maxDay = 0;
  std::vector<int> monthOfWeek(static_cast<size_t>(weeks), -1);
  for (int w = 0; w < weeks; ++w) {
    for (int d = 0; d < 7; ++d) {
      const std::time_t t = start + static_cast<std::time_t>(w * 7 + d) * 86400;
      if (t > today + 3600) continue;
      const std::tm tm = toLocal(t);
      if (d == 0) monthOfWeek[static_cast<size_t>(w)] = tm.tm_mon;
      auto it = perDay.find(localDate(static_cast<long long>(t)));
      const int c = it == perDay.end() ? 0 : it->second;
      counts[static_cast<size_t>(d)][static_cast<size_t>(w)] = c;
      if (c > 0) { nonzero.push_back(c); totalEvents += c; ++activeDays; maxDay = std::max(maxDay, c); }
    }
  }
  std::sort(nonzero.begin(), nonzero.end());
  const double q1 = percentile(nonzero, 25), q2 = percentile(nonzero, 50), q3 = percentile(nonzero, 75);
  auto level = [&](int c) {
    if (c <= 0) return 0;
    if (c <= q1) return 1;
    if (c <= q2) return 2;
    if (c <= q3) return 3;
    return 4;
  };

  static const char* months[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
  std::string out = "      ";
  int col = 0;
  for (int w = 0; w < weeks; ++w) {
    const int m = monthOfWeek[static_cast<size_t>(w)];
    if (m >= 0 && (w == 0 || m != monthOfWeek[static_cast<size_t>(w - 1)]) && col <= 2 * w) {
      std::string lbl = months[m];
      out += std::string(static_cast<size_t>(2 * w - col), ' ') + term::dim(lbl);
      col = 2 * w + 3;
    }
  }
  out += "\n";
  static const char* dayNames[7] = {"", "Mon", "", "Wed", "", "Fri", ""};
  for (int d = 0; d < 7; ++d) {
    out += term::dim(term::padRight(dayNames[d], 4)) + "  ";
    for (int w = 0; w < weeks; ++w) {
      const int c = counts[static_cast<size_t>(d)][static_cast<size_t>(w)];
      out += c < 0 ? "  " : cell(level(c), kGreens) + " ";
    }
    out += "\n";
  }
  out += "\n      " + term::dim("Less ");
  for (int l = 0; l < 5; ++l) out += cell(l, kGreens) + " ";
  out += term::dim("More") + "\n\n";
  out += "  " + term::bold(std::to_string(totalEvents)) + " " + unit + " on " + term::bold(std::to_string(activeDays)) +
         " active day(s) in the last " + std::to_string(days) + " days" +
         (maxDay ? " (busiest day: " + std::to_string(maxDay) + ")" : "") + "\n";
  if (truncated) out += term::dim("  (terminal too narrow - showing the most recent " + std::to_string(weeks) + " weeks)") + "\n";
  return out;
}

std::string sampleGrid(const std::vector<double>& values, const std::vector<std::string>& rowLabels, int perRow,
                       Scale scale) {
  static const RGB temp[5] = {{56, 139, 253}, {63, 185, 80}, {210, 153, 34}, {219, 109, 40}, {248, 81, 73}};
  const RGB* pal = scale == Scale::Utilization ? kGreens : temp;
  auto levelOf = [&](double v) {
    if (!std::isfinite(v)) return -1;
    if (scale == Scale::Utilization) return v <= 0 ? 0 : std::clamp(1 + static_cast<int>(v / 25.0), 1, 4);
    if (v < 50) return 0;
    if (v < 65) return 1;
    if (v < 75) return 2;
    if (v < 85) return 3;
    return 4;  // >= 85 C: warning colour (hardware protections remain in control)
  };
  std::string out;
  perRow = std::max(perRow, 1);
  for (size_t i = 0, row = 0; i < values.size(); i += static_cast<size_t>(perRow), ++row) {
    out += term::dim(term::padRight(row < rowLabels.size() ? rowLabels[row] : "", 10)) + " ";
    for (size_t k = i; k < std::min(values.size(), i + static_cast<size_t>(perRow)); ++k) {
      const int l = levelOf(values[k]);
      out += l < 0 ? "  " : cell(l, pal) + " ";
    }
    out += "\n";
  }
  out += "\n" + std::string(11, ' ');
  if (scale == Scale::Utilization) {
    const char* lbl[5] = {"0%", "1-25%", "26-50%", "51-75%", "76-100%"};
    for (int l = 0; l < 5; ++l) out += cell(l, pal) + " " + term::dim(lbl[l]) + "  ";
  } else {
    const char* lbl[5] = {"<50C", "50-64C", "65-74C", "75-84C", ">=85C"};
    for (int l = 0; l < 5; ++l) out += cell(l, pal) + " " + term::dim(lbl[l]) + "  ";
  }
  return out + "\n";
}

std::string speedupMatrix(const std::vector<std::string>& rows, const std::vector<std::string>& cols,
                          const std::vector<std::vector<std::optional<double>>>& cells) {
  size_t lw = 6;
  for (const auto& r : rows) lw = std::max(lw, r.size());
  const size_t cw = 9;
  std::string out = std::string(lw + 2, ' ');
  for (const auto& c : cols) out += term::bold(term::padLeft(c, cw));
  out += "\n";
  for (size_t r = 0; r < rows.size(); ++r) {
    out += term::padRight(rows[r], lw + 2);
    for (size_t c = 0; c < cols.size(); ++c) {
      const auto& v = (r < cells.size() && c < cells[r].size()) ? cells[r][c] : std::nullopt;
      if (!v) { out += term::dim(term::padLeft("-", cw)); continue; }
      const std::string txt = term::padLeft(fmtFixed(*v, 2) + "x", cw - 1) + " ";
      const double lg = std::log2(std::max(*v, 1e-3));
      if (*v > 1.05) {
        const double k = std::min(1.0, lg / 3.0);
        out += term::rgb(static_cast<int>(60 - 20 * k), static_cast<int>(140 + 90 * k), static_cast<int>(70 + 10 * k), txt);
      } else if (*v < 0.95) {
        const double k = std::min(1.0, -lg / 2.0);
        out += term::rgb(static_cast<int>(180 + 70 * k), static_cast<int>(90 - 30 * k), 70, txt);
      } else {
        out += term::dim(txt);
      }
    }
    out += "\n";
  }
  out += "\n" + term::green("> 1.05x faster") + "   " + term::dim("0.95-1.05x unchanged") + "   " +
         term::red("< 0.95x regression") + term::dim("   (speedup vs. the naive baseline kernel)") + "\n";
  return out;
}

}  // namespace viz
}  // namespace gpux
