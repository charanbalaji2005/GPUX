#pragma once
#include <optional>
#include <string>
#include <vector>

namespace gpux {
namespace viz {

/// GitHub contribution-style calendar: one cell per day, 7 rows (Sun..Sat),
/// five intensity levels from the quartiles of non-zero daily counts.
std::string activityCalendar(const std::vector<long long>& eventUnixTimes, int days, int maxWidth,
                             const std::string& unitName);

enum class Scale { Utilization, Temperature };
/// Grid of samples (row-major, `perRow` cells per row) on a fixed documented scale.
std::string sampleGrid(const std::vector<double>& values, const std::vector<std::string>& rowLabels, int perRow,
                       Scale scale);

/// Speedup matrix: rows = configurations, columns = sizes; cells = baseline/config.
std::string speedupMatrix(const std::vector<std::string>& rows, const std::vector<std::string>& cols,
                          const std::vector<std::vector<std::optional<double>>>& cells);

}  // namespace viz
}  // namespace gpux
