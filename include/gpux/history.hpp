#pragma once
#include <string>
#include <vector>

#include "gpux/json.hpp"

namespace gpux {

/// Append-only experiment log (JSON Lines). Each line is one experiment record
/// with at least: id, type, time (unix seconds), kernel, size, gpu, uuid.
class History {
 public:
  explicit History(std::string path);
  /// Adds id/time if missing, appends one line. Returns the record id.
  std::string append(Json record) const;
  /// All well-formed records (malformed lines are skipped), oldest first.
  std::vector<Json> load() const;
  size_t clear() const;
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

}  // namespace gpux
