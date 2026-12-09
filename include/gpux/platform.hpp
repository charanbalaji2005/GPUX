#pragma once
#include <string>

namespace gpux {

/// Per-user data directory: $GPUX_HOME, else %LOCALAPPDATA%\gpux (Windows) or
/// $XDG_DATA_HOME/gpux, ~/.local/share/gpux (Linux). Created on demand.
std::string dataDirectory();
std::string dataFile(const std::string& name);
long long unixTimeNow();
std::string isoTime(long long unixSeconds, bool local = true);
std::string localDate(long long unixSeconds);  ///< YYYY-MM-DD
std::string hostName();
std::string osDescription();
/// Physical host RAM in bytes (0 if unknown).
unsigned long long hostMemoryBytes();

}  // namespace gpux
