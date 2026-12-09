#include "gpux/platform.hpp"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>

#include "gpux/error.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace gpux {

namespace {
std::string envOr(const char* name, const std::string& def) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : def;
}
bool toTm(long long t, bool local, std::tm& out) {
  std::time_t tt = static_cast<std::time_t>(t);
#ifdef _WIN32
  return (local ? localtime_s(&out, &tt) : gmtime_s(&out, &tt)) == 0;
#else
  return (local ? localtime_r(&tt, &out) : gmtime_r(&tt, &out)) != nullptr;
#endif
}
}  // namespace

std::string dataDirectory() {
  fs::path dir;
  std::string override_ = envOr("GPUX_HOME", "");
  if (!override_.empty()) {
    dir = override_;
  } else {
#ifdef _WIN32
    std::string base = envOr("LOCALAPPDATA", envOr("APPDATA", "."));
    dir = fs::path(base) / "gpux";
#else
    std::string xdg = envOr("XDG_DATA_HOME", "");
    if (!xdg.empty()) dir = fs::path(xdg) / "gpux";
    else dir = fs::path(envOr("HOME", ".")) / ".local" / "share" / "gpux";
#endif
  }
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) throw Error("cannot create data directory " + dir.string() + ": " + ec.message());
  return dir.string();
}

std::string dataFile(const std::string& name) { return (fs::path(dataDirectory()) / name).string(); }

long long unixTimeNow() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

std::string isoTime(long long t, bool local) {
  std::tm tm{};
  if (!toTm(t, local, tm)) return "?";
  char buf[40];
  std::strftime(buf, sizeof buf, local ? "%Y-%m-%d %H:%M:%S" : "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buf;
}

std::string localDate(long long t) {
  std::tm tm{};
  if (!toTm(t, true, tm)) return "?";
  char buf[16];
  std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
  return buf;
}

std::string hostName() {
#ifdef _WIN32
  char buf[256];
  DWORD n = sizeof buf;
  return GetComputerNameA(buf, &n) ? std::string(buf, n) : "unknown";
#else
  char buf[256] = {0};
  return gethostname(buf, sizeof buf - 1) == 0 ? std::string(buf) : "unknown";
#endif
}

std::string osDescription() {
#ifdef _WIN32
  return "Windows";
#else
  struct utsname u {};
  if (uname(&u) == 0) return std::string(u.sysname) + " " + u.release + " " + u.machine;
  return "Linux";
#endif
}

unsigned long long hostMemoryBytes() {
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof st;
  return GlobalMemoryStatusEx(&st) ? st.ullTotalPhys : 0ULL;
#else
  long pages = sysconf(_SC_PHYS_PAGES);
  long page = sysconf(_SC_PAGE_SIZE);
  return (pages > 0 && page > 0) ? static_cast<unsigned long long>(pages) * static_cast<unsigned long long>(page) : 0ULL;
#endif
}

}  // namespace gpux
