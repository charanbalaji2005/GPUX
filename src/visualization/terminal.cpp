#include "visualization/terminal.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/format.hpp"

#ifdef _WIN32
#include <conio.h>
#include <io.h>
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace gpux {
namespace term {

namespace {
Settings g;
volatile std::sig_atomic_t gInterrupted = 0;
void onSigint(int) { gInterrupted = 1; }
bool envSet(const char* n) {
  const char* v = std::getenv(n);
  return v && *v;
}
}  // namespace

void init(bool noColor, bool ascii) {
#ifdef _WIN32
  g.interactive = _isatty(_fileno(stdout)) != 0;
  SetConsoleOutputCP(CP_UTF8);
  HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
  DWORD mode = 0;
  bool vt = false;
  if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode))
    vt = SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
  g.truecolor = envSet("WT_SESSION") || envSet("COLORTERM");
  g.color = g.interactive && vt;
#else
  g.interactive = isatty(fileno(stdout)) != 0;
  const char* ct = std::getenv("COLORTERM");
  g.truecolor = ct && (std::strstr(ct, "truecolor") || std::strstr(ct, "24bit"));
  const char* t = std::getenv("TERM");
  g.color = g.interactive && !(t && std::strcmp(t, "dumb") == 0);
#endif
  if (envSet("FORCE_COLOR")) g.color = true;
  if (noColor || envSet("NO_COLOR")) g.color = false;
  g.unicode = !(ascii || envSet("GPUX_ASCII"));
}

const Settings& settings() { return g; }

int width() {
  if (const char* c = std::getenv("COLUMNS")) {
    int v = std::atoi(c);
    if (v >= 40) return v;
  }
#ifdef _WIN32
  CONSOLE_SCREEN_BUFFER_INFO info;
  if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info))
    return std::max(40, static_cast<int>(info.srWindow.Right - info.srWindow.Left + 1));
#else
  struct winsize ws {};
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 40) return ws.ws_col;
#endif
  return 100;
}

namespace {
int to256(int r, int gg, int b) {
  auto q = [](int v) { return v < 48 ? 0 : (v < 115 ? 1 : (v - 35) / 40); };
  return 16 + 36 * q(r) + 6 * q(gg) + q(b);
}
std::string wrap(const std::string& code, const std::string& s) {
  if (!g.color) return s;
  return "\x1b[" + code + "m" + s + "\x1b[0m";
}
}  // namespace

std::string rgb(int r, int gg, int b, const std::string& s) {
  if (!g.color) return s;
  if (g.truecolor) return wrap("38;2;" + std::to_string(r) + ";" + std::to_string(gg) + ";" + std::to_string(b), s);
  return wrap("38;5;" + std::to_string(to256(r, gg, b)), s);
}
std::string bgRgb(int r, int gg, int b, const std::string& s) {
  if (!g.color) return s;
  if (g.truecolor) return wrap("48;2;" + std::to_string(r) + ";" + std::to_string(gg) + ";" + std::to_string(b), s);
  return wrap("48;5;" + std::to_string(to256(r, gg, b)), s);
}
std::string bold(const std::string& s) { return wrap("1", s); }
std::string dim(const std::string& s) { return wrap("2", s); }
std::string green(const std::string& s) { return rgb(63, 185, 80, s); }
std::string red(const std::string& s) { return rgb(248, 81, 73, s); }
std::string yellow(const std::string& s) { return rgb(210, 153, 34, s); }
std::string cyan(const std::string& s) { return rgb(88, 166, 255, s); }
std::string accent(const std::string& s) { return rgb(118, 185, 0, s); }
std::string ok(bool pass) { return pass ? green("PASS") : red("FAIL"); }

std::string signedChange(double f, bool lowerIsBetter, int decimals) {
  std::string s = fmtPercent(f, decimals, true);
  if (std::fabs(f) < 0.005) return dim(s);
  const bool good = lowerIsBetter ? f < 0 : f > 0;
  return good ? green(s) : red(s);
}

size_t displayWidth(const std::string& s) {
  size_t w = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == 0x1b && i + 1 < s.size() && s[i + 1] == '[') {
      i += 2;
      while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7e)) ++i;
      continue;
    }
    if ((c & 0xC0) != 0x80) ++w;  // count UTF-8 lead bytes only
  }
  return w;
}
std::string padRight(const std::string& s, size_t w) {
  size_t d = displayWidth(s);
  return d >= w ? s : s + std::string(w - d, ' ');
}
std::string padLeft(const std::string& s, size_t w) {
  size_t d = displayWidth(s);
  return d >= w ? s : std::string(w - d, ' ') + s;
}

const char* hline() { return g.unicode ? "\xE2\x94\x80" : "-"; }
const char* vline() { return g.unicode ? "\xE2\x94\x82" : "|"; }
const char* dot() { return g.unicode ? "\xE2\x97\x8F" : "*"; }
const char* blockFull() { return g.unicode ? "\xE2\x96\x88" : "#"; }

std::string bar(double f, int w) {
  f = std::clamp(std::isfinite(f) ? f : 0.0, 0.0, 1.0);
  std::string out;
  if (!g.unicode) {
    int fill = static_cast<int>(std::lround(f * w));
    return "[" + std::string(static_cast<size_t>(fill), '#') + std::string(static_cast<size_t>(w - fill), '.') + "]";
  }
  static const char* parts[] = {"", "\xE2\x96\x8F", "\xE2\x96\x8E", "\xE2\x96\x8D", "\xE2\x96\x8C",
                                "\xE2\x96\x8B", "\xE2\x96\x8A", "\xE2\x96\x89"};
  const double cells = f * w;
  int full = static_cast<int>(cells);
  int eighth = static_cast<int>((cells - full) * 8);
  for (int i = 0; i < full; ++i) out += "\xE2\x96\x88";
  int used = full;
  if (full < w && eighth > 0) { out += parts[eighth]; ++used; }
  std::string rest;
  for (int i = used; i < w; ++i) rest += "\xE2\x96\x91";
  return out + dim(rest);
}

std::string coloredBar(double f, int w, int warnAt, int critAt) {
  const double pct = f * 100.0;
  std::string b = bar(f, w);
  if (pct >= critAt) return red(b);
  if (pct >= warnAt) return yellow(b);
  return accent(b);
}

std::string sparkline(const std::vector<double>& v, double lo, double hi) {
  static const char* uni[] = {"\xE2\x96\x81", "\xE2\x96\x82", "\xE2\x96\x83", "\xE2\x96\x84",
                              "\xE2\x96\x85", "\xE2\x96\x86", "\xE2\x96\x87", "\xE2\x96\x88"};
  static const char asc[] = "_.-:=+*#";
  std::string out;
  const double span = hi > lo ? hi - lo : 1.0;
  for (double x : v) {
    int k = std::isfinite(x) ? static_cast<int>(std::lround((x - lo) / span * 7.0)) : 0;
    k = std::clamp(k, 0, 7);
    if (g.unicode) out += uni[k];
    else out += asc[k];
  }
  return out;
}

std::string heading(const std::string& title) {
  const int w = std::min(width(), 100);
  std::string line;
  int rest = w - static_cast<int>(displayWidth(title)) - 3;
  for (int i = 0; i < std::max(rest, 3); ++i) line += hline();
  return "\n" + accent(std::string(hline()) + " ") + bold(title) + " " + dim(line) + "\n";
}

std::string banner(const std::string& subtitle) {
  std::string top = accent(bold("GPUX")) + dim("  Adaptive GPU Performance Extension Framework");
  return top + (subtitle.empty() ? "" : "\n" + dim(subtitle)) + "\n";
}

void Table::headers(std::vector<std::string> h, std::vector<Align> a) {
  head_ = std::move(h);
  align_ = std::move(a);
  align_.resize(head_.size(), Left);
}
void Table::row(std::vector<std::string> r) {
  r.resize(std::max(r.size(), head_.size()));
  rows_.push_back(std::move(r));
}
void Table::separator() { rows_.emplace_back(); }

std::string Table::render() const {
  const size_t cols = head_.size();
  std::vector<size_t> w(cols, 0);
  for (size_t c = 0; c < cols; ++c) w[c] = displayWidth(head_[c]);
  for (const auto& r : rows_)
    for (size_t c = 0; c < cols && c < r.size(); ++c) w[c] = std::max(w[c], displayWidth(r[c]));
  const bool u = g.unicode;
  const char* H = u ? "\xE2\x94\x80" : "-";
  const char* V = u ? "\xE2\x94\x82" : "|";
  auto rule = [&](const char* l, const char* m, const char* r) {
    std::string s = l;
    for (size_t c = 0; c < cols; ++c) {
      for (size_t k = 0; k < w[c] + 2; ++k) s += H;
      s += (c + 1 < cols) ? m : r;
    }
    return dim(s) + "\n";
  };
  auto line = [&](const std::vector<std::string>& r, bool header) {
    std::string s = dim(V);
    for (size_t c = 0; c < cols; ++c) {
      std::string cell = c < r.size() ? r[c] : "";
      cell = (align_[c] == Right) ? padLeft(cell, w[c]) : padRight(cell, w[c]);
      s += " " + (header ? bold(cell) : cell) + " " + dim(V);
    }
    return s + "\n";
  };
  std::string out;
  out += u ? rule("\xE2\x94\x8C", "\xE2\x94\xAC", "\xE2\x94\x90") : rule("+", "+", "+");
  out += line(head_, true);
  out += u ? rule("\xE2\x94\x9C", "\xE2\x94\xBC", "\xE2\x94\xA4") : rule("+", "+", "+");
  for (const auto& r : rows_) {
    if (r.empty()) out += u ? rule("\xE2\x94\x9C", "\xE2\x94\xBC", "\xE2\x94\xA4") : rule("+", "+", "+");
    else out += line(r, false);
  }
  out += u ? rule("\xE2\x94\x94", "\xE2\x94\xB4", "\xE2\x94\x98") : rule("+", "+", "+");
  return out;
}

std::string clearScreen() { return g.interactive ? "\x1b[H\x1b[2J" : "\n"; }
std::string hideCursor() { return g.interactive ? "\x1b[?25l" : ""; }
std::string showCursor() { return g.interactive ? "\x1b[?25h" : ""; }

#ifdef _WIN32
RawKeyboard::RawKeyboard() { active_ = _isatty(_fileno(stdin)) != 0; }
RawKeyboard::~RawKeyboard() = default;
int RawKeyboard::poll() {
  if (!active_ || !_kbhit()) return -1;
  return _getch();
}
#else
namespace {
termios gSaved;
}
RawKeyboard::RawKeyboard() {
  if (!isatty(STDIN_FILENO) || tcgetattr(STDIN_FILENO, &gSaved) != 0) return;
  termios raw = gSaved;
  raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
  raw.c_cc[VMIN] = 0;
  raw.c_cc[VTIME] = 0;
  active_ = tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
}
RawKeyboard::~RawKeyboard() {
  if (active_) tcsetattr(STDIN_FILENO, TCSANOW, &gSaved);
}
int RawKeyboard::poll() {
  if (!active_) return -1;
  unsigned char c = 0;
  return read(STDIN_FILENO, &c, 1) == 1 ? c : -1;
}
#endif

void installInterruptHandler() { std::signal(SIGINT, onSigint); }
bool interrupted() { return gInterrupted != 0; }
void clearInterrupted() { gInterrupted = 0; }

}  // namespace term
}  // namespace gpux
