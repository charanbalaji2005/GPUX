#pragma once
// Terminal rendering: ANSI colour (truecolor / 256 / none), Unicode with ASCII
// fallback, tables, bars, sparklines, raw keyboard input and Ctrl+C handling.
#include <string>
#include <vector>

namespace gpux {
namespace term {

struct Settings {
  bool color = true;
  bool unicode = true;
  bool truecolor = false;
  bool interactive = true;  ///< stdout is a terminal
};

/// Configure console (Windows VT + UTF-8), honour NO_COLOR / GPUX_ASCII / flags.
void init(bool noColor, bool ascii);
const Settings& settings();
int width();  ///< terminal columns (COLUMNS / console query / 100)

std::string rgb(int r, int g, int b, const std::string& s);  ///< foreground colour
std::string bgRgb(int r, int g, int b, const std::string& s);
std::string bold(const std::string& s);
std::string dim(const std::string& s);
std::string green(const std::string& s);
std::string red(const std::string& s);
std::string yellow(const std::string& s);
std::string cyan(const std::string& s);
std::string accent(const std::string& s);  ///< NVIDIA-style green
std::string ok(bool pass);                 ///< coloured PASS / FAIL
std::string signedChange(double fraction, bool lowerIsBetter, int decimals = 1);

size_t displayWidth(const std::string& s);
std::string padRight(const std::string& s, size_t w);
std::string padLeft(const std::string& s, size_t w);

// Glyphs (Unicode or ASCII depending on settings)
const char* hline();
const char* vline();
const char* dot();
const char* blockFull();

std::string bar(double fraction, int width);  ///< smooth progress bar
std::string coloredBar(double fraction, int width, int warnAt = 75, int critAt = 90);
std::string sparkline(const std::vector<double>& v, double lo, double hi);
std::string heading(const std::string& title);  ///< section title with rule
std::string banner(const std::string& subtitle);

class Table {
 public:
  enum Align { Left, Right };
  void headers(std::vector<std::string> h, std::vector<Align> a = {});
  void row(std::vector<std::string> r);
  void separator();
  std::string render() const;
  bool empty() const { return rows_.empty(); }

 private:
  std::vector<std::string> head_;
  std::vector<Align> align_;
  std::vector<std::vector<std::string>> rows_;  // empty row = separator
};

std::string clearScreen();
std::string hideCursor();
std::string showCursor();

/// Non-blocking single-key input while alive (raw mode on POSIX).
class RawKeyboard {
 public:
  RawKeyboard();
  ~RawKeyboard();
  int poll();  ///< key code or -1
 private:
  bool active_ = false;
};

void installInterruptHandler();
bool interrupted();
void clearInterrupted();

}  // namespace term
}  // namespace gpux
