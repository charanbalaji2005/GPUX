#pragma once
// Minimal dependency-free test harness (keeps the build self-contained).
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace t {
struct Case { std::string name; std::function<void()> fn; };
inline std::vector<Case>& cases() { static std::vector<Case> c; return c; }
inline int& failures() { static int f = 0; return f; }
struct Reg { Reg(const char* n, std::function<void()> f) { cases().push_back({n, std::move(f)}); } };

inline int runAll(const char* suite) {
  int failedCases = 0;
  for (auto& c : cases()) {
    const int before = failures();
    try {
      c.fn();
    } catch (const std::exception& e) {
      ++failures();
      std::cerr << "  exception: " << e.what() << "\n";
    }
    const bool ok = failures() == before;
    if (!ok) ++failedCases;
    std::cout << (ok ? "[ PASS ] " : "[ FAIL ] ") << c.name << std::endl;
  }
  std::cout << suite << ": " << cases().size() - failedCases << "/" << cases().size() << " test cases passed" << std::endl;
  return failedCases ? 1 : 0;
}
}  // namespace t

#define TEST_CAT2(a, b) a##b
#define TEST_CAT(a, b) TEST_CAT2(a, b)
#define TEST(name) \
  static void name(); \
  static t::Reg TEST_CAT(reg_, name)(#name, name); \
  static void name()
#define CHECK(cond) \
  do { if (!(cond)) { ++t::failures(); std::cerr << "  " << __FILE__ << ":" << __LINE__ << " CHECK(" #cond ") failed\n"; } } while (0)
#define CHECK_EQ(a, b) \
  do { auto va_ = (a); auto vb_ = (b); if (!(va_ == vb_)) { ++t::failures(); \
    std::cerr << "  " << __FILE__ << ":" << __LINE__ << " CHECK_EQ(" #a ", " #b ") failed: " << va_ << " vs " << vb_ << "\n"; } } while (0)
#define CHECK_NEAR(a, b, tol) \
  do { double va_ = (a), vb_ = (b); if (!(std::fabs(va_ - vb_) <= (tol))) { ++t::failures(); \
    std::cerr << "  " << __FILE__ << ":" << __LINE__ << " CHECK_NEAR failed: " << va_ << " vs " << vb_ << "\n"; } } while (0)
#define CHECK_THROWS(expr, Type) \
  do { bool thrown_ = false; try { (void)(expr); } catch (const Type&) { thrown_ = true; } catch (...) {} \
    if (!thrown_) { ++t::failures(); std::cerr << "  " << __FILE__ << ":" << __LINE__ << " expected " #Type " from " #expr "\n"; } } while (0)
