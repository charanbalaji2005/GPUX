// CPU-only unit tests: run in CI without a GPU.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>

#include "cli/args.hpp"
#include "core/format.hpp"
#include "gpux/cache.hpp"
#include "gpux/error.hpp"
#include "gpux/history.hpp"
#include "gpux/json.hpp"
#include "gpux/memory.hpp"
#include "gpux/stats.hpp"
#include "gpux/version.hpp"
#include "gpux/workload.hpp"
#include "test_framework.hpp"

using namespace gpux;
namespace fs = std::filesystem;

static std::string tempPath(const std::string& name) {
  auto p = fs::temp_directory_path() / ("gpux-test-" + std::to_string(std::rand()) + "-" + name);
  fs::remove(p);
  return p.string();
}

TEST(parse_count) {
  CHECK_EQ(parseCount("4096"), 4096ull);
  CHECK_EQ(parseCount("16M"), 16ull << 20);
  CHECK_EQ(parseCount("64k"), 64ull << 10);
  CHECK_EQ(parseCount("2^24"), 1ull << 24);
  CHECK_EQ(parseCount(" 1G "), 1ull << 30);
  CHECK_THROWS(parseCount("abc"), UsageError);
  CHECK_THROWS(parseCount("12Q"), UsageError);
  CHECK_THROWS(parseCount("-5"), UsageError);
  CHECK_THROWS(parseCount(""), UsageError);
}

TEST(parse_bytes) {
  CHECK_EQ(parseBytes("12GB"), 12000000000ull);
  CHECK_EQ(parseBytes("4GiB"), 4ull << 30);
  CHECK_EQ(parseBytes("512MB"), 512000000ull);
  CHECK_EQ(parseBytes("1.5G"), 3ull << 29);
  CHECK_EQ(parseBytes("100"), 100ull);
  CHECK_THROWS(parseBytes("12XB"), UsageError);
}

TEST(format_helpers) {
  CHECK_EQ(fmtSize(2048), std::string("2048"));
  CHECK_EQ(fmtSize(double(1ull << 25)), std::string("32M"));
  CHECK_EQ(fmtSize(65536), std::string("64K"));
  CHECK_EQ(fmtSize(1000), std::string("1000"));
  CHECK_EQ(fmtBytes(1024.0 * 1024.0), std::string("1.00 MiB"));
  CHECK_EQ(fmtTimeMs(0.5), std::string("500.0 us"));
  CHECK_EQ(fmtTimeMs(12.345), std::string("12.35 ms"));
  CHECK_EQ(split("a, b,,c", ',').size(), size_t(3));
  CHECK_EQ(toLower("MatMul"), std::string("matmul"));
}

TEST(json_roundtrip) {
  Json j = Json::object();
  j["name"] = "GPU \"x\"\n";
  j["n"] = 42;
  j["pi"] = 3.25;
  j["ok"] = true;
  j["nothing"] = nullptr;
  Json arr = Json::array();
  arr.push(1);
  arr.push("two");
  j["arr"] = arr;
  const Json back = Json::parse(j.dump());
  CHECK_EQ(back.at("name").asString(), std::string("GPU \"x\"\n"));
  CHECK_EQ(back.at("n").asNumber(), 42.0);
  CHECK_EQ(back.at("pi").asNumber(), 3.25);
  CHECK(back.at("ok").asBool());
  CHECK(back.at("nothing").isNull());
  CHECK_EQ(back.at("arr").size(), size_t(2));
  CHECK_EQ(back.at("arr").items()[1].asString(), std::string("two"));
  CHECK(back.at("missing").isNull());
  CHECK_EQ(Json::parse("\"\\u00e9\\ud83d\\ude00\"").asString(), std::string("\xC3\xA9\xF0\x9F\x98\x80"));
  CHECK_EQ(Json::parse(j.dump(2)).dump(), j.dump());
}

TEST(json_rejects_malformed) {
  CHECK_THROWS(Json::parse("{"), Error);
  CHECK_THROWS(Json::parse("{\"a\":}"), Error);
  CHECK_THROWS(Json::parse("[1,2"), Error);
  CHECK_THROWS(Json::parse("tru"), Error);
  CHECK_THROWS(Json::parse("{} x"), Error);
  CHECK_THROWS(Json::parse("\"bad \\q\""), Error);
}

TEST(json_copy_on_write) {
  Json a = Json::object();
  a["x"] = 1;
  Json b = a;
  b["x"] = 2;
  CHECK_EQ(a.at("x").asNumber(), 1.0);
  CHECK_EQ(b.at("x").asNumber(), 2.0);
}

TEST(statistics) {
  Summary s = summarize({5, 1, 4, 2, 3});
  CHECK_EQ(s.n, size_t(5));
  CHECK_EQ(s.median, 3.0);
  CHECK_EQ(s.mean, 3.0);
  CHECK_EQ(s.min, 1.0);
  CHECK_EQ(s.max, 5.0);
  CHECK_NEAR(s.stddev, std::sqrt(2.5), 1e-12);
  CHECK_NEAR(s.ci95, 2.776 * std::sqrt(2.5) / std::sqrt(5.0), 1e-9);
  CHECK_NEAR(percentile({1, 2, 3, 4}, 50), 2.5, 1e-12);
  CHECK_EQ(summarize({}).n, size_t(0));
  CHECK_EQ(summarize({7}).median, 7.0);
  CHECK_NEAR(studentT975(1000), 1.96, 1e-9);
}

TEST(rng_is_deterministic) {
  Rng a(123), b(123), c(124);
  for (int i = 0; i < 100; ++i) {
    const uint64_t x = a.next();
    CHECK_EQ(x, b.next());
    (void)c.next();
  }
  Rng d(7);
  for (int i = 0; i < 10000; ++i) {
    float f = d.uniform(-1.0f, 1.0f);
    CHECK(f >= -1.0f && f < 1.0f);
    CHECK(d.below(10) < 10u);
  }
  CHECK(Rng(1).next() != Rng(2).next());
}

TEST(launch_config_roundtrip) {
  LaunchConfig c{"tiled", 256, 16};
  CHECK_EQ(c.str(), std::string("tiled:256:16"));
  CHECK(LaunchConfig::parse("tiled:256:16") == c);
  CHECK(LaunchConfig::parse("tiled,256,16") == c);
  CHECK_EQ(LaunchConfig::parse("naive").variant, std::string("naive"));
  CHECK_THROWS(LaunchConfig::parse("tiled:abc:1"), UsageError);
  CHECK_THROWS(LaunchConfig::parse("a:1:2:3"), UsageError);
}

TEST(workload_registry) {
  std::set<std::string> names;
  for (const auto& n : workloadNames()) {
    auto w = makeWorkload(n);
    CHECK_EQ(w->name(), n);
    names.insert(n);
    auto cands = w->candidates();
    CHECK(!cands.empty());
    CHECK(std::find(cands.begin(), cands.end(), w->baseline()) != cands.end());
    CHECK(std::find(cands.begin(), cands.end(), w->handTuned()) != cands.end());
    std::set<std::string> uniq;
    for (const auto& c : cands) uniq.insert(c.str());
    CHECK_EQ(uniq.size(), cands.size());
    CHECK(w->defaultSize() >= w->minSize() && w->defaultSize() <= w->maxSize());
    CHECK(w->deviceBytesRequired(w->defaultSize()) > 0);
  }
  CHECK_EQ(names.size(), workloadNames().size());  // names are unique
  CHECK(names.size() >= size_t(6));
  CHECK_EQ(makeWorkload("gemm")->name(), std::string("matmul"));
  CHECK_THROWS(makeWorkload("nope"), UsageError);
}

TEST(pool_size_classes) {
  CHECK_EQ(DevicePool::sizeClass(1), size_t(512));
  CHECK_EQ(DevicePool::sizeClass(513), size_t(1024));
  CHECK_EQ(DevicePool::sizeClass(1 << 20), size_t(1) << 20);
  CHECK_EQ(DevicePool::sizeClass((1 << 20) + 1), size_t(2) << 20);
  CHECK_EQ(DevicePool::sizeClass(5u << 20), size_t(6) << 20);
  for (size_t b : {size_t(1), size_t(1000), size_t(123456), size_t(7777777)}) CHECK(DevicePool::sizeClass(b) >= b);
}

TEST(cli_argument_parsing) {
  using cli::OptionSpec;
  std::vector<OptionSpec> opts = {{"kernel", true, "K", ""}, {"size", true, "N", ""}, {"all", false, "", ""}};
  auto a = cli::parse({"--kernel", "matmul", "--size=2048", "--all", "pos"}, "benchmark", opts);
  CHECK_EQ(a.get("kernel"), std::string("matmul"));
  CHECK_EQ(a.getCount("size", 0), 2048ull);
  CHECK(a.has("all"));
  CHECK_EQ(a.positional.size(), size_t(1));
  CHECK_THROWS(cli::parse({"--kernal", "x"}, "benchmark", opts), UsageError);
  CHECK_THROWS(cli::parse({"--kernel"}, "benchmark", opts), UsageError);
  CHECK_THROWS(cli::parse({"--all=1"}, "benchmark", opts), UsageError);
  auto b = cli::parse({"--size", "abc"}, "benchmark", opts);
  CHECK_THROWS(b.getInt("size", 0, 0, 10), UsageError);
  auto c = cli::parse({"--size", "50"}, "benchmark", opts);
  CHECK_THROWS(c.getInt("size", 0, 0, 10), UsageError);
  CHECK_EQ(cli::suggest("kernal", {"kernel", "size", "all"}), std::string("kernel"));
  CHECK_EQ(cli::suggest("zzzzzz", {"kernel"}), std::string(""));
}

TEST(tuning_cache_persistence) {
  const std::string path = tempPath("cache.json");
  {
    TuningCache c(path);
    CacheEntry e;
    e.gpuUuid = "GPU-1"; e.gpuName = "Test"; e.kernel = "matmul"; e.objective = "performance"; e.driver = "550.1";
    e.size = 2048; e.config = {"tiled", 256, 16}; e.bestMs = 1.5; e.baselineMs = 4.5;
    c.store(e);
    e.config = {"regtile", 256, 64};  // same key: replaces
    c.store(e);
    CHECK_EQ(c.entries().size(), size_t(1));
  }
  TuningCache c(path);
  auto hit = c.lookup("GPU-1", "matmul", 2048, "performance", "550.1");
  CHECK(hit.has_value());
  if (hit) CHECK_EQ(hit->config.str(), std::string("regtile:256:64"));
  CHECK(c.lookup("GPU-1", "matmul", 2100, "performance", "550.1").has_value());   // same size bucket
  CHECK(!c.lookup("GPU-1", "matmul", 4096, "performance", "550.1").has_value());  // other bucket
  CHECK(!c.lookup("GPU-1", "matmul", 2048, "performance", "560.0").has_value());  // driver changed
  CHECK(!c.lookup("GPU-2", "matmul", 2048, "performance", "550.1").has_value());
  CHECK(!c.lookup("GPU-1", "matmul", 2048, "energy", "550.1").has_value());
  CHECK_EQ(c.clear(), size_t(1));
  CHECK(!fs::exists(path));
  { std::ofstream(path) << "{corrupt"; }
  TuningCache corrupt(path);  // must not throw
  CHECK(corrupt.entries().empty());
  fs::remove(path);
}

TEST(history_jsonl) {
  const std::string path = tempPath("history.jsonl");
  History h(path);
  Json r = Json::object();
  r["type"] = "benchmark";
  r["kernel"] = "matmul";
  const std::string id = h.append(r);
  CHECK(!id.empty());
  h.append(r);
  { std::ofstream(path, std::ios::app) << "{truncated\n"; }
  auto recs = h.load();
  CHECK_EQ(recs.size(), size_t(2));
  CHECK(recs[0].contains("time"));
  CHECK(recs[0].at("id").asString() != recs[1].at("id").asString());
  CHECK_EQ(h.clear(), size_t(2));
}

TEST(version_is_set) {
  CHECK(std::string(kVersion).size() >= 5);
  CHECK(kVersionMajor >= 0);
}

int main() { return t::runAll("gpux_unit_tests"); }
