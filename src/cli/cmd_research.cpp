#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

#include "cli/app.hpp"
#include "core/format.hpp"
#include "gpux/autotuner.hpp"
#include "gpux/cost_model.hpp"
#include "gpux/error.hpp"
#include "gpux/memory.hpp"
#include "gpux/platform.hpp"
#include "gpux/version.hpp"

namespace fs = std::filesystem;

namespace gpux {
namespace cli {

namespace {

// Three sizes per kernel: default/4, default/2 and the default (clamped to the valid range).
std::vector<size_t> defaultSizes(const std::string& k) {
  auto w = makeWorkload(k);
  std::vector<size_t> out;
  for (size_t div : {size_t{4}, size_t{2}, size_t{1}}) {
    size_t n = std::max(w->minSize(), w->defaultSize() / div);
    n = std::min(n, w->maxSize());
    if (std::find(out.begin(), out.end(), n) == out.end()) out.push_back(n);
  }
  return out;
}

std::string outDir(const Context& ctx) {
  std::string dir = ctx.args.get("out");
  if (dir.empty()) {
    std::string stamp = isoTime(unixTimeNow());
    for (auto& c : stamp) if (c == ' ' || c == ':') c = '-';
    dir = (fs::path("gpux-results") / stamp).string();
  }
  fs::create_directories(dir);
  return dir;
}

int runStudy(Context& ctx, const std::vector<Strategy>& defaults, const std::string& title) {
  const DeviceInfo d = openDevice(ctx);
  std::vector<Strategy> strategies;
  for (const auto& s : ctx.args.getList("strategies")) strategies.push_back(parseStrategy(s));
  if (strategies.empty()) strategies = defaults;
  const int repeats = static_cast<int>(ctx.args.getInt("repeats", 3, 1, 1000));
  const uint64_t seed = static_cast<uint64_t>(ctx.args.getInt("seed", 42, 0, (1LL << 62)));
  const int finalIters = static_cast<int>(ctx.args.getInt("iterations", 30, 3, 100000));
  std::vector<size_t> userSizes;
  for (const auto& s : ctx.args.getList("sizes")) userSizes.push_back(static_cast<size_t>(parseCount(s)));
  const std::string dir = outDir(ctx);

  { std::ofstream env(fs::path(dir) / "environment.json"); env << environmentJson(d).dump(2) << "\n"; }
  std::ofstream csv(fs::path(dir) / "results.csv");
  csv << "kernel,size,repeat,strategy,objective,evaluations,feasible,timed_launches,tuning_s,best_config,best_ms,best_ci95_ms,"
         "baseline_ms,speedup_vs_baseline,oracle_config,oracle_ms,regret_pct,valid,fell_back\n";

  struct Agg { double regret = 0, overhead = 0, evals = 0, speedup = 0; int n = 0; };
  std::map<std::string, Agg> agg;
  std::cout << term::banner(title) << term::dim("  results -> " + dir) << "\n";

  for (const auto& kname : selectedKernels(ctx, {})) {
    auto w = makeWorkload(kname);
    const auto sizes = userSizes.empty() ? defaultSizes(w->name()) : userSizes;
    for (size_t size : sizes) {
      if (size < w->minSize() || size > w->maxSize()) { ctx.warn(w->name() + ": skipping size " + std::to_string(size)); continue; }
      try {
        w->setup(size, seed, d);
      } catch (const Error& e) {
        ctx.warn(std::string("skipping ") + w->name() + " size " + std::to_string(size) + ": " + e.what());
        continue;
      }
      Stream s;
      for (int rep = 0; rep < repeats; ++rep) {
        ctx.info(w->name() + " size " + std::to_string(size) + " repeat " + std::to_string(rep + 1) + "/" + std::to_string(repeats));
        std::map<Strategy, TuneResult> res;
        int adaptiveEvals = 0;
        // Exhaustive first (oracle), then adaptive (defines the random budget), then the rest.
        std::vector<Strategy> order;
        for (Strategy st : {Strategy::Exhaustive, Strategy::Adaptive})
          if (std::find(strategies.begin(), strategies.end(), st) != strategies.end()) order.push_back(st);
        for (Strategy st : strategies) if (std::find(order.begin(), order.end(), st) == order.end()) order.push_back(st);
        for (Strategy st : order) {
          TuneOptions o;
          o.strategy = st;
          o.seed = seed + static_cast<uint64_t>(rep) * 7919ULL;
          o.finalIterations = finalIters;
          if (st == Strategy::Random && adaptiveEvals > 0) o.budget = adaptiveEvals;
          res[st] = autotune(*w, d, o, s);
          if (st == Strategy::Adaptive) adaptiveEvals = res[st].evaluations;
        }
        const bool haveOracle = res.count(Strategy::Exhaustive) > 0;
        const TuneResult* oracle = haveOracle ? &res[Strategy::Exhaustive] : nullptr;
        for (Strategy st : order) {
          const auto& r = res[st];
          const double regret = oracle && oracle->bestResult.ms.median > 0
                                    ? (r.bestResult.ms.median / oracle->bestResult.ms.median - 1.0) * 100.0 : NAN;
          csv << w->name() << "," << size << "," << rep << "," << toString(st) << ",performance," << r.evaluations << ","
              << r.feasibleCandidates << "," << r.timedLaunches << "," << r.tuningSeconds << "," << r.best.str() << ","
              << r.bestResult.ms.median << "," << r.bestResult.ms.ci95 << "," << r.baselineResult.ms.median << "," << r.speedup()
              << "," << (oracle ? oracle->best.str() : "") << "," << (oracle ? std::to_string(oracle->bestResult.ms.median) : "")
              << "," << (std::isfinite(regret) ? std::to_string(regret) : "") << "," << (r.bestResult.validation.ok ? "true" : "false")
              << "," << (r.fellBackToBaseline ? "true" : "false") << "\n";
          auto& a = agg[toString(st)];
          if (std::isfinite(regret)) a.regret += regret;
          a.overhead += r.tuningSeconds;
          a.evals += r.evaluations;
          a.speedup += r.speedup();
          ++a.n;
        }
        csv.flush();
      }
      w->release();
    }
  }

  term::Table t;
  t.headers({"Strategy", "Runs", "Mean evaluations", "Mean tuning time", "Mean speedup vs baseline", "Mean regret vs exhaustive"},
            {term::Table::Left, term::Table::Right, term::Table::Right, term::Table::Right, term::Table::Right, term::Table::Right});
  std::ofstream md(fs::path(dir) / "summary.md");
  md << "# " << title << "\n\nDevice: " << d.name << " (cc " << d.ccMajor << "." << d.ccMinor << "), GPUX " << kVersion
     << ", repeats " << repeats << ". All numbers are measured; regret = (strategy time / exhaustive-best time - 1) x 100.\n\n"
     << "| Strategy | Runs | Mean evaluations | Mean tuning time (s) | Mean speedup | Mean regret (%) |\n|---|---|---|---|---|---|\n";
  for (const auto& kv : agg) {
    const auto& a = kv.second;
    const double n = std::max(1, a.n);
    t.row({kv.first, std::to_string(a.n), fmtFixed(a.evals / n, 1), fmtFixed(a.overhead / n, 2) + " s", fmtFixed(a.speedup / n, 2) + "x",
           kv.first == "exhaustive" ? "0 (oracle)" : fmtFixed(a.regret / n, 2) + " %"});
    md << "| " << kv.first << " | " << a.n << " | " << fmtFixed(a.evals / n, 1) << " | " << fmtFixed(a.overhead / n, 2) << " | "
       << fmtFixed(a.speedup / n, 2) << " | " << (kv.first == "exhaustive" ? "0 (oracle)" : fmtFixed(a.regret / n, 2)) << " |\n";
  }
  std::cout << t.render();
  std::cout << term::dim("  Regret can be slightly negative: the oracle is itself a noisy measurement.\n  Raw data: " +
                         (fs::path(dir) / "results.csv").string()) << "\n";
  Json rec = Json::object();
  rec["type"] = "research"; rec["kernel"] = "multiple"; rec["gpu"] = d.name; rec["uuid"] = d.uuid; rec["out"] = dir;
  history().append(rec);
  return 0;
}

int validateAll(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  int fails = 0, passes = 0;
  term::Table t;
  t.headers({"Kernel", "Size", "Configs", "Passed", "Failed", "Worst error / tolerance"});
  for (const auto& kname : selectedKernels(ctx, {})) {
    auto w = makeWorkload(kname);
    std::vector<size_t> sizes;
    for (const auto& s : ctx.args.getList("sizes")) sizes.push_back(static_cast<size_t>(parseCount(s)));
    if (sizes.empty()) sizes = w->testSizes();
    for (size_t size : sizes) {
      w->setup(size, 1234 + size, d);
      Stream s;
      int ok = 0, bad = 0;
      double worst = 0;
      std::string firstBad;
      for (const auto& c : w->candidates()) {
        if (!predict(*w, c, d).feasible) continue;
        auto v = runAndValidate(*w, c, s);
        worst = std::max(worst, v.maxErrorOverTol);
        if (v.ok) ++ok; else { ++bad; if (firstBad.empty()) firstBad = c.str() + ": " + v.detail; }
      }
      passes += ok;
      fails += bad;
      t.row({w->name(), std::to_string(size), std::to_string(ok + bad), term::green(std::to_string(ok)),
             bad ? term::red(std::to_string(bad)) : "0", fmtFixed(worst, 3) + (firstBad.empty() ? "" : "  " + term::red(firstBad))});
      w->release();
    }
  }
  std::cout << term::banner("Correctness validation of every feasible configuration on edge-case sizes") << t.render();
  std::cout << (fails ? term::red(std::to_string(fails) + " failure(s)") : term::green("all " + std::to_string(passes) + " configuration runs passed")) << "\n";
  return fails ? 1 : 0;
}

int cmdResearch(Context& ctx) {
  const std::string sub = ctx.args.positional.empty() ? "" : toLower(ctx.args.positional[0]);
  if (sub == "run")
    return runStudy(ctx, {Strategy::Exhaustive, Strategy::GaraX, Strategy::Adaptive, Strategy::Random, Strategy::Fixed},
                    "Research run: GARA-X vs GARA vs exhaustive vs random vs fixed");
  if (sub == "ablation")
    return runStudy(ctx, {Strategy::Exhaustive, Strategy::Adaptive, Strategy::AdaptiveNoHalving, Strategy::AdaptiveNoModel},
                    "Ablation: cost model and successive halving");
  if (sub == "validate") return validateAll(ctx);
  if (sub == "env") { printJson(environmentJson(openDevice(ctx))); return 0; }
  throw UsageError("usage: gpux research <run|ablation|validate|env> [options]");
}

}  // namespace

void registerResearchCommands() {
  registry().push_back(
      {"validate", "Check every feasible configuration of every kernel against the CPU reference engine",
       "gpux validate [--all | --kernel K] [--sizes A,B]",
       {{"kernel", true, "K[,K]", "kernels (default: all)"},
        {"all", false, "", "all kernels"},
        {"sizes", true, "A,B,..", "sizes to test (default: each kernel's edge-case test sizes)"}},
       {"gpux validate --all", "gpux validate --kernel fft,spmv"},
       {},
       validateAll});
  registry().push_back(
      {"research", "Reproducible experiments: strategy comparison, ablation, validation",
       "gpux research <run|ablation|validate|env> [--kernel K | --all] [--sizes A,B] [--repeats R] [--out DIR]",
       {{"kernel", true, "K[,K]", "kernels (default: all)"},
        {"all", false, "", "all kernels"},
        {"sizes", true, "A,B,..", "sizes to test (default: three per kernel)"},
        {"repeats", true, "R", "independent repetitions (default 3)"},
        {"strategies", true, "S,..", "strategies to compare (default depends on subcommand)"},
        {"iterations", true, "N", "final measurement runs per strategy (default 30)"},
        {"seed", true, "N", "base random seed (default 42)"},
        {"out", true, "DIR", "output directory (default ./gpux-results/<timestamp>)"}},
       {"gpux research validate", "gpux research run --kernel matmul,reduction --repeats 5",
        "gpux research ablation --kernel reduction --sizes 16M,64M", "gpux research env > environment.json"},
       {}, cmdResearch});
}

}  // namespace cli
}  // namespace gpux
