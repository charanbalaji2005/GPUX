#include <iostream>

#include "cli/app.hpp"
#include "core/format.hpp"
#include "gpux/error.hpp"
#include "gpux/memory.hpp"
#include "gpux/platform.hpp"
#include "gpux/streaming.hpp"
#include "gpux/version.hpp"

namespace gpux {
namespace cli {

namespace {

/// Largest single gpuMalloc that currently succeeds (binary search, freed immediately).
size_t largestAllocation(size_t upper) {
  size_t lo = 0, hi = upper;
  const size_t granule = size_t{16} << 20;
  while (hi - lo > granule) {
    const size_t mid = lo + (hi - lo) / 2 / granule * granule;
    if (mid == lo) break;
    void* p = nullptr;
    if (gpuMalloc(&p, mid) == gpuSuccess) { gpuFree(p); lo = mid; }
    else { (void)gpuGetLastError(); hi = mid; }
  }
  return lo;
}

void analyze(const Context& ctx, const DeviceInfo& d) {
  size_t freeB = 0, totalB = 0;
  memoryInfo(freeB, totalB);
  const size_t largest = largestAllocation(freeB);
  const auto tel = Nvml::instance().sample(d);
  const unsigned long long host = hostMemoryBytes();
  if (ctx.json()) {
    Json j = Json::object();
    j["total_bytes"] = static_cast<double>(totalB); j["free_bytes"] = static_cast<double>(freeB);
    j["largest_allocation_bytes"] = static_cast<double>(largest); j["host_memory_bytes"] = static_cast<double>(host);
    printJson(j);
    return;
  }
  std::cout << term::heading("Device memory - " + d.name);
  term::Table t;
  t.headers({"Metric", "Value"});
  t.row({"Physical VRAM", fmtBytes(static_cast<double>(totalB))});
  t.row({"Free (CUDA runtime)", fmtBytes(static_cast<double>(freeB)) + "  " + term::coloredBar(1.0 - static_cast<double>(freeB) / static_cast<double>(totalB), 24)});
  t.row({"Largest single allocation (measured now)", fmtBytes(static_cast<double>(largest))});
  if (tel.memUsedBytes) t.row({"Used by all processes (NVML)", fmtBytes(static_cast<double>(*tel.memUsedBytes))});
  t.row({"Host RAM", host ? fmtBytes(static_cast<double>(host)) : "N/A"});
  t.row({"Stream-ordered allocator", d.memoryPools ? "supported" : "not supported"});
  t.row({"Managed memory oversubscription", d.concurrentManagedAccess ? "supported (concurrent managed access)" : "limited on this platform"});
  t.row({"Copy engines", std::to_string(d.asyncEngines) + (d.asyncEngines >= 2 ? " (bidirectional overlap)" : "")});
  std::cout << t.render();
  std::cout << term::dim("Physical VRAM cannot be increased by software. Datasets larger than VRAM can be processed\n"
                         "out-of-core by streaming chunks through it: try 'gpux memory --stream --size 12GB'.") << "\n";
}

void printStream(const StreamResult& r, const std::string& label) {
  term::Table t;
  t.headers({label, "Value"});
  t.row({"Source", r.source});
  t.row({"Logical dataset", fmtBytes(static_cast<double>(r.bytesProcessed)) + term::dim("  (" + fmtFixed(static_cast<double>(r.bytesProcessed) / 1e9, 2) + " GB)")});
  t.row({"Resident on GPU (peak)", fmtBytes(static_cast<double>(r.peakDeviceBytes)) + term::dim("  = " + std::to_string(r.streams) + " x " + fmtBytes(static_cast<double>(r.chunkBytes)) + " chunk buffers")});
  t.row({"Chunks / streams", std::to_string(r.chunks) + " / " + std::to_string(r.streams) + (r.pinned ? " (pinned staging)" : " (pageable staging)")});
  t.row({"Wall time (transfer + compute)", fmtFixed(r.seconds, 3) + " s"});
  t.row({"Sustained throughput", term::bold(fmtFixed(r.throughputGBs, 2) + " GB/s")});
  t.row({"Checksum (sum of bytes)", std::to_string(r.checksum)});
  t.row({"Verification", r.verified ? term::ok(r.correct) + term::dim(" (GPU histogram == CPU histogram)") : term::dim("count check only")});
  std::cout << t.render();
}

int cmdMemory(Context& ctx) {
  const DeviceInfo d = openDevice(ctx);
  const bool any = ctx.args.has("pool") || ctx.args.has("benchmark") || ctx.args.has("stream") || ctx.args.has("file");
  if (ctx.args.has("analyze") || !any) analyze(ctx, d);

  if (ctx.args.has("benchmark")) {
    const size_t bytes = static_cast<size_t>(ctx.args.getBytes("size", 256ull << 20));
    ctx.info("measuring copy bandwidth with " + fmtBytes(static_cast<double>(bytes)) + " transfers");
    auto res = measureTransfers(bytes, static_cast<int>(ctx.args.getInt("iterations", 10, 3, 1000)));
    std::cout << term::heading("Transfer bandwidth (measured, CUDA events)");
    term::Table t;
    t.headers({"Direction", "Size", "Median time", "Bandwidth"}, {term::Table::Left, term::Table::Right, term::Table::Right, term::Table::Right});
    for (const auto& r : res) t.row({r.kind, fmtBytes(static_cast<double>(r.bytes)), fmtTimeMs(r.medianMs), term::bold(fmtFixed(r.gbps, 2) + " GB/s")});
    std::cout << t.render();
    if (d.theoreticalBandwidthGBs() > 0)
      std::cout << term::dim("  Theoretical DRAM bandwidth: " + fmtFixed(d.theoreticalBandwidthGBs(), 1) + " GB/s. Pinned host memory avoids a staging copy.") << "\n";
  }

  if (ctx.args.has("pool")) {
    const int ops = static_cast<int>(ctx.args.getInt("ops", 2000, 16, 10000000));
    ctx.info("allocation churn benchmark: " + std::to_string(ops) + " alloc/free operations, sizes 4 KiB - 32 MiB");
    auto res = benchmarkAllocators(d, ops, static_cast<uint64_t>(ctx.args.getInt("seed", 42, 0, (1LL << 62))));
    std::cout << term::heading("Allocator benchmark (measured)");
    term::Table t;
    t.headers({"Allocator", "Operations", "Total", "Per operation", "Notes"},
              {term::Table::Left, term::Table::Right, term::Table::Right, term::Table::Right, term::Table::Left});
    for (const auto& r : res)
      t.row({r.allocator, r.operations ? std::to_string(r.operations) : "-", r.operations ? fmtFixed(r.seconds * 1e3, 2) + " ms" : "-",
             r.operations ? fmtFixed(r.usPerOp, 2) + " us" : "-", term::dim(r.note)});
    std::cout << t.render();
  }

  if (ctx.args.has("stream") || ctx.args.has("file")) {
    StreamOptions so;
    so.filePath = ctx.args.get("file");
    if (so.filePath.empty()) so.totalBytes = ctx.args.getBytes("size", 4000000000ull);
    so.chunkBytes = static_cast<size_t>(ctx.args.getBytes("chunk", 0));
    so.streams = static_cast<int>(ctx.args.getInt("streams", 3, 1, 16));
    so.pinned = !ctx.args.has("pageable");
    so.verify = !ctx.args.has("no-verify");
    size_t freeB = 0, totalB = 0;
    memoryInfo(freeB, totalB);
    const uint64_t logical = so.filePath.empty() ? so.totalBytes : 0;
    if (logical > totalB)
      ctx.info("dataset (" + fmtBytes(static_cast<double>(logical)) + ") exceeds physical VRAM (" + fmtBytes(static_cast<double>(totalB)) +
               ") - processing out-of-core");
    std::cout << term::heading("Out-of-core streaming: 256-bin byte histogram + checksum");
    Json rec = Json::object();
    if (ctx.args.has("compare")) {
      StreamOptions base = so;
      base.streams = 1;
      base.pinned = false;
      ctx.info("baseline: 1 stream, pageable staging (no transfer/compute overlap)");
      auto rb = streamProcess(d, base);
      printStream(rb, "Baseline (synchronous)");
      ctx.info("optimized: " + std::to_string(so.streams) + " streams, pinned staging (overlapped)");
      auto ro = streamProcess(d, so);
      printStream(ro, "GPUX pipelined");
      const double sp = rb.seconds > 0 && ro.seconds > 0 ? rb.seconds / ro.seconds : 0;
      std::cout << "  Pipelined speedup: " << term::bold(sp >= 1.02 ? term::green(fmtFixed(sp, 2) + "x") : fmtFixed(sp, 2) + "x") << "\n";
      rec["baseline_gbs"] = rb.throughputGBs;
      rec["throughput_gbs"] = ro.throughputGBs;
      rec["speedup"] = sp;
      rec["valid"] = rb.correct && ro.correct;
      rec["bytes"] = static_cast<double>(ro.bytesProcessed);
    } else {
      auto r = streamProcess(d, so);
      printStream(r, "Result");
      rec["throughput_gbs"] = r.throughputGBs;
      rec["valid"] = r.correct;
      rec["bytes"] = static_cast<double>(r.bytesProcessed);
      rec["peak_device_bytes"] = static_cast<double>(r.peakDeviceBytes);
    }
    rec["type"] = "stream"; rec["kernel"] = "byte-histogram"; rec["gpu"] = d.name; rec["uuid"] = d.uuid;
    rec["gpux_version"] = kVersion; rec["streams"] = so.streams;
    history().append(rec);
  }
  return 0;
}

}  // namespace

void registerMemoryCommands() {
  registry().push_back(
      {"memory", "VRAM analysis, allocator and transfer benchmarks, out-of-core streaming",
       "gpux memory [--analyze] [--pool] [--benchmark] [--stream --size 12GB | --file PATH]",
       {{"analyze", false, "", "VRAM / host memory analysis (default)"},
        {"pool", false, "", "allocator benchmark: " GPUX_API_PREFIX "Malloc vs GPUX pool vs " GPUX_API_PREFIX "MallocAsync"},
        {"benchmark", false, "", "host<->device and device<->device bandwidth"},
        {"stream", false, "", "out-of-core processing of a dataset larger than VRAM"},
        {"file", true, "PATH", "stream this file instead of synthetic data"},
        {"size", true, "BYTES", "dataset size for --stream (e.g. 12GB), transfer size for --benchmark"},
        {"chunk", true, "BYTES", "chunk size (default: auto from free VRAM)"},
        {"streams", true, "N", "pipeline depth / CUDA streams (default 3)"},
        {"pageable", false, "", "use pageable instead of pinned staging buffers"},
        {"compare", false, "", "compare synchronous baseline vs pipelined streaming"},
        {"no-verify", false, "", "skip CPU verification of the histogram"},
        {"ops", true, "N", "operations for --pool (default 2000)"},
        {"iterations", true, "N", "repetitions for --benchmark (default 10)"},
        {"seed", true, "N", "random seed"},
        {"format", true, "FMT", "table or json (analysis)"}},
       {"gpux memory", "gpux memory --benchmark", "gpux memory --pool", "gpux memory --stream --size 12GB",
        "gpux memory --stream --size 8GB --compare", "gpux memory --file D:\\data\\big.bin --streams 4"},
       {}, cmdMemory});
}

}  // namespace cli
}  // namespace gpux
