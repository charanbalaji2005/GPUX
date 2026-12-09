#pragma once
// Umbrella header for applications that integrate GPUX as a C++ library.
//
//   #include <gpux/gpux.hpp>
//   auto dev = gpux::queryDevice(0);
//   auto w = gpux::makeWorkload("matmul");
//   w->setup(2048, 42, dev);
//   gpux::Stream s;
//   auto r = gpux::autotune(*w, dev, {}, s);
//   w->run(r.best, s);
#include "gpux/autotuner.hpp"
#include "gpux/benchmark.hpp"
#include "gpux/cache.hpp"
#include "gpux/cost_model.hpp"
#include "gpux/device.hpp"
#include "gpux/error.hpp"
#include "gpux/history.hpp"
#include "gpux/json.hpp"
#include "gpux/memory.hpp"
#include "gpux/nvml.hpp"
#include "gpux/platform.hpp"
#include "gpux/reference.hpp"
#include "gpux/stats.hpp"
#include "gpux/streaming.hpp"
#include "gpux/telemetry.hpp"
#include "gpux/version.hpp"
#include "gpux/workload.hpp"
