// Using GPUX as a library: tune a workload once, then run the selected kernel.
//   cmake -DGPUX_BUILD_EXAMPLES=ON ...  &&  ./gpux_sdk_example
#include <gpux/gpux.hpp>

#include <iostream>

int main() {
  try {
    gpux::selectDevice(0);
    const gpux::DeviceInfo dev = gpux::queryDevice(0);
    std::cout << "GPU: " << dev.name << " (" << dev.architecture << ")\n";

    auto w = gpux::makeWorkload("matmul");
    w->setup(1024, /*seed=*/42, dev);
    gpux::Stream stream;

    gpux::TuneOptions opt;  // adaptive strategy, performance objective
    opt.progress = [](const std::string& m) { std::cout << "  " << m << "\n"; };
    gpux::TuneResult r = gpux::autotune(*w, dev, opt, stream);

    std::cout << "selected " << r.best.str() << ": " << r.bestResult.ms.median << " ms vs baseline "
              << r.baselineResult.ms.median << " ms (" << r.speedup() << "x), valid="
              << r.bestResult.validation.ok << "\n";

    // Production use: run the selected configuration.
    w->run(r.best, stream);
    stream.synchronize();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
