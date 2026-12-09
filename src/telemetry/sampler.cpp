#include "gpux/telemetry.hpp"

namespace gpux {

TelemetrySampler::TelemetrySampler(const DeviceInfo& dev, int intervalMs)
    : dev_(dev), intervalMs_(intervalMs < 5 ? 5 : intervalMs) {}

TelemetrySampler::~TelemetrySampler() { stop(); }

void TelemetrySampler::start() {
  if (running_.exchange(true)) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    samples_.clear();
    t0_ = std::chrono::steady_clock::now();
  }
  th_ = std::thread([this] { loop(); });
}

void TelemetrySampler::stop() {
  if (!running_.exchange(false)) return;
  cv_.notify_all();
  if (th_.joinable()) th_.join();
}

void TelemetrySampler::loop() {
  auto& nvml = Nvml::instance();
  std::unique_lock<std::mutex> lk(mu_);
  while (running_) {
    lk.unlock();
    TimedTelemetry s;
    s.t = nvml.sample(dev_);
    s.tSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    lk.lock();
    samples_.push_back(std::move(s));
    cv_.wait_for(lk, std::chrono::milliseconds(intervalMs_), [this] { return !running_.load(); });
  }
}

std::vector<TimedTelemetry> TelemetrySampler::samples() const {
  std::lock_guard<std::mutex> lk(mu_);
  return samples_;
}

double TelemetrySampler::integratedEnergyJ() const {
  auto s = samples();
  double e = 0.0;
  for (size_t i = 1; i < s.size(); ++i) {
    if (!s[i].t.powerW || !s[i - 1].t.powerW) continue;
    e += 0.5 * (*s[i].t.powerW + *s[i - 1].t.powerW) * (s[i].tSeconds - s[i - 1].tSeconds);
  }
  return e;
}

}  // namespace gpux
