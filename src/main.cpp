#include <exception>
#include <iostream>

#include "cli/app.hpp"
#include "gpux/error.hpp"
#include "visualization/terminal.hpp"

int main(int argc, char** argv) {
  try {
    return gpux::cli::runApp(argc, argv);
  } catch (const gpux::UsageError& e) {
    std::cerr << gpux::term::red("error: ") << e.what() << std::endl;
    return 2;
  } catch (const gpux::CudaError& e) {
    std::cerr << gpux::term::red("CUDA error: ") << e.what() << std::endl;
    if (e.sticky()) std::cerr << "The CUDA context is no longer usable; no results from this run were recorded." << std::endl;
    return 3;
  } catch (const std::exception& e) {
    std::cerr << gpux::term::red("error: ") << e.what() << std::endl;
    return 1;
  }
}
