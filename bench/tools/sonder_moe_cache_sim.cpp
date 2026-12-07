// sonder-moe-cache-sim: replays MoE expert cache routing traces offline and
// prints the phase P0 comparison and go/no-go verdict. Options, output and
// exit codes: bench/README.md "MoE expert cache: trace capture and offline
// simulator" (or --help).
#include <iostream>
#include <string>
#include <vector>

#include "sonder/inference/moe_cache_sim.hpp"

int main(int argc, char** argv) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
    return sonder::inference::bench::run_moe_cache_sim_cli(args, std::cout, std::cerr);
}
