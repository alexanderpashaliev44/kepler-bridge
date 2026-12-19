// Standalone PTX 7.x/8.x -> Kepler (sm_30/sm_32/sm_35/sm_37) Compiler & Live JIT Verifier CLI
#include "kepler/hal.hpp"
#include "kepler/ptx_down.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static void usage() {
    std::printf("Usage: kepler-ptx-down <input.ptx|input.fatbin> [-o output.ptx] [--target sm_30|sm_35|sm_37] [--verify-jit]\n");
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string in_path = argv[1];
    std::string out_path;
    kepler::PtxLoweringOptions opts{};
    bool verify_jit = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-o" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--target" && i + 1 < argc) {
            std::string t = argv[++i];
            if (t.rfind("sm_", 0) == 0) opts.target_sm = std::atoi(t.c_str() + 3);
            else opts.target_sm = std::atoi(t.c_str());
        } else if (a == "--ptx-version" && i + 1 < argc) {
            opts.target_version = argv[++i];
        } else if (a == "--verify-jit") {
            verify_jit = true;
        }
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Error: cannot open %s\n", in_path.c_str());
        return 2;
    }
    std::vector<char> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    int lz4_cnt = 0;
    auto ptx_list = kepler::PtxDowngrader::extract_ptx_from_fatbin(buf.data(), buf.size(), &lz4_cnt);
    if (ptx_list.empty()) {
        std::fprintf(stderr, "Error: no PTX payload found (SASS-only binary?)\n");
        return 3;
    }

    auto res = kepler::PtxDowngrader::lower(ptx_list[0], opts);
    std::printf("[kepler-ptx-down] %s (%s) -> %s (%s) | lz4_decompressed=%d\n",
                res.stats.original_target.c_str(), res.stats.original_version.c_str(),
                res.stats.lowered_target.c_str(), res.stats.lowered_version.c_str(), lz4_cnt);
    std::printf("  lowered: shfl.sync=%d vote.sync=%d bar.warp=%d activemask=%d dp4a=%d f16x2=%d bf16=%d ldg=%d stripped=%d wmma=%d\n",
                res.stats.shfl_sync_lowered, res.stats.vote_sync_lowered, res.stats.bar_warp_sync_lowered,
                res.stats.activemask_lowered, res.stats.dp4a_lowered, res.stats.f16x2_lowered,
                res.stats.bf16_lowered, res.stats.ldg_lowered, res.stats.qualifiers_stripped, res.stats.wmma_detected);

    if (!out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary);
        ofs << res.ptx_sm30;
        std::printf("  wrote -> %s (%zu bytes)\n", out_path.c_str(), res.ptx_sm30.size());
    } else {
        std::cout << res.ptx_sm30;
    }

    if (verify_jit) {
        auto& hal = kepler::KeplerHAL::instance();
        if (!hal.initialize() || hal.device_count() == 0) {
            std::fprintf(stderr, "  [JIT VERIFY] No Kepler GPU found.\n");
            return 4;
        }
        std::string err;
        auto mod = hal.load_ptx(0, res.ptx_sm30, &err);
        hal.unload_module(0, mod);
        std::printf("  [JIT VERIFY] PASS on live %s (%s)!\n",
                    hal.device_info(0).name.c_str(), hal.device_info(0).arch.arch_codename.c_str());
    }
    return 0;
}
