#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kepler {

struct PtxLoweringOptions {
    int target_sm = 30;                  // 30, 32, 35, 37
    std::string target_version = "5.0";  // 5.0 (universal 369+), 6.1 (391+), 6.5 (470+)
};

struct PtxLoweringStats {
    std::string original_version;
    std::string original_target;
    std::string lowered_version = "5.0";
    std::string lowered_target  = "sm_30";
    int shfl_sync_lowered = 0;
    int vote_sync_lowered = 0;
    int bar_warp_sync_lowered = 0;
    int activemask_lowered = 0;
    int dp4a_lowered = 0;
    int f16x2_lowered = 0;
    int bf16_lowered = 0;
    int ldg_lowered = 0;
    int wmma_detected = 0;
    int qualifiers_stripped = 0;
    int fatbin_lz4_decompressed = 0;
    bool success = false;
    std::string diagnostics;
};

struct PtxLoweringResult {
    std::string ptx_sm30;
    PtxLoweringStats stats;
};

// Universal Kepler PTX 7.x/8.x (sm_50..sm_90a) -> PTX 5.0/6.x (sm_30/32/35/37) Lowering Engine
// Includes ZLUDA-style NVIDIA Fatbin container parser (0xBA55ED50) with built-in LZ4 block decompression!
class PtxDowngrader {
public:
    static PtxLoweringResult lower(const std::string& ptx_input, const PtxLoweringOptions& opts = {});

    // Parse raw PTX text OR NVIDIA fatbin (0xBA55ED50, both uncompressed AND LZ4-compressed PTX entries!)
    static std::vector<std::string> extract_ptx_from_fatbin(const void* data, size_t max_bytes,
                                                            int* lz4_decompressed_count = nullptr);

    // Built-in RFC-compliant LZ4 raw block decompressor (for CUDA 11/12 compressed fatbins)
    static bool lz4_decompress_block(const uint8_t* src, size_t src_len,
                                     uint8_t* dst, size_t dst_cap, size_t* out_len);

    // Disk cache key (FNV-1a 64-bit hash)
    static std::string hash_source(const std::string& src);
};

} // namespace kepler
