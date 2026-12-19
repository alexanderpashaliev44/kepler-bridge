#include "kepler/ptx_down.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <regex>
#include <sstream>

namespace kepler {

namespace {

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> split_args(const std::string& s) {
    std::vector<std::string> out;
    int brace = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '{') brace++;
        else if (s[i] == '}') brace--;
        else if (s[i] == ',' && brace == 0) {
            out.push_back(trim(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    if (start < s.size()) out.push_back(trim(s.substr(start)));
    return out;
}

std::string strip_predicate(const std::string& line, std::string& pred_prefix) {
    std::string t = trim(line);
    if (!t.empty() && t[0] == '@') {
        size_t sp = t.find_first_of(" \t");
        if (sp != std::string::npos) {
            pred_prefix = t.substr(0, sp + 1);
            return trim(t.substr(sp + 1));
        }
    }
    pred_prefix.clear();
    return t;
}

// NVIDIA Fatbin v2 container structures (standard 0xBA55ED50 layout used by nvcc / CUDA 7..12)
#pragma pack(push, 1)
struct NvFatbinHeader {
    uint32_t magic;       // 0xBA55ED50
    uint16_t version;     // 1
    uint16_t header_size; // 16
    uint64_t size;        // payload size in bytes
};

struct NvFatbinEntryHeader {
    uint16_t kind;        // 1 = PTX, 2 = ELF (SASS cubin)
    uint16_t unknown1;
    uint32_t header_size; // >= 64
    uint64_t padded_payload_size;
    uint32_t unknown2;
    uint32_t compressed_size;
    uint32_t ptx_version;
    uint32_t sm_version;
    uint32_t unknown3;
    uint32_t unknown4;
    uint64_t flags;       // bit 13 (0x2000) = LZ4 compressed!
    uint64_t unknown5;
    uint64_t uncompressed_size;
};
#pragma pack(pop)

constexpr uint32_t kFatbinMagic     = 0xBA55ED50u;
constexpr uint16_t kFatbinKindPtx   = 1u;
constexpr uint64_t kFatbinFlagLz4   = 0x2000ull;

} // namespace

std::string PtxDowngrader::hash_source(const std::string& src) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : src) {
        h ^= c;
        h *= 10995981039346656037ull;
    }
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << h;
    return oss.str();
}

bool PtxDowngrader::lz4_decompress_block(const uint8_t* src, size_t src_len,
                                         uint8_t* dst, size_t dst_cap, size_t* out_len) {
    if (!src || !dst) return false;
    size_t ip = 0, op = 0;
    while (ip < src_len) {
        uint8_t token = src[ip++];
        size_t lit_len = token >> 4;
        if (lit_len == 15) {
            uint8_t b = 255;
            while (b == 255 && ip < src_len) {
                b = src[ip++];
                lit_len += b;
            }
        }
        if (ip + lit_len > src_len || op + lit_len > dst_cap) return false;
        if (lit_len > 0) {
            std::memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip >= src_len) break;

        if (ip + 2 > src_len) return false;
        uint16_t offset = static_cast<uint16_t>(src[ip]) | (static_cast<uint16_t>(src[ip + 1]) << 8);
        ip += 2;
        if (offset == 0 || offset > op) return false;

        size_t match_len = (token & 0x0F) + 4;
        if ((token & 0x0F) == 15) {
            uint8_t b = 255;
            while (b == 255 && ip < src_len) {
                b = src[ip++];
                match_len += b;
            }
        }
        if (op + match_len > dst_cap) return false;
        size_t match_pos = op - offset;
        for (size_t i = 0; i < match_len; ++i) {
            dst[op++] = dst[match_pos++];
        }
    }
    if (out_len) *out_len = op;
    return true;
}

std::vector<std::string> PtxDowngrader::extract_ptx_from_fatbin(const void* data, size_t max_bytes,
                                                                int* lz4_decompressed_count) {
    std::vector<std::string> results;
    if (lz4_decompressed_count) *lz4_decompressed_count = 0;
    if (!data || max_bytes < 16) return results;

    const auto* raw = static_cast<const uint8_t*>(data);
    const auto* bytes = static_cast<const char*>(data);

    // Case 1: Raw PTX source text passed directly
    std::string prefix(bytes, std::min<size_t>(max_bytes, 512));
    if (prefix.find(".version") != std::string::npos && prefix.find(".target") != std::string::npos) {
        size_t len = strnlen(bytes, max_bytes);
        results.emplace_back(bytes, len);
        return results;
    }

    // Case 2: Structured NVIDIA Fatbin v2 container (0xBA55ED50) — supports BOTH uncompressed AND LZ4-compressed PTX!
    uint32_t magic = 0;
    std::memcpy(&magic, raw, sizeof(magic));
    if (magic == kFatbinMagic && max_bytes >= sizeof(NvFatbinHeader)) {
        NvFatbinHeader hdr{};
        std::memcpy(&hdr, raw, sizeof(hdr));
        size_t off = hdr.header_size;
        const size_t limit = std::min<size_t>(max_bytes, static_cast<size_t>(hdr.header_size) + static_cast<size_t>(hdr.size));
        while (off + sizeof(NvFatbinEntryHeader) <= limit) {
            NvFatbinEntryHeader ent{};
            std::memcpy(&ent, raw + off, sizeof(ent));
            if (ent.header_size < 32 || off + ent.header_size + ent.padded_payload_size > limit) break;

            const uint8_t* payload = raw + off + ent.header_size;
            if (ent.kind == kFatbinKindPtx) {
                if ((ent.flags & kFatbinFlagLz4) != 0 && ent.uncompressed_size > 0 && ent.uncompressed_size < (64ull << 20)) {
                    size_t comp_len = ent.compressed_size > 0 ? ent.compressed_size
                                                              : static_cast<size_t>(ent.padded_payload_size);
                    if (comp_len <= ent.padded_payload_size) {
                        std::vector<uint8_t> out(static_cast<size_t>(ent.uncompressed_size) + 1, 0);
                        size_t out_len = 0;
                        if (lz4_decompress_block(payload, comp_len, out.data(), static_cast<size_t>(ent.uncompressed_size), &out_len)) {
                            size_t str_len = strnlen(reinterpret_cast<const char*>(out.data()), out_len);
                            std::string ptx(reinterpret_cast<const char*>(out.data()), str_len);
                            if (ptx.find(".version") != std::string::npos && ptx.find(".target") != std::string::npos) {
                                results.push_back(std::move(ptx));
                                if (lz4_decompressed_count) (*lz4_decompressed_count)++;
                            }
                        }
                    }
                } else {
                    size_t str_len = strnlen(reinterpret_cast<const char*>(payload), static_cast<size_t>(ent.padded_payload_size));
                    std::string ptx(reinterpret_cast<const char*>(payload), str_len);
                    if (ptx.find(".version") != std::string::npos && ptx.find(".target") != std::string::npos) {
                        results.push_back(std::move(ptx));
                    }
                }
            }
            off += ent.header_size + static_cast<size_t>(ent.padded_payload_size);
        }
        if (!results.empty()) return results;
    }

    // Case 3: Fallback scan for embedded uncompressed PTX text inside arbitrary binary/ELF wrapper
    const char* needle = ".version ";
    const size_t nlen = 9;
    size_t pos = 0;
    while (pos + nlen < max_bytes) {
        const void* found = std::memchr(bytes + pos, '.', max_bytes - pos);
        if (!found) break;
        size_t idx = static_cast<const char*>(found) - bytes;
        if (idx + nlen <= max_bytes && std::memcmp(bytes + idx, needle, nlen) == 0) {
            size_t end = idx;
            while (end < max_bytes && bytes[end] != '\0') ++end;
            std::string candidate(bytes + idx, end - idx);
            if (candidate.find(".target") != std::string::npos) {
                results.push_back(std::move(candidate));
            }
            pos = end + 1;
        } else {
            pos = idx + 1;
        }
    }
    return results;
}

PtxLoweringResult PtxDowngrader::lower(const std::string& ptx_input, const PtxLoweringOptions& opts) {
    PtxLoweringResult res;
    const int target_sm = (opts.target_sm >= 30) ? opts.target_sm : 30;
    const std::string target_ver = opts.target_version.empty() ? "5.0" : opts.target_version;
    res.stats.lowered_version = target_ver;
    res.stats.lowered_target = "sm_" + std::to_string(target_sm);

    std::istringstream iss(ptx_input);
    std::ostringstream oss;
    std::string raw_line;

    static const std::regex re_version(R"(^\.version\s+([0-9]+\.[0-9]+))");
    static const std::regex re_target(R"(^\.target\s+(sm_[0-9]+[a-z]?))");
    static const std::regex re_shfl_sync(R"(^shfl\.sync\.(bfly|down|up|idx)\.b32\s+(.+);$)");
    static const std::regex re_vote_sync(R"(^vote\.sync\.(all|any|ballot)(\.(pred|b32))?\s+(.+);$)");
    static const std::regex re_bar_warp(R"(^bar\.warp\.sync\s+(.+);$)");
    static const std::regex re_activemask(R"(^activemask\.b32\s+(.+);$)");
    static const std::regex re_dp4a(R"(^dp4a\.(s32|u32)\.(s32|u32)\s+(.+);$)");
    static const std::regex re_f16x2_fma(R"(^fma\.rn\.f16x2\s+(.+);$)");
    static const std::regex re_f16x2_bin(R"(^(add|sub|mul)(\.rn)?\.f16x2\s+(.+);$)");
    static const std::regex re_cvt_f32_bf16(R"(^cvt\.f32\.bf16\s+(.+);$)");
    static const std::regex re_cvt_bf16_f32(R"(^cvt\.rn\.bf16\.f32\s+(.+);$)");
    static const std::regex re_f16x2_reg(R"(^(\.reg\s+)\.f16x2(\s+.+);$)");
    static const std::regex re_bf16_reg(R"(^(\.reg\s+)\.bf16(\s+.+);$)");
    static const std::regex re_l2_hint(R"(\.L2::[0-9]+B)");
    static const std::regex re_ldg_nc(R"(ld\.global\.nc\.)");

    while (std::getline(iss, raw_line)) {
        if (!raw_line.empty() && raw_line.back() == '\r') raw_line.pop_back();

        std::string pred;
        std::string line = strip_predicate(raw_line, pred);
        std::smatch m;

        // 1. Header rewrite
        if (std::regex_search(line, m, re_version)) {
            res.stats.original_version = m[1].str();
            oss << ".version " << target_ver << "  // [KeplerBridge ptx_down: lowered from " << res.stats.original_version << "]\n";
            continue;
        }
        if (std::regex_search(line, m, re_target)) {
            res.stats.original_target = m[1].str();
            oss << ".target " << res.stats.lowered_target << "  // [KeplerBridge ptx_down: lowered from " << res.stats.original_target << "]\n";
            continue;
        }

        // 2. Strip Hopper/Ampere directives unsupported on Kepler
        if (line.rfind(".maxclusterrank", 0) == 0 || line.rfind(".reqnctapercluster", 0) == 0 ||
            line.rfind(".blocksareclusters", 0) == 0) {
            res.stats.qualifiers_stripped++;
            oss << "    // [ptx_down stripped] " << line << "\n";
            continue;
        }
        if (std::regex_search(line, re_l2_hint)) {
            line = std::regex_replace(line, re_l2_hint, "");
            res.stats.qualifiers_stripped++;
        }

        // 3. sm_30 lacks ld.global.nc (read-only texture cache); sm_32/35/37 supports it natively!
        if (target_sm < 32 && std::regex_search(line, re_ldg_nc)) {
            line = std::regex_replace(line, re_ldg_nc, "ld.global.");
            res.stats.ldg_lowered++;
        }

        // 4. Lower modern register types: .f16x2 -> .b32, .bf16 -> .b16
        if (std::regex_match(line, m, re_f16x2_reg)) {
            oss << "    " << m[1].str() << ".b32" << m[2].str() << "; // [ptx_down .f16x2 -> .b32]\n";
            res.stats.f16x2_lowered++;
            continue;
        }
        if (std::regex_match(line, m, re_bf16_reg)) {
            oss << "    " << m[1].str() << ".b16" << m[2].str() << "; // [ptx_down .bf16 -> .b16]\n";
            res.stats.bf16_lowered++;
            continue;
        }

        // 5. Volta+ shfl.sync -> Kepler shfl
        if (std::regex_match(line, m, re_shfl_sync)) {
            auto args = split_args(m[2].str());
            if (args.size() >= 5) {
                oss << "    " << pred << "shfl." << m[1].str() << ".b32 "
                    << args[0] << ", " << args[1] << ", " << args[2] << ", " << args[3]
                    << "; // [ptx_down shfl.sync -> shfl]\n";
                res.stats.shfl_sync_lowered++;
                continue;
            }
        }

        // 6. Volta+ vote.sync -> Kepler vote
        if (std::regex_match(line, m, re_vote_sync)) {
            auto args = split_args(m[4].str());
            if (args.size() >= 3) {
                std::string suffix = m[2].str();
                oss << "    " << pred << "vote." << m[1].str() << suffix << " "
                    << args[0] << ", " << args[1] << "; // [ptx_down vote.sync -> vote]\n";
                res.stats.vote_sync_lowered++;
                continue;
            }
        }

        // 7. Volta+ bar.warp.sync -> Kepler implicit lockstep warp execution
        if (std::regex_match(line, m, re_bar_warp)) {
            oss << "    // [ptx_down bar.warp.sync lowered: implicit lockstep warp on " << res.stats.lowered_target << "]\n";
            res.stats.bar_warp_sync_lowered++;
            continue;
        }

        // 8. Volta+ activemask.b32 d -> Kepler vote.ballot.b32 d, 1
        if (std::regex_match(line, m, re_activemask)) {
            std::string dst = trim(m[1].str());
            oss << "    " << pred << "vote.ballot.b32 " << dst << ", 1; // [ptx_down activemask -> vote.ballot]\n";
            res.stats.activemask_lowered++;
            continue;
        }

        // 9. Pascal sm_61+ dp4a -> 4x bfe + mad.lo.s32
        if (std::regex_match(line, m, re_dp4a)) {
            std::string tA = m[1].str();
            std::string tB = m[2].str();
            auto args = split_args(m[3].str());
            if (args.size() == 4) {
                const auto& d = args[0]; const auto& a = args[1]; const auto& b = args[2]; const auto& c = args[3];
                oss << "    // [ptx_down dp4a." << tA << "." << tB << " -> " << res.stats.lowered_target << " 4x bfe+mad]\n"
                    << "    {\n"
                    << "        .reg ." << tA << " %_ka; .reg ." << tB << " %_kb; .reg .s32 %_acc;\n"
                    << "        mov.s32 %_acc, " << c << ";\n"
                    << "        bfe." << tA << " %_ka, " << a << ", 0,  8; bfe." << tB << " %_kb, " << b << ", 0,  8; mad.lo.s32 %_acc, %_ka, %_kb, %_acc;\n"
                    << "        bfe." << tA << " %_ka, " << a << ", 8,  8; bfe." << tB << " %_kb, " << b << ", 8,  8; mad.lo.s32 %_acc, %_ka, %_kb, %_acc;\n"
                    << "        bfe." << tA << " %_ka, " << a << ", 16, 8; bfe." << tB << " %_kb, " << b << ", 16, 8; mad.lo.s32 %_acc, %_ka, %_kb, %_acc;\n"
                    << "        bfe." << tA << " %_ka, " << a << ", 24, 8; bfe." << tB << " %_kb, " << b << ", 24, 8; mad.lo.s32 %_acc, %_ka, %_kb, %_acc;\n"
                    << "        " << pred << "mov.s32 " << d << ", %_acc;\n"
                    << "    }\n";
                res.stats.dp4a_lowered++;
                continue;
            }
        }

        // 10. Pascal/Volta fma.rn.f16x2 -> FP32 pair
        if (std::regex_match(line, m, re_f16x2_fma)) {
            auto args = split_args(m[1].str());
            if (args.size() == 4) {
                oss << "    // [ptx_down fma.rn.f16x2 -> FP32 pair]\n"
                    << "    {\n"
                    << "        .reg .b16 %_ha0, %_ha1, %_hb0, %_hb1, %_hc0, %_hc1, %_hd0, %_hd1;\n"
                    << "        .reg .f32 %_fa0, %_fa1, %_fb0, %_fb1, %_fc0, %_fc1, %_fd0, %_fd1;\n"
                    << "        mov.b32 {%_ha0, %_ha1}, " << args[1] << ";\n"
                    << "        mov.b32 {%_hb0, %_hb1}, " << args[2] << ";\n"
                    << "        mov.b32 {%_hc0, %_hc1}, " << args[3] << ";\n"
                    << "        cvt.f32.f16 %_fa0, %_ha0; cvt.f32.f16 %_fa1, %_ha1;\n"
                    << "        cvt.f32.f16 %_fb0, %_hb0; cvt.f32.f16 %_fb1, %_hb1;\n"
                    << "        cvt.f32.f16 %_fc0, %_hc0; cvt.f32.f16 %_fc1, %_hc1;\n"
                    << "        fma.rn.f32 %_fd0, %_fa0, %_fb0, %_fc0;\n"
                    << "        fma.rn.f32 %_fd1, %_fa1, %_fb1, %_fc1;\n"
                    << "        cvt.rn.f16.f32 %_hd0, %_fd0; cvt.rn.f16.f32 %_hd1, %_fd1;\n"
                    << "        " << pred << "mov.b32 " << args[0] << ", {%_hd0, %_hd1};\n"
                    << "    }\n";
                res.stats.f16x2_lowered++;
                continue;
            }
        }

        // 11. Pascal/Volta add/sub/mul.f16x2 -> FP32 pair
        if (std::regex_match(line, m, re_f16x2_bin)) {
            std::string op = m[1].str();
            auto args = split_args(m[3].str());
            if (args.size() == 3) {
                oss << "    // [ptx_down " << op << ".f16x2 -> FP32 pair]\n"
                    << "    {\n"
                    << "        .reg .b16 %_ha0, %_ha1, %_hb0, %_hb1, %_hd0, %_hd1;\n"
                    << "        .reg .f32 %_fa0, %_fa1, %_fb0, %_fb1, %_fd0, %_fd1;\n"
                    << "        mov.b32 {%_ha0, %_ha1}, " << args[1] << ";\n"
                    << "        mov.b32 {%_hb0, %_hb1}, " << args[2] << ";\n"
                    << "        cvt.f32.f16 %_fa0, %_ha0; cvt.f32.f16 %_fa1, %_ha1;\n"
                    << "        cvt.f32.f16 %_fb0, %_hb0; cvt.f32.f16 %_fb1, %_hb1;\n"
                    << "        " << op << ".f32 %_fd0, %_fa0, %_fb0;\n"
                    << "        " << op << ".f32 %_fd1, %_fa1, %_fb1;\n"
                    << "        cvt.rn.f16.f32 %_hd0, %_fd0; cvt.rn.f16.f32 %_hd1, %_fd1;\n"
                    << "        " << pred << "mov.b32 " << args[0] << ", {%_hd0, %_hd1};\n"
                    << "    }\n";
                res.stats.f16x2_lowered++;
                continue;
            }
        }

        // 12. Ampere sm_80+ cvt.f32.bf16 -> bit shift
        if (std::regex_match(line, m, re_cvt_f32_bf16)) {
            auto args = split_args(m[1].str());
            if (args.size() == 2) {
                oss << "    // [ptx_down cvt.f32.bf16 -> bit shift]\n"
                    << "    {\n"
                    << "        .reg .b32 %_bt;\n"
                    << "        cvt.u32.u16 %_bt, " << args[1] << ";\n"
                    << "        shl.b32 %_bt, %_bt, 16;\n"
                    << "        " << pred << "mov.b32 " << args[0] << ", %_bt;\n"
                    << "    }\n";
                res.stats.bf16_lowered++;
                continue;
            }
        }

        // 13. Ampere sm_80+ cvt.rn.bf16.f32 -> RNE bit shift
        if (std::regex_match(line, m, re_cvt_bf16_f32)) {
            auto args = split_args(m[1].str());
            if (args.size() == 2) {
                oss << "    // [ptx_down cvt.rn.bf16.f32 -> RNE bit shift]\n"
                    << "    {\n"
                    << "        .reg .b32 %_bt, %_blsb, %_brnd;\n"
                    << "        mov.b32 %_bt, " << args[1] << ";\n"
                    << "        shr.u32 %_blsb, %_bt, 16;\n"
                    << "        and.b32 %_blsb, %_blsb, 1;\n"
                    << "        add.u32 %_brnd, %_blsb, 0x7FFF;\n"
                    << "        add.u32 %_bt, %_bt, %_brnd;\n"
                    << "        shr.u32 %_bt, %_bt, 16;\n"
                    << "        " << pred << "cvt.u16.u32 " << args[0] << ", %_bt;\n"
                    << "    }\n";
                res.stats.bf16_lowered++;
                continue;
            }
        }

        // 14. Tensor Core WMMA detection
        if (line.rfind("wmma.", 0) == 0 || line.rfind("mma.sync.", 0) == 0) {
            res.stats.wmma_detected++;
            oss << "    // [ptx_down WARNING: WMMA/MMA Tensor Core op — route GEMM via kepler_cublas]\n";
            continue;
        }

        if (!pred.empty()) oss << "    " << pred << line << "\n";
        else               oss << "    " << line << "\n";
    }

    res.ptx_sm30 = oss.str();
    res.stats.success = (res.stats.wmma_detected == 0);
    if (res.stats.wmma_detected > 0) {
        res.stats.diagnostics = "WMMA/MMA Tensor Core ops detected; route GEMM through kepler_cublas / torch_kepler SMX64.";
    }
    return res;
}

} // namespace kepler
