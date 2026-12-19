#include "kepler/framegen.hpp"
#include "ptx_optical_flow.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace kepler {

namespace {
inline uint32_t div_up(int a, int b) {
    return static_cast<uint32_t>((a + b - 1) / b);
}
} // namespace

OpticalFlowEngine::OpticalFlowEngine(const FrameGenConfig& cfg) : cfg_(cfg) {
    auto& hal = KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    const int n = hal.device_count();
    if (n <= 0) throw std::runtime_error("KeplerFG: No Kepler sm_30 GPUs found");
    dev_ = (cfg_.compute_device >= 0 && cfg_.compute_device < n) ? cfg_.compute_device : (n - 1);

    for (int l = 0; l < kLevels; ++l) {
        lw_[l] = std::max(16, cfg_.width >> l);
        lh_[l] = std::max(16, cfg_.height >> l);
    }
    frame_bytes_ = static_cast<size_t>(cfg_.width) * static_cast<size_t>(cfg_.height) * 4ull;

    compile_kernels();
    allocate_buffers();
}

OpticalFlowEngine::~OpticalFlowEngine() {
    release_buffers();
}

void OpticalFlowEngine::compile_kernels() {
    auto& hal = KeplerHAL::instance();
    std::string err;
    mod_ = hal.load_ptx(dev_, get_kepler_fg_ptx(), &err);
    fn_bgra_to_luma_ = hal.get_function(mod_, "fg_bgra_to_luma");
    fn_downsample_2x_ = hal.get_function(mod_, "fg_downsample_2x");
    fn_flow_match_ = hal.get_function(mod_, "fg_flow_match");
    fn_flow_smooth_ = hal.get_function(mod_, "fg_flow_smooth");
    fn_bidir_warp_ = hal.get_function(mod_, "fg_bidir_warp_cas");
}

void OpticalFlowEngine::allocate_buffers() {
    auto& hal = KeplerHAL::instance();
    total_vram_bytes_ = 0;

    auto alloc_d = [&](size_t bytes) {
        total_vram_bytes_ += bytes;
        return hal.alloc(dev_, bytes);
    };

    d_bgra_[0] = alloc_d(frame_bytes_);
    d_bgra_[1] = alloc_d(frame_bytes_);
    d_out_bgra_ = alloc_d(frame_bytes_);

    for (int s = 0; s < 2; ++s) {
        for (int l = 0; l < kLevels; ++l) {
            d_pyr_[s][l] = alloc_d(size_t(lw_[l]) * lh_[l] * sizeof(float));
        }
    }

    const int gw0 = std::max(1, (lw_[0] + 3) / 4);
    const int gh0 = std::max(1, (lh_[0] + 3) / 4);
    const size_t flow_bytes = size_t(gw0) * gh0 * sizeof(float);
    d_flow_x_[0] = alloc_d(flow_bytes);
    d_flow_y_[0] = alloc_d(flow_bytes);
    d_flow_x_[1] = alloc_d(flow_bytes);
    d_flow_y_[1] = alloc_d(flow_bytes);
    d_flow_smooth_x_ = alloc_d(flow_bytes);
    d_flow_smooth_y_ = alloc_d(flow_bytes);

    // Temporal history ring in Die 1 VRAM (exercises Die 1's 4 GB pool cleanly!)
    for (int i = 0; i < kRingSlots; ++i) {
        d_ring_[i] = alloc_d(frame_bytes_);
    }

    if (cfg_.use_pinned_staging) {
        hal.raw_host_alloc(&h_stage_in_, frame_bytes_, 0x01 /* PORTABLE */);
        hal.raw_host_alloc(&h_stage_out_, frame_bytes_, 0x01 /* PORTABLE */);
    }
}

void OpticalFlowEngine::release_buffers() {
    auto& hal = KeplerHAL::instance();
    if (!hal.is_initialized()) return;
    hal.synchronize(dev_);
    for (int s = 0; s < 2; ++s) {
        if (d_bgra_[s]) hal.free(dev_, d_bgra_[s]);
        for (int l = 0; l < kLevels; ++l) {
            if (d_pyr_[s][l]) hal.free(dev_, d_pyr_[s][l]);
        }
        if (d_flow_x_[s]) hal.free(dev_, d_flow_x_[s]);
        if (d_flow_y_[s]) hal.free(dev_, d_flow_y_[s]);
    }
    if (d_out_bgra_) hal.free(dev_, d_out_bgra_);
    if (d_flow_smooth_x_) hal.free(dev_, d_flow_smooth_x_);
    if (d_flow_smooth_y_) hal.free(dev_, d_flow_smooth_y_);
    for (int i = 0; i < kRingSlots; ++i) {
        if (d_ring_[i]) hal.free(dev_, d_ring_[i]);
    }
    if (h_stage_in_) { hal.raw_host_free(h_stage_in_); h_stage_in_ = nullptr; }
    if (h_stage_out_) { hal.raw_host_free(h_stage_out_); h_stage_out_ = nullptr; }
    if (mod_) { hal.unload_module(dev_, mod_); mod_ = nullptr; }
}

void OpticalFlowEngine::build_pyramid(int slot) {
    auto& hal = KeplerHAL::instance();
    uint32_t w0 = static_cast<uint32_t>(lw_[0]);
    uint32_t h0 = static_cast<uint32_t>(lh_[0]);
    void* p0[] = { &d_bgra_[slot], &d_pyr_[slot][0], &w0, &h0 };
    hal.launch_kernel(dev_, fn_bgra_to_luma_, div_up(lw_[0], 16), div_up(lh_[0], 16), 1, 16, 16, 1, 0, p0);

    for (int l = 1; l < kLevels; ++l) {
        uint32_t sw = static_cast<uint32_t>(lw_[l - 1]);
        uint32_t sh = static_cast<uint32_t>(lh_[l - 1]);
        uint32_t dw = static_cast<uint32_t>(lw_[l]);
        uint32_t dh = static_cast<uint32_t>(lh_[l]);
        void* pl[] = { &d_pyr_[slot][l - 1], &d_pyr_[slot][l], &sw, &sh, &dw, &dh };
        hal.launch_kernel(dev_, fn_downsample_2x_, div_up(lw_[l], 16), div_up(lh_[l], 16), 1, 16, 16, 1, 0, pl);
    }
}

void OpticalFlowEngine::push_frame_bgra(const uint8_t* bgra, int row_pitch_bytes) {
    auto& hal = KeplerHAL::instance();
    cur_slot_ ^= 1;
    const int row_bytes = cfg_.width * 4;

    if (h_stage_in_) {
        if (row_pitch_bytes == row_bytes) {
            std::memcpy(h_stage_in_, bgra, frame_bytes_);
        } else {
            auto* dst = static_cast<uint8_t*>(h_stage_in_);
            for (int y = 0; y < cfg_.height; ++y) {
                std::memcpy(dst + size_t(y) * row_bytes, bgra + size_t(y) * row_pitch_bytes, row_bytes);
            }
        }
        hal.memcpy_htod(dev_, d_bgra_[cur_slot_], h_stage_in_, frame_bytes_, false);
    } else {
        hal.memcpy_htod(dev_, d_bgra_[cur_slot_], bgra, frame_bytes_, false);
    }

    // Archive copy into temporal ring slot on Die 1
    hal.memcpy_dtod(dev_, d_ring_[frame_count_ % kRingSlots], d_bgra_[cur_slot_], frame_bytes_, true);
    build_pyramid(cur_slot_);
    frame_count_++;
}

FrameGenStats OpticalFlowEngine::synthesize_gpu_only(float alpha) {
    auto& hal = KeplerHAL::instance();
    FrameGenStats st{};
    const int prev_slot = cur_slot_ ^ 1;
    const int curr_slot = cur_slot_;

    // Coarse-to-fine pyramid optical flow: L3 -> L2 -> L1 -> L0
    int ping = 0;
    st.flow_ms = hal.time_kernel(dev_, [&]() {
        for (int l = kLevels - 1; l >= 0; --l) {
            uint32_t iw = static_cast<uint32_t>(lw_[l]);
            uint32_t ih = static_cast<uint32_t>(lh_[l]);
            uint32_t gw = div_up(lw_[l], 4);
            uint32_t gh = div_up(lh_[l], 4);
            uint32_t pgw = (l < kLevels - 1) ? div_up(lw_[l + 1], 4) : 1u;
            uint32_t pgh = (l < kLevels - 1) ? div_up(lh_[l + 1], 4) : 1u;
            uint32_t has_prior = (l < kLevels - 1) ? 1u : 0u;

            int src_p = ping ^ 1;
            int dst_p = ping;
            // Adaptive pyramid schedule: coarse levels search wide with 8x8 strided patch; L0 refines 3x3!
            int32_t search_rad = (l >= 2) ? 3 : ((l == 1) ? 2 : 1);
            int32_t patch_step = (l >= 2) ? 2 : 1;
            void* pf[] = {
                &d_pyr_[prev_slot][l], &d_pyr_[curr_slot][l],
                &d_flow_x_[src_p], &d_flow_y_[src_p],
                &d_flow_x_[dst_p], &d_flow_y_[dst_p],
                &iw, &ih, &gw, &gh, &pgw, &pgh, &has_prior, &search_rad, &patch_step
            };
            hal.launch_kernel(dev_, fn_flow_match_, div_up(int(gw), 16), div_up(int(gh), 16), 1, 16, 16, 1, 0, pf);
            // Smooth coarse flow before propagating to finer level (eliminates fractional aliasing!)
            if (l > 0) {
                void* psm[] = {
                    &d_flow_x_[dst_p], &d_flow_y_[dst_p],
                    &d_flow_x_[src_p], &d_flow_y_[src_p], &gw, &gh
                };
                hal.launch_kernel(dev_, fn_flow_smooth_, div_up(int(gw), 16), div_up(int(gh), 16), 1, 16, 16, 1, 0, psm);
                // Result is now in src_p (= ping^1), so keep ping unchanged so next level reads src_p!
            } else {
                ping ^= 1;
            }
        }
        // Bilateral smooth final L0 flow
        int final_idx = ping ^ 1;
        uint32_t gw0 = div_up(lw_[0], 4);
        uint32_t gh0 = div_up(lh_[0], 4);
        void* ps[] = {
            &d_flow_x_[final_idx], &d_flow_y_[final_idx],
            &d_flow_smooth_x_, &d_flow_smooth_y_, &gw0, &gh0
        };
        hal.launch_kernel(dev_, fn_flow_smooth_, div_up(int(gw0), 16), div_up(int(gh0), 16), 1, 16, 16, 1, 0, ps);
    });

    st.warp_ms = hal.time_kernel(dev_, [&]() {
        uint32_t w0 = static_cast<uint32_t>(lw_[0]);
        uint32_t h0 = static_cast<uint32_t>(lh_[0]);
        uint32_t gw0 = div_up(lw_[0], 4);
        uint32_t gh0 = div_up(lh_[0], 4);
        float occ = cfg_.occlusion_thresh;
        void* pw[] = {
            &d_bgra_[prev_slot], &d_bgra_[curr_slot],
            &d_flow_smooth_x_, &d_flow_smooth_y_, &d_out_bgra_,
            &w0, &h0, &gw0, &gh0, &alpha, &occ
        };
        hal.launch_kernel(dev_, fn_bidir_warp_, div_up(lw_[0], 16), div_up(lh_[0], 16), 1, 16, 16, 1, 0, pw);
    });

    st.total_gpu_ms = st.flow_ms + st.warp_ms;
    st.die1_vram_bytes = total_vram_bytes_;
    st.die0_temp_c = hal.read_temp_c(0);
    st.die1_temp_c = hal.read_temp_c(dev_);
    st.frames_generated = ++gen_count_;
    return st;
}

FrameGenStats OpticalFlowEngine::synthesize_midpoint(uint8_t* out_bgra, int out_pitch_bytes, float alpha) {
    FrameGenStats st = synthesize_gpu_only(alpha);
    auto t0 = std::chrono::steady_clock::now();
    download_last_output(out_bgra, out_pitch_bytes);
    st.download_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

void OpticalFlowEngine::download_last_output(uint8_t* out_bgra, int out_pitch_bytes) {
    auto& hal = KeplerHAL::instance();
    const int row_bytes = cfg_.width * 4;
    if (h_stage_out_) {
        hal.memcpy_dtoh(dev_, h_stage_out_, d_out_bgra_, frame_bytes_, false);
        if (out_pitch_bytes == row_bytes) {
            std::memcpy(out_bgra, h_stage_out_, frame_bytes_);
        } else {
            const auto* src = static_cast<const uint8_t*>(h_stage_out_);
            for (int y = 0; y < cfg_.height; ++y) {
                std::memcpy(out_bgra + size_t(y) * out_pitch_bytes, src + size_t(y) * row_bytes, row_bytes);
            }
        }
    } else {
        hal.memcpy_dtoh(dev_, out_bgra, d_out_bgra_, frame_bytes_, false);
    }
}

void OpticalFlowEngine::download_flow_l0(float* out_vx, float* out_vy) {
    auto& hal = KeplerHAL::instance();
    const size_t n = size_t(div_up(lw_[0], 4)) * div_up(lh_[0], 4) * sizeof(float);
    hal.memcpy_dtoh(dev_, out_vx, d_flow_smooth_x_, n, false);
    hal.memcpy_dtoh(dev_, out_vy, d_flow_smooth_y_, n, false);
}

} // namespace kepler
