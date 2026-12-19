#pragma once

#include "kepler/hal.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace kepler {

struct FrameGenConfig {
    int compute_device = 1;       // Default: GK104 Die 1 (leaves Die 0 100% free for game rendering!)
    int width = 1600;
    int height = 900;
    float cas_strength = 0.25f;   // Contrast-adaptive sharpening [0.0 .. 1.0]
    float occlusion_thresh = 0.16f;
    bool use_pinned_staging = true;
};

struct FrameGenStats {
    double upload_ms = 0.0;
    double pyramid_ms = 0.0;
    double flow_ms = 0.0;
    double warp_ms = 0.0;
    double download_ms = 0.0;
    double total_gpu_ms = 0.0;
    size_t die1_vram_bytes = 0;
    int die0_temp_c = -1;
    int die1_temp_c = -1;
    uint64_t frames_generated = 0;
};

// Scratch-built Dual-Die PTX 5.0 (sm_30) Hierarchical Optical-Flow Frame Generator
class OpticalFlowEngine {
public:
    explicit OpticalFlowEngine(const FrameGenConfig& cfg);
    ~OpticalFlowEngine();

    OpticalFlowEngine(const OpticalFlowEngine&) = delete;
    OpticalFlowEngine& operator=(const OpticalFlowEngine&) = delete;

    // Upload a newly captured BGRA8 frame from host/DXGI into Die 1 VRAM ring buffer
    void push_frame_bgra(const uint8_t* bgra, int row_pitch_bytes);

    // Run 4-level hierarchical optical flow + occlusion-aware bidirectional synthesis on Die 1
    // Writes synthesized BGRA8 frame at time t = alpha (default 0.5) to out_bgra
    FrameGenStats synthesize_midpoint(uint8_t* out_bgra, int out_pitch_bytes, float alpha = 0.5f);

    // GPU-only timing path (no host PCIe copy) for pure GK104 Die 1 compute profiling
    FrameGenStats synthesize_gpu_only(float alpha = 0.5f);

    // Read back synthesized frame + flow field (for automated PSNR / EPE quality verification)
    void download_last_output(uint8_t* out_bgra, int out_pitch_bytes);
    void download_flow_l0(float* out_vx, float* out_vy);

    int compute_device() const { return dev_; }
    size_t allocated_vram_bytes() const { return total_vram_bytes_; }
    bool has_pair() const { return frame_count_ >= 2; }

private:
    void compile_kernels();
    void allocate_buffers();
    void release_buffers();
    void build_pyramid(int slot);

    FrameGenConfig cfg_;
    int dev_ = 0;
    CUmodule mod_ = nullptr;
    CUfunction fn_bgra_to_luma_ = nullptr;
    CUfunction fn_downsample_2x_ = nullptr;
    CUfunction fn_flow_match_ = nullptr;
    CUfunction fn_flow_smooth_ = nullptr;
    CUfunction fn_bidir_warp_ = nullptr;

    static constexpr int kLevels = 4; // L0 (1x), L1 (1/2), L2 (1/4), L3 (1/8)
    int lw_[kLevels]{};
    int lh_[kLevels]{};

    // Double-buffered BGRA frames & 4-level luma pyramids resident in Die 1 VRAM
    CUdeviceptr d_bgra_[2]{0, 0};
    CUdeviceptr d_out_bgra_ = 0;
    CUdeviceptr d_pyr_[2][kLevels]{};

    // Multi-scale flow fields (x, y) ping-pong + smoothed L0 flow
    CUdeviceptr d_flow_x_[2]{0, 0};
    CUdeviceptr d_flow_y_[2]{0, 0};
    CUdeviceptr d_flow_smooth_x_ = 0;
    CUdeviceptr d_flow_smooth_y_ = 0;

    // Temporal ring archive in Die 1 VRAM (stores recent frame history for smooth pacing)
    static constexpr int kRingSlots = 8;
    CUdeviceptr d_ring_[kRingSlots]{};

    // Portable pinned host buffers for high-speed PCIe 3.0 x16 transfers
    void* h_stage_in_ = nullptr;
    void* h_stage_out_ = nullptr;
    size_t frame_bytes_ = 0;
    size_t total_vram_bytes_ = 0;

    int cur_slot_ = 0;
    uint64_t frame_count_ = 0;
    uint64_t gen_count_ = 0;
};

} // namespace kepler
