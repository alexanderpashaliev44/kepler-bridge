#include "kepler/framegen.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace kepler;

namespace {

// Render a rich Minecraft/textured-block scene shifted by (ox, oy) so we have exact t=0, t=0.5 (GT), t=1.0!
void render_textured_scene(std::vector<uint8_t>& buf, int W, int H, float ox, float oy) {
    buf.resize(size_t(W) * H * 4);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float wx = float(x) - ox;
            float wy = float(y) - oy;
            int bx = static_cast<int>(std::floor(wx / 32.0f));
            int by = static_cast<int>(std::floor(wy / 32.0f));
            float fx = wx - bx * 32.0f;
            float fy = wy - by * 32.0f;

            // Voxel-style multi-frequency texture (distinct edges + gradients for optical flow!)
            uint32_t h = static_cast<uint32_t>(bx * 73856093 ^ by * 19349663);
            float base_r = 45.0f + float((h >> 0) & 0x7F);
            float base_g = 60.0f + float((h >> 7) & 0x7F);
            float base_b = 50.0f + float((h >> 14) & 0x7F);
            float shade = 0.75f + 0.25f * std::sin(fx * 0.25f) * std::cos(fy * 0.25f);
            if (fx < 2.0f || fy < 2.0f) shade *= 0.55f; // Crisp block borders

            size_t idx = (size_t(y) * W + x) * 4;
            buf[idx + 0] = static_cast<uint8_t>(std::clamp(base_b * shade, 0.0f, 255.0f));
            buf[idx + 1] = static_cast<uint8_t>(std::clamp(base_g * shade, 0.0f, 255.0f));
            buf[idx + 2] = static_cast<uint8_t>(std::clamp(base_r * shade, 0.0f, 255.0f));
            buf[idx + 3] = 255;
        }
    }
}

double compute_psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int W, int H, int border = 32) {
    double mse = 0.0;
    size_t cnt = 0;
    for (int y = border; y < H - border; ++y) {
        for (int x = border; x < W - border; ++x) {
            size_t i = (size_t(y) * W + x) * 4;
            for (int c = 0; c < 3; ++c) {
                double d = double(a[i + c]) - double(b[i + c]);
                mse += d * d;
                cnt++;
            }
        }
    }
    mse /= double(cnt);
    if (mse < 1e-9) return 99.0;
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

int run_resolution_test(int W, int H, float vx_gt, float vy_gt) {
    std::printf("\n=== KeplerFG Live GK104 Die-1 Test (%dx%d | Ground-Truth Pan=(%+.1f, %+.1f) px) ===\n",
                W, H, vx_gt, vy_gt);
    FrameGenConfig cfg{};
    cfg.compute_device = 1; // Explicitly target GK104 Die 1!
    cfg.width = W;
    cfg.height = H;

    OpticalFlowEngine eng(cfg);
    std::vector<uint8_t> f0, f_gt, f1, f_out(size_t(W) * H * 4), f_naive(size_t(W) * H * 4);
    render_textured_scene(f0, W, H, 0.0f, 0.0f);
    render_textured_scene(f_gt, W, H, vx_gt * 0.5f, vy_gt * 0.5f);
    render_textured_scene(f1, W, H, vx_gt, vy_gt);

    for (size_t i = 0; i < f_naive.size(); ++i) {
        f_naive[i] = static_cast<uint8_t>((int(f0[i]) + int(f1[i])) / 2);
    }

    eng.push_frame_bgra(f0.data(), W * 4);
    eng.push_frame_bgra(f1.data(), W * 4);

    // Warmup + timed 10 iterations on GK104 Die 1
    eng.synthesize_gpu_only(0.5f);
    double sum_flow = 0.0, sum_warp = 0.0, sum_tot = 0.0;
    FrameGenStats last{};
    constexpr int kIters = 10;
    for (int it = 0; it < kIters; ++it) {
        last = eng.synthesize_gpu_only(0.5f);
        sum_flow += last.flow_ms;
        sum_warp += last.warp_ms;
        sum_tot += last.total_gpu_ms;
    }
    eng.download_last_output(f_out.data(), W * 4);

    // Check interior optical flow accuracy (Endpoint Error in pixels)
    const int gw = (W + 3) / 4, gh = (H + 3) / 4;
    std::vector<float> fx(size_t(gw) * gh), fy(size_t(gw) * gh);
    eng.download_flow_l0(fx.data(), fy.data());
    double epe_sum = 0.0;
    size_t epe_cnt = 0;
    for (int gy = 10; gy < gh - 10; ++gy) {
        for (int gx = 10; gx < gw - 10; ++gx) {
            double dx = double(fx[size_t(gy) * gw + gx]) - vx_gt;
            double dy = double(fy[size_t(gy) * gw + gx]) - vy_gt;
            epe_sum += std::sqrt(dx * dx + dy * dy);
            epe_cnt++;
        }
    }
    const double mean_epe = epe_sum / double(epe_cnt);
    const double psnr_naive = compute_psnr(f_naive, f_gt, W, H);
    const double psnr_fg = compute_psnr(f_out, f_gt, W, H);
    const double avg_ms = sum_tot / kIters;
    const double max_fps = 1000.0 / avg_ms;

    std::printf("  Compute Device : GK104 Die %d | Die 1 VRAM = %.1f MiB | Temps: Die0=%dC Die1=%dC\n",
                eng.compute_device(), eng.allocated_vram_bytes() / (1024.0 * 1024.0),
                last.die0_temp_c, last.die1_temp_c);
    std::printf("  Die-1 Latency  : Flow=%.2f ms + Warp=%.2f ms = %.2f ms/frame (%.1f max synth FPS!)\n",
                sum_flow / kIters, sum_warp / kIters, avg_ms, max_fps);
    std::printf("  Flow Accuracy  : Mean EPE = %.3f px (on %.1f px camera motion)\n",
                mean_epe, std::hypot(vx_gt, vy_gt));
    std::printf("  Frame Quality  : Naive Blend = %.2f dB | KeplerFG Motion-Comp = %.2f dB (+%.2f dB GAIN!)\n",
                psnr_naive, psnr_fg, psnr_fg - psnr_naive);

    if (mean_epe > 1.5 || psnr_fg < psnr_naive + 6.0) {
        std::fprintf(stderr, "[FAIL] KeplerFG quality gate failed (EPE=%.3f, PSNR=%.2f vs naive %.2f)\n",
                     mean_epe, psnr_fg, psnr_naive);
        return 1;
    }
    std::printf("[PASS] KeplerFG %dx%d verified on live GK104 Die 1!\n", W, H);
    return 0;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int rc = 0;
    try {
        rc |= run_resolution_test(1600, 900, 14.0f, -6.0f);  // Boss's exact Dell monitor resolution!
        rc |= run_resolution_test(1920, 1080, 16.0f, 8.0f);  // Standard 1080p benchmark!
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    std::printf("\n=============================================\n");
    std::printf("KEPLERFG DUAL-DIE FRAME-GEN SUITE: %s\n", rc == 0 ? "ALL PASSED" : "FAILED");
    return rc;
}
