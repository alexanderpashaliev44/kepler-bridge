// ============================================================================
// KeplerFG — Live Dual-Die Optical-Flow 2x Frame Generator for Minecraft / Any Game
//   - Game renders on GK104 Die 0 (4 GB VRAM) -> displayed on Quadro 2000 monitor
//   - DXGI 1.2 IDXGIOutputDuplication captures frames (<1 ms) from chosen monitor
//   - GK104 Die 1 (1,536 CUDA cores + 4 GB VRAM) runs PTX 5.0 4-level optical flow
//     + occlusion-aware midpoint frame synthesis in real time
//   - Click-through borderless D3D11 Flip-Model overlay (WDA_EXCLUDEFROMCAPTURE)
//     presents [Generated Frame t+0.5, Real Frame t+1] for 2x perceived FPS!
// ============================================================================
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "kepler/framegen.hpp"

#include <d3d11.h>
#include <dxgi1_2.h>
#include <windows.h>
#include <wrl/client.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

std::atomic<bool> g_running{true};

BOOL WINAPI ctrl_handler(DWORD) {
    g_running = false;
    return TRUE;
}

LRESULT CALLBACK overlay_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_DESTROY || msg == WM_CLOSE) {
        g_running = false;
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// Minimal DXGI 1.2 + D3D11 Capture & Flip-Model Overlay Pipeline
int run_live_overlay(int monitor_idx, int compute_dev, int max_seconds) {
    SetConsoleCtrlHandler(ctrl_handler, TRUE);

    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        std::fprintf(stderr, "[KeplerFG] CreateDXGIFactory1 failed\n");
        return 1;
    }

    // Locate the display adapter owning the requested monitor output (Quadro 2000)
    ComPtr<IDXGIAdapter1> cap_adapter;
    ComPtr<IDXGIOutput> cap_output;
    DXGI_OUTPUT_DESC out_desc{};
    int found_idx = 0;
    for (UINT a = 0; ; ++a) {
        ComPtr<IDXGIAdapter1> ad;
        if (factory->EnumAdapters1(a, &ad) == DXGI_ERROR_NOT_FOUND) break;
        for (UINT o = 0; ; ++o) {
            ComPtr<IDXGIOutput> out;
            if (ad->EnumOutputs(o, &out) == DXGI_ERROR_NOT_FOUND) break;
            if (found_idx == monitor_idx) {
                cap_adapter = ad;
                cap_output = out;
                out->GetDesc(&out_desc);
                break;
            }
            found_idx++;
        }
        if (cap_output) break;
    }
    if (!cap_output) {
        std::fprintf(stderr, "[KeplerFG] Monitor index %d not found\n", monitor_idx);
        return 1;
    }

    const int x0 = out_desc.DesktopCoordinates.left;
    const int y0 = out_desc.DesktopCoordinates.top;
    const int W = out_desc.DesktopCoordinates.right - x0;
    const int H = out_desc.DesktopCoordinates.bottom - y0;
    std::printf("[KeplerFG] Monitor %d: %dx%d at (%d,%d) | Offloading Optical Flow to GK104 Die %d\n",
                monitor_idx, W, H, x0, y0, compute_dev);

    ComPtr<ID3D11Device> d3d_dev;
    ComPtr<ID3D11DeviceContext> d3d_ctx;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    if (FAILED(D3D11CreateDevice(cap_adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                                 D3D11_CREATE_DEVICE_BGRA_SUPPORT, &fl, 1, D3D11_SDK_VERSION,
                                 &d3d_dev, nullptr, &d3d_ctx))) {
        std::fprintf(stderr, "[KeplerFG] D3D11CreateDevice failed\n");
        return 1;
    }

    ComPtr<IDXGIOutput1> out1;
    cap_output.As(&out1);
    ComPtr<IDXGIOutputDuplication> dup;
    if (FAILED(out1->DuplicateOutput(d3d_dev.Get(), &dup))) {
        std::fprintf(stderr, "[KeplerFG] DuplicateOutput failed (close other capture apps or run in same session)\n");
        return 1;
    }

    // Create click-through borderless topmost overlay excluded from capture (zero feedback loop!)
    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = overlay_wndproc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"KeplerFGOverlayClass";
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE,
        wc.lpszClassName, L"KeplerFG Dual-Die 2x FrameGen",
        WS_POPUP, x0, y0, W, H, nullptr, nullptr, wc.hInstance, nullptr);
    SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA);
    // WDA_EXCLUDEFROMCAPTURE = 0x11 (Windows 10 2004+ -> prevents DXGI Duplication capturing overlay!)
    SetWindowDisplayAffinity(hwnd, 0x00000011);
    ShowWindow(hwnd, SW_SHOWNOACTIVATE);

    ComPtr<IDXGIFactory2> fac2;
    factory.As(&fac2);
    DXGI_SWAP_CHAIN_DESC1 scd{};
    scd.Width = W;
    scd.Height = H;
    scd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    scd.SampleDesc.Count = 1;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = 2;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    ComPtr<IDXGISwapChain1> swapchain;
    if (FAILED(fac2->CreateSwapChainForHwnd(d3d_dev.Get(), hwnd, &scd, nullptr, nullptr, &swapchain))) {
        std::fprintf(stderr, "[KeplerFG] CreateSwapChainForHwnd failed\n");
        DestroyWindow(hwnd);
        return 1;
    }

    // Staging textures for capture readback & synthesized frame upload
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W; td.Height = H; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_STAGING; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> cap_staging;
    d3d_dev->CreateTexture2D(&td, nullptr, &cap_staging);

    D3D11_TEXTURE2D_DESC ud = td;
    ud.Usage = D3D11_USAGE_DEFAULT; ud.CPUAccessFlags = 0; ud.BindFlags = 0;
    ComPtr<ID3D11Texture2D> upload_tex;
    d3d_dev->CreateTexture2D(&ud, nullptr, &upload_tex);

    kepler::FrameGenConfig fg_cfg{};
    fg_cfg.compute_device = compute_dev;
    fg_cfg.width = W;
    fg_cfg.height = H;
    kepler::OpticalFlowEngine engine(fg_cfg);
    std::printf("[KeplerFG] Engine ready on GK104 Die %d | Die 1 VRAM allocated: %.1f MiB\n",
                engine.compute_device(), engine.allocated_vram_bytes() / (1024.0 * 1024.0));
    std::printf("[KeplerFG] Press Ctrl+C in console to stop.\n");

    std::vector<uint8_t> synth_buf(size_t(W) * H * 4);
    auto t_start = std::chrono::steady_clock::now();
    auto t_report = t_start;
    uint64_t real_frames = 0, gen_frames = 0;

    while (g_running) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (max_seconds > 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= max_seconds) break;
        }

        DXGI_OUTDUPL_FRAME_INFO fi{};
        ComPtr<IDXGIResource> res;
        HRESULT hr = dup->AcquireNextFrame(16, &fi, &res);
        if (hr == DXGI_ERROR_WAIT_TIMEOUT) continue;
        if (FAILED(hr)) break;

        ComPtr<ID3D11Texture2D> tex;
        res.As(&tex);
        d3d_ctx->CopyResource(cap_staging.Get(), tex.Get());
        dup->ReleaseFrame();

        D3D11_MAPPED_SUBRESOURCE map{};
        if (SUCCEEDED(d3d_ctx->Map(cap_staging.Get(), 0, D3D11_MAP_READ, 0, &map))) {
            engine.push_frame_bgra(static_cast<const uint8_t*>(map.pData), map.RowPitch);
            real_frames++;

            if (engine.has_pair()) {
                auto st = engine.synthesize_midpoint(synth_buf.data(), W * 4, 0.5f);
                gen_frames++;

                // Present generated midpoint frame first, then real frame -> 2x perceived FPS!
                ComPtr<ID3D11Texture2D> bb;
                swapchain->GetBuffer(0, IID_PPV_ARGS(&bb));
                d3d_ctx->UpdateSubresource(bb.Get(), 0, nullptr, synth_buf.data(), W * 4, 0);
                swapchain->Present(0, 0);

                swapchain->GetBuffer(0, IID_PPV_ARGS(&bb));
                d3d_ctx->UpdateSubresource(bb.Get(), 0, nullptr, map.pData, map.RowPitch, 0);
                swapchain->Present(0, 0);

                auto now = std::chrono::steady_clock::now();
                double rep_dt = std::chrono::duration<double>(now - t_report).count();
                if (rep_dt >= 1.0) {
                    std::printf("[KeplerFG] Game=%.1f FPS -> Output=%.1f FPS (2x) | Die1 Flow=%.2f ms Warp=%.2f ms Total=%.2f ms | T0=%dC T1=%dC\n",
                                real_frames / rep_dt, (real_frames + gen_frames) / rep_dt,
                                st.flow_ms, st.warp_ms, st.total_gpu_ms, st.die0_temp_c, st.die1_temp_c);
                    real_frames = 0; gen_frames = 0; t_report = now;
                }
            }
            d3d_ctx->Unmap(cap_staging.Get(), 0);
        }
    }

    DestroyWindow(hwnd);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    int monitor_idx = 0;
    int compute_dev = 1;
    int max_seconds = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--monitor" && i + 1 < argc) monitor_idx = std::atoi(argv[++i]);
        else if (a == "--device" && i + 1 < argc) compute_dev = std::atoi(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) max_seconds = std::atoi(argv[++i]);
        else if (a == "--help") {
            std::printf("KeplerFG — Dual-Die PTX 5.0 Optical-Flow 2x Frame Generator\n"
                        "Usage: kepler_fg.exe [--monitor 0|1] [--device 1] [--seconds 0]\n");
            return 0;
        }
    }
    return run_live_overlay(monitor_idx, compute_dev, max_seconds);
}
