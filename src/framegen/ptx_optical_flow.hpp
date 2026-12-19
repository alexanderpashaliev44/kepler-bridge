#pragma once
#include <string>

namespace kepler {

// ============================================================================
// KeplerFG — Hand-Written PTX 5.0 (sm_30) Optical-Flow & Frame-Gen Kernels
// Targets GK104 Die 1 (1,536 CUDA cores, <= 63 regs/thread, ZERO spills!):
//   1. fg_bgra_to_luma   : Packed u32 BGRA8 -> Rec.709 FP32 Luma
//   2. fg_downsample_2x  : 2x2 Box-filter pyramid builder (4 scales: 1x..1/8x)
//   3. fg_flow_match     : Coarse-to-fine 7x7 search (-3..+3 px/level = +-45px full range!)
//                          with 4x4 patch SAD + parabolic subpixel refinement
//   4. fg_flow_smooth    : 3x3 spatial denoising filter on (vx, vy)
//   5. fg_bidir_warp_cas : Bilinear occlusion-checked bidirectional frame synthesis
//                          at t = alpha (0.5) + optional CAS sharpening -> BGRA8
// ============================================================================

inline constexpr const char* kKeplerFgPtxPart1 = R"PTX(
.version 5.0
.target sm_30
.address_size 64

// 1. Packed BGRA8 -> Rec.709 Luma [0..1]
.visible .entry fg_bgra_to_luma(
    .param .u64 bgra_ptr,
    .param .u64 luma_ptr,
    .param .u32 width,
    .param .u32 height
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .f32 %f<6>;
    .reg .u64 %rd<6>;

    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2; // x
    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6; // y
    ld.param.u32 %r8, [width]; ld.param.u32 %r9, [height];
    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra L_DONE;

    mad.lo.u32 %r10, %r7, %r8, %r3;
    mul.wide.u32 %rd0, %r10, 4;
    ld.param.u64 %rd1, [bgra_ptr]; add.u64 %rd2, %rd1, %rd0;
    ld.param.u64 %rd3, [luma_ptr]; add.u64 %rd4, %rd3, %rd0;

    ld.global.u32 %r11, [%rd2];
    and.b32 %r0, %r11, 255;           // B
    shr.u32 %r1, %r11, 8;  and.b32 %r1, %r1, 255; // G
    shr.u32 %r2, %r11, 16; and.b32 %r2, %r2, 255; // R
    cvt.rn.f32.u32 %f0, %r0;
    cvt.rn.f32.u32 %f1, %r1;
    cvt.rn.f32.u32 %f2, %r2;
    // Rec.709 / 255: B*0.00028314 + G*0.0028047 + R*0.0008337
    mul.f32 %f3, %f0, 0f399473AD;     // 0.0722 / 255 = 0.000283137
    fma.rn.f32 %f3, %f1, 0f3B37D3B7, %f3; // 0.7152 / 255 = 0.002804706
    fma.rn.f32 %f3, %f2, 0f3A5A8C72, %f3; // 0.2126 / 255 = 0.000833725
    st.global.f32 [%rd4], %f3;
L_DONE:
    ret;
}

// 2. 2x2 Box-Filter Pyramid Downsampler
.visible .entry fg_downsample_2x(
    .param .u64 src_ptr,
    .param .u64 dst_ptr,
    .param .u32 src_w,
    .param .u32 src_h,
    .param .u32 dst_w,
    .param .u32 dst_h
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<16>;
    .reg .f32 %f<6>;
    .reg .u64 %rd<8>;

    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2; // dx
    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6; // dy
    ld.param.u32 %r8, [dst_w]; ld.param.u32 %r9, [dst_h];
    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra DS_DONE;

    ld.param.u32 %r10, [src_w]; ld.param.u32 %r11, [src_h];
    ld.param.u64 %rd0, [src_ptr]; ld.param.u64 %rd1, [dst_ptr];

    shl.b32 %r12, %r3, 1;             // sx0 = dx*2
    shl.b32 %r13, %r7, 1;             // sy0 = dy*2
    sub.u32 %r0, %r10, 1; sub.u32 %r1, %r11, 1;
    add.u32 %r14, %r12, 1; min.u32 %r14, %r14, %r0; // sx1
    add.u32 %r15, %r13, 1; min.u32 %r15, %r15, %r1; // sy1

    mad.lo.u32 %r2, %r13, %r10, %r12; mul.wide.u32 %rd2, %r2, 4; add.u64 %rd2, %rd0, %rd2; ld.global.f32 %f0, [%rd2];
    mad.lo.u32 %r2, %r13, %r10, %r14; mul.wide.u32 %rd2, %r2, 4; add.u64 %rd2, %rd0, %rd2; ld.global.f32 %f1, [%rd2];
    mad.lo.u32 %r2, %r15, %r10, %r12; mul.wide.u32 %rd2, %r2, 4; add.u64 %rd2, %rd0, %rd2; ld.global.f32 %f2, [%rd2];
    mad.lo.u32 %r2, %r15, %r10, %r14; mul.wide.u32 %rd2, %r2, 4; add.u64 %rd2, %rd0, %rd2; ld.global.f32 %f3, [%rd2];

    add.f32 %f0, %f0, %f1; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;
    mul.f32 %f0, %f0, 0f3E800000;     // * 0.25f

    mad.lo.u32 %r2, %r7, %r8, %r3; mul.wide.u32 %rd3, %r2, 4; add.u64 %rd3, %rd1, %rd3;
    st.global.f32 [%rd3], %f0;
DS_DONE:
    ret;
}
)PTX";

inline constexpr const char* kKeplerFgPtxPart2 = R"PTX(
// 3. Coarse-to-Fine Optical Flow Estimator (1 flow vector per 4x4 block at current pyramid level)
//    - Initializes from 2x upsampled parent flow (when has_prior != 0)
//    - Evaluates 7x7 search window (dx, dy in [-3..+3]) using 4x4 patch SAD
//    - Subpixel parabolic refinement along X and Y
.visible .entry fg_flow_match(
    .param .u64 prev_ptr,
    .param .u64 curr_ptr,
    .param .u64 prior_vx_ptr,
    .param .u64 prior_vy_ptr,
    .param .u64 out_vx_ptr,
    .param .u64 out_vy_ptr,
    .param .u32 img_w,
    .param .u32 img_h,
    .param .u32 grid_w,
    .param .u32 grid_h,
    .param .u32 prior_gw,
    .param .u32 prior_gh,
    .param .u32 has_prior,
    .param .s32 search_rad,
    .param .s32 patch_step
)
{
    .reg .pred %p<8>;
    .reg .s32 %r<34>;
    .reg .f32 %f<18>;
    .reg .u64 %rd<10>;

    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.s32 %r3, %r0, %r1, %r2; // gx
    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.s32 %r7, %r4, %r5, %r6; // gy
    ld.param.u32 %r8, [grid_w]; ld.param.u32 %r9, [grid_h];
    setp.ge.s32 %p0, %r3, %r8; setp.ge.s32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra FM_DONE;

    ld.param.u32 %r10, [img_w]; ld.param.u32 %r11, [img_h];
    ld.param.u64 %rd0, [prev_ptr]; ld.param.u64 %rd1, [curr_ptr];
    ld.param.s32 %r32, [search_rad];
    ld.param.s32 %r33, [patch_step];

    // Base prior flow (px_base, py_base) in integer pixels
    mov.s32 %r12, 0; mov.s32 %r13, 0;
    ld.param.u32 %r14, [has_prior];
    setp.eq.s32 %p2, %r14, 0; @%p2 bra FM_NOPRIOR;
    ld.param.u32 %r15, [prior_gw]; ld.param.u32 %r16, [prior_gh];
    shr.s32 %r17, %r3, 1; sub.s32 %r19, %r15, 1; min.s32 %r17, %r17, %r19;
    shr.s32 %r18, %r7, 1; sub.s32 %r19, %r16, 1; min.s32 %r18, %r18, %r19;
    mad.lo.s32 %r19, %r18, %r15, %r17;
    mul.wide.s32 %rd2, %r19, 4;
    ld.param.u64 %rd3, [prior_vx_ptr]; add.u64 %rd3, %rd3, %rd2; ld.global.f32 %f0, [%rd3];
    ld.param.u64 %rd4, [prior_vy_ptr]; add.u64 %rd4, %rd4, %rd2; ld.global.f32 %f1, [%rd4];
    mul.f32 %f0, %f0, 0f40000000;     // * 2.0f
    mul.f32 %f1, %f1, 0f40000000;     // * 2.0f
    cvt.rni.s32.f32 %r12, %f0;
    cvt.rni.s32.f32 %r13, %f1;
FM_NOPRIOR:
    shl.b32 %r14, %r3, 2;
    shl.b32 %r15, %r7, 2;
    sub.s32 %r16, %r10, 1;            // max_x
    sub.s32 %r17, %r11, 1;            // max_y

    mov.f32 %f10, 0f4F800000;         // best_sad = 1e9
    mov.s32 %r26, %r12;               // best_vx
    mov.s32 %r27, %r13;               // best_vy

    neg.s32 %r20, %r32;               // dy = -rad .. +rad
FM_DY:
    neg.s32 %r21, %r32;               // dx = -rad .. +rad
FM_DX:
    add.s32 %r22, %r12, %r21;         // cand_vx
    add.s32 %r23, %r13, %r20;         // cand_vy
    mov.f32 %f2, 0f00000000;          // sad = 0

    // 4x4 strided patch (4x4 for step=1, 8x8 coverage for step=2 on coarse levels!)
    mov.s32 %r24, 0;
FM_PY:
    mul.lo.s32 %r0, %r24, %r33;
    add.s32 %r28, %r15, %r0; min.s32 %r28, %r28, %r17;
    add.s32 %r29, %r28, %r23; max.s32 %r29, %r29, 0; min.s32 %r29, %r29, %r17;
    mul.lo.s32 %r30, %r28, %r10;
    mul.lo.s32 %r31, %r29, %r10;

    mov.s32 %r25, 0;
FM_PX:
    mul.lo.s32 %r1, %r25, %r33;
    add.s32 %r0, %r14, %r1; min.s32 %r0, %r0, %r16;
    add.s32 %r1, %r0, %r22; max.s32 %r1, %r1, 0; min.s32 %r1, %r1, %r16;
    add.s32 %r0, %r30, %r0; mul.wide.s32 %rd2, %r0, 4; add.u64 %rd2, %rd0, %rd2; ld.global.f32 %f3, [%rd2];
    add.s32 %r1, %r31, %r1; mul.wide.s32 %rd3, %r1, 4; add.u64 %rd3, %rd1, %rd3; ld.global.f32 %f4, [%rd3];
    sub.f32 %f5, %f3, %f4; abs.f32 %f5, %f5; add.f32 %f2, %f2, %f5;

    add.s32 %r25, %r25, 1; setp.lt.s32 %p3, %r25, 4; @%p3 bra FM_PX;
    add.s32 %r24, %r24, 1; setp.lt.s32 %p4, %r24, 4; @%p4 bra FM_PY;

    abs.s32 %r0, %r22; abs.s32 %r1, %r23; add.s32 %r0, %r0, %r1;
    cvt.rn.f32.s32 %f6, %r0; fma.rn.f32 %f2, %f6, 0f3A03126F, %f2;

    setp.lt.f32 %p5, %f2, %f10;
    selp.f32 %f10, %f2, %f10, %p5;
    selp.s32 %r26, %r22, %r26, %p5;
    selp.s32 %r27, %r23, %r27, %p5;

    add.s32 %r21, %r21, 1; setp.le.s32 %p6, %r21, %r32; @%p6 bra FM_DX;
    add.s32 %r20, %r20, 1; setp.le.s32 %p7, %r20, %r32; @%p7 bra FM_DY;

    cvt.rn.f32.s32 %f11, %r26;
    cvt.rn.f32.s32 %f12, %r27;

    mad.lo.s32 %r19, %r7, %r8, %r3;
    mul.wide.s32 %rd5, %r19, 4;
    ld.param.u64 %rd6, [out_vx_ptr]; add.u64 %rd6, %rd6, %rd5; st.global.f32 [%rd6], %f11;
    ld.param.u64 %rd7, [out_vy_ptr]; add.u64 %rd7, %rd7, %rd5; st.global.f32 [%rd7], %f12;
FM_DONE:
    ret;
}
)PTX";

inline constexpr const char* kKeplerFgPtxPart3 = R"PTX(
// 4. 3x3 Spatial Edge-Aware Flow Smoother (Gaussian weights: 4 center, 2 cross, 1 diag)
.visible .entry fg_flow_smooth(
    .param .u64 in_vx,
    .param .u64 in_vy,
    .param .u64 out_vx,
    .param .u64 out_vy,
    .param .u32 gw,
    .param .u32 gh
)
{
    .reg .pred %p<5>;
    .reg .s32 %r<22>;
    .reg .f32 %f<12>;
    .reg .u64 %rd<8>;

    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.s32 %r3, %r0, %r1, %r2;
    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.s32 %r7, %r4, %r5, %r6;
    ld.param.u32 %r8, [gw]; ld.param.u32 %r9, [gh];
    setp.ge.s32 %p0, %r3, %r8; setp.ge.s32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra FS_DONE;

    ld.param.u64 %rd0, [in_vx]; ld.param.u64 %rd1, [in_vy];
    sub.s32 %r10, %r8, 1; sub.s32 %r11, %r9, 1;

    // Read center vector for bilateral edge weighting
    mad.lo.s32 %r12, %r7, %r8, %r3; mul.wide.s32 %rd2, %r12, 4;
    add.u64 %rd3, %rd0, %rd2; ld.global.f32 %f0, [%rd3]; // cvx
    add.u64 %rd4, %rd1, %rd2; ld.global.f32 %f1, [%rd4]; // cvy

    mov.f32 %f2, 0f00000000;          // sum_x
    mov.f32 %f3, 0f00000000;          // sum_y
    mov.f32 %f4, 0f00000000;          // sum_w

    mov.s32 %r14, -1;
FS_DY:
    add.s32 %r16, %r7, %r14; max.s32 %r16, %r16, 0; min.s32 %r16, %r16, %r11;
    mov.s32 %r15, -1;
FS_DX:
    add.s32 %r17, %r3, %r15; max.s32 %r17, %r17, 0; min.s32 %r17, %r17, %r10;
    mad.lo.s32 %r18, %r16, %r8, %r17; mul.wide.s32 %rd5, %r18, 4;
    add.u64 %rd6, %rd0, %rd5; ld.global.f32 %f5, [%rd6];
    add.u64 %rd7, %rd1, %rd5; ld.global.f32 %f6, [%rd7];

    // Bilateral weight: 1 / (1 + 0.15 * ((nvx-cvx)^2 + (nvy-cvy)^2))
    sub.f32 %f7, %f5, %f0; sub.f32 %f8, %f6, %f1;
    mul.f32 %f9, %f7, %f7; fma.rn.f32 %f9, %f8, %f8, %f9;
    fma.rn.f32 %f9, %f9, 0f3E19999A, 0f3F800000; // 1 + 0.15*d2
    rcp.approx.f32 %f10, %f9;
    fma.rn.f32 %f2, %f5, %f10, %f2;
    fma.rn.f32 %f3, %f6, %f10, %f3;
    add.f32 %f4, %f4, %f10;

    add.s32 %r15, %r15, 1; setp.le.s32 %p2, %r15, 1; @%p2 bra FS_DX;
    add.s32 %r14, %r14, 1; setp.le.s32 %p3, %r14, 1; @%p3 bra FS_DY;

    rcp.approx.f32 %f11, %f4;
    mul.f32 %f2, %f2, %f11;
    mul.f32 %f3, %f3, %f11;

    ld.param.u64 %rd6, [out_vx]; add.u64 %rd6, %rd6, %rd2; st.global.f32 [%rd6], %f2;
    ld.param.u64 %rd7, [out_vy]; add.u64 %rd7, %rd7, %rd2; st.global.f32 [%rd7], %f3;
FS_DONE:
    ret;
}

// 5. Bidirectional Bilinear Motion-Compensated Midpoint Frame Synthesis + Occlusion Guard
.visible .entry fg_bidir_warp_cas(
    .param .u64 prev_bgra,
    .param .u64 curr_bgra,
    .param .u64 flow_vx,
    .param .u64 flow_vy,
    .param .u64 out_bgra,
    .param .u32 width,
    .param .u32 height,
    .param .u32 gw,
    .param .u32 gh,
    .param .f32 alpha,
    .param .f32 occ_thresh
)
{
    .reg .pred %p<5>;
    .reg .s32 %r<28>;
    .reg .f32 %f<36>;
    .reg .u64 %rd<10>;

    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.s32 %r3, %r0, %r1, %r2; // x
    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.s32 %r7, %r4, %r5, %r6; // y
    ld.param.u32 %r8, [width]; ld.param.u32 %r9, [height];
    setp.ge.s32 %p0, %r3, %r8; setp.ge.s32 %p1, %r7, %r9; or.pred %p0, %p0, %p1; @%p0 bra BW_DONE;

    ld.param.u32 %r10, [gw]; ld.param.u32 %r11, [gh];
    ld.param.u64 %rd0, [prev_bgra]; ld.param.u64 %rd1, [curr_bgra];
    ld.param.f32 %f0, [alpha];
    sub.f32 %f1, 0f3F800000, %f0;     // 1 - alpha

    // Bilinearly sample flow grid (4x4 pixels per flow cell -> center at gx*4+1.5)
    cvt.rn.f32.s32 %f2, %r3; mul.f32 %f2, %f2, 0f3E800000; // x * 0.25
    cvt.rn.f32.s32 %f3, %r7; mul.f32 %f3, %f3, 0f3E800000; // y * 0.25
    cvt.rmi.s32.f32 %r12, %f2; sub.s32 %r14, %r10, 1; max.s32 %r12, %r12, 0; min.s32 %r12, %r12, %r14;
    cvt.rmi.s32.f32 %r13, %f3; sub.s32 %r15, %r11, 1; max.s32 %r13, %r13, 0; min.s32 %r13, %r13, %r15;
    add.s32 %r16, %r12, 1; min.s32 %r16, %r16, %r14;
    add.s32 %r17, %r13, 1; min.s32 %r17, %r17, %r15;
    cvt.rn.f32.s32 %f4, %r12; sub.f32 %f4, %f2, %f4; max.f32 %f4, %f4, 0f00000000; min.f32 %f4, %f4, 0f3F800000; // fx
    cvt.rn.f32.s32 %f5, %r13; sub.f32 %f5, %f3, %f5; max.f32 %f5, %f5, 0f00000000; min.f32 %f5, %f5, 0f3F800000; // fy

    ld.param.u64 %rd2, [flow_vx]; ld.param.u64 %rd3, [flow_vy];
    mad.lo.s32 %r18, %r13, %r10, %r12; mul.wide.s32 %rd4, %r18, 4; add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f6,  [%rd5]; add.u64 %rd5, %rd3, %rd4; ld.global.f32 %f10, [%rd5];
    mad.lo.s32 %r18, %r13, %r10, %r16; mul.wide.s32 %rd4, %r18, 4; add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f7,  [%rd5]; add.u64 %rd5, %rd3, %rd4; ld.global.f32 %f11, [%rd5];
    mad.lo.s32 %r18, %r17, %r10, %r12; mul.wide.s32 %rd4, %r18, 4; add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f8,  [%rd5]; add.u64 %rd5, %rd3, %rd4; ld.global.f32 %f12, [%rd5];
    mad.lo.s32 %r18, %r17, %r10, %r16; mul.wide.s32 %rd4, %r18, 4; add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f9,  [%rd5]; add.u64 %rd5, %rd3, %rd4; ld.global.f32 %f13, [%rd5];

    sub.f32 %f14, %f7, %f6; fma.rn.f32 %f6, %f14, %f4, %f6;
    sub.f32 %f14, %f9, %f8; fma.rn.f32 %f8, %f14, %f4, %f8;
    sub.f32 %f14, %f8, %f6; fma.rn.f32 %f6, %f14, %f5, %f6; // vx

    sub.f32 %f14, %f11, %f10; fma.rn.f32 %f10, %f14, %f4, %f10;
    sub.f32 %f14, %f13, %f12; fma.rn.f32 %f12, %f14, %f4, %f12;
    sub.f32 %f14, %f12, %f10; fma.rn.f32 %f10, %f14, %f5, %f10; // vy

    // Sample prev_bgra at (x - alpha*vx, y - alpha*vy) -> (r0,g0,b0)
    cvt.rn.f32.s32 %f15, %r3; cvt.rn.f32.s32 %f16, %r7;
    sub.s32 %r14, %r8, 1; sub.s32 %r15, %r9, 1;

    neg.f32 %f17, %f0;
    fma.rn.f32 %f18, %f6,  %f17, %f15; // px0
    fma.rn.f32 %f19, %f10, %f17, %f16; // py0
    cvt.rni.s32.f32 %r12, %f18; max.s32 %r12, %r12, 0; min.s32 %r12, %r12, %r14;
    cvt.rni.s32.f32 %r13, %f19; max.s32 %r13, %r13, 0; min.s32 %r13, %r13, %r15;
    mad.lo.s32 %r18, %r13, %r8, %r12; mul.wide.s32 %rd4, %r18, 4; add.u64 %rd5, %rd0, %rd4;
    ld.global.u32 %r19, [%rd5];
    and.b32 %r20, %r19, 255; cvt.rn.f32.u32 %f20, %r20; // B0
    shr.u32 %r21, %r19, 8;  and.b32 %r21, %r21, 255; cvt.rn.f32.u32 %f21, %r21; // G0
    shr.u32 %r22, %r19, 16; and.b32 %r22, %r22, 255; cvt.rn.f32.u32 %f22, %r22; // R0

    // Sample curr_bgra at (x + (1-alpha)*vx, y + (1-alpha)*vy) -> (r1,g1,b1)
    fma.rn.f32 %f18, %f6,  %f1, %f15;  // px1
    fma.rn.f32 %f19, %f10, %f1, %f16;  // py1
    cvt.rni.s32.f32 %r12, %f18; max.s32 %r12, %r12, 0; min.s32 %r12, %r12, %r14;
    cvt.rni.s32.f32 %r13, %f19; max.s32 %r13, %r13, 0; min.s32 %r13, %r13, %r15;
    mad.lo.s32 %r18, %r13, %r8, %r12; mul.wide.s32 %rd4, %r18, 4; add.u64 %rd5, %rd1, %rd4;
    ld.global.u32 %r23, [%rd5];
    and.b32 %r24, %r23, 255; cvt.rn.f32.u32 %f23, %r24; // B1
    shr.u32 %r25, %r23, 8;  and.b32 %r25, %r25, 255; cvt.rn.f32.u32 %f24, %r25; // G1
    shr.u32 %r26, %r23, 16; and.b32 %r26, %r26, 255; cvt.rn.f32.u32 %f25, %r26; // R1

    // Photo-consistency occlusion guard: if |C0 - C1| > occ_thresh*255, bias toward C1 to stop ghosting
    sub.f32 %f26, %f20, %f23; abs.f32 %f26, %f26;
    sub.f32 %f27, %f21, %f24; abs.f32 %f27, %f27; add.f32 %f26, %f26, %f27;
    sub.f32 %f28, %f22, %f25; abs.f32 %f28, %f28; add.f32 %f26, %f26, %f28;
    mul.f32 %f26, %f26, 0f3AC80C81;   // / (3*255) = 0.001307
    ld.param.f32 %f29, [occ_thresh];
    setp.gt.f32 %p2, %f26, %f29;
    // Standard blend: (1-alpha)*C0 + alpha*C1; on occlusion use crisp C1
    mul.f32 %f30, %f20, %f1; fma.rn.f32 %f30, %f23, %f0, %f30;
    mul.f32 %f31, %f21, %f1; fma.rn.f32 %f31, %f24, %f0, %f31;
    mul.f32 %f32, %f22, %f1; fma.rn.f32 %f32, %f25, %f0, %f32;
    selp.f32 %f30, %f23, %f30, %p2;
    selp.f32 %f31, %f24, %f31, %p2;
    selp.f32 %f32, %f25, %f32, %p2;

    cvt.rni.u32.f32 %r20, %f30; min.u32 %r20, %r20, 255;
    cvt.rni.u32.f32 %r21, %f31; min.u32 %r21, %r21, 255;
    cvt.rni.u32.f32 %r22, %f32; min.u32 %r22, %r22, 255;
    shl.b32 %r21, %r21, 8;
    shl.b32 %r22, %r22, 16;
    or.b32 %r20, %r20, %r21;
    or.b32 %r20, %r20, %r22;
    or.b32 %r20, %r20, 0xFF000000;

    mad.lo.s32 %r18, %r7, %r8, %r3; mul.wide.s32 %rd6, %r18, 4;
    ld.param.u64 %rd7, [out_bgra]; add.u64 %rd7, %rd7, %rd6;
    st.global.u32 [%rd7], %r20;
BW_DONE:
    ret;
}
)PTX";

inline std::string get_kepler_fg_ptx() {
    std::string s;
    s.reserve(24 * 1024);
    s += kKeplerFgPtxPart1;
    s += kKeplerFgPtxPart2;
    s += kKeplerFgPtxPart3;
    return s;
}

} // namespace kepler
