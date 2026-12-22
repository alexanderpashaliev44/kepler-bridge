#pragma once
#include "kepler/hal.hpp"
#include <string>

namespace kepler {

// ============================================================================
// KeplerBridge Universal Kepler (sm_30 / sm_32 / sm_35 / sm_37) PTX Library
//   - PTX 5.0 base -> runs natively on 369.49 (CUDA 8.0), 391.35, 475.14, 525+!
//   - Dynamic target emitter: targets sm_30 / sm_32 / sm_35 / sm_37 per device
//     and upgrades global loads to ld.global.nc (read-only texture cache) on sm_32/35/37!
//   - v3 SGEMM: 64x64x16 vectorized float4 + register double-buffered SMEM prefetch
//     (0 SMEM stalls, <=63 regs -> ZERO .local spills, 4 blocks/SMX = 1024 threads/SMX!)
//     Fast float4 paths for BOTH A@B (NN) AND PyTorch nn.Linear A@W^T (NT)!
//   - Complete Forward + Backward DL kernels (eliminates PyTorch CPU fallbacks!)
// ============================================================================
inline constexpr const char* kKeplerCorePtxPart1 = R"PTX(
// ----------------------------------------------------------------------------
// 1. SGEMM v0: Naive Global-Memory Baseline (16x16 block) for Roofline Delta
// ----------------------------------------------------------------------------
.visible .entry sgemm_naive(
    .param .u32 trans_a, .param .u32 trans_b,
    .param .u32 M, .param .u32 N, .param .u32 K,
    .param .f32 alpha, .param .u64 A_ptr, .param .u32 lda,
    .param .u64 B_ptr, .param .u32 ldb,
    .param .f32 beta, .param .u64 C_ptr, .param .u32 ldc
)
{
    .reg .pred %p<6>; .reg .b32 %r<16>; .reg .f32 %f<8>; .reg .b64 %rd<10>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.s32 %r3, %r0, %r1, %r2;
    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.s32 %r7, %r4, %r5, %r6;
    ld.param.u32 %r8, [M]; ld.param.u32 %r9, [N];
    setp.ge.u32 %p0, %r7, %r8; setp.ge.u32 %p1, %r3, %r9; or.pred %p0, %p0, %p1; @%p0 bra DONE;
    ld.param.u32 %r10, [K]; ld.param.u32 %r11, [lda]; ld.param.u32 %r12, [ldb];
    ld.param.u32 %r13, [trans_a]; ld.param.u32 %r14, [trans_b];
    ld.param.u64 %rd0, [A_ptr]; ld.param.u64 %rd1, [B_ptr];
    setp.ne.u32 %p2, %r13, 0; setp.ne.u32 %p3, %r14, 0;
    mov.f32 %f0, 0f00000000; mov.u32 %r15, 0; setp.ge.u32 %p4, %r15, %r10; @%p4 bra STORE;
LOOP_K:
    mad.lo.s32 %r0, %r7, %r11, %r15; mad.lo.s32 %r1, %r15, %r11, %r7; selp.u32 %r0, %r1, %r0, %p2;
    mul.wide.u32 %rd2, %r0, 4; add.s64 %rd3, %rd0, %rd2; ld.global.f32 %f1, [%rd3];
    mad.lo.s32 %r4, %r15, %r12, %r3; mad.lo.s32 %r5, %r3, %r12, %r15; selp.u32 %r4, %r5, %r4, %p3;
    mul.wide.u32 %rd4, %r4, 4; add.s64 %rd5, %rd1, %rd4; ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r15, %r15, 1; setp.lt.u32 %p4, %r15, %r10; @%p4 bra LOOP_K;
STORE:
    ld.param.f32 %f3, [alpha]; ld.param.f32 %f4, [beta]; ld.param.u64 %rd6, [C_ptr]; ld.param.u32 %r2, [ldc];
    mad.lo.s32 %r6, %r7, %r2, %r3; mul.wide.u32 %rd7, %r6, 4; add.s64 %rd8, %rd6, %rd7;
    mul.f32 %f5, %f0, %f3; setp.ne.f32 %p5, %f4, 0f00000000; @!%p5 bra WRITE_C;
    ld.global.f32 %f6, [%rd8]; fma.rn.f32 %f5, %f4, %f6, %f5;
WRITE_C: st.global.f32 [%rd8], %f5;
DONE: ret;
}

// ----------------------------------------------------------------------------
// 2. SGEMM v1: 16x16 Shared-Memory Tiled (Bank-Conflict Padded 16x17)
// ----------------------------------------------------------------------------
.visible .entry sgemm_tiled16(
    .param .u32 trans_a, .param .u32 trans_b,
    .param .u32 M, .param .u32 N, .param .u32 K,
    .param .f32 alpha, .param .u64 A_ptr, .param .u32 lda,
    .param .u64 B_ptr, .param .u32 ldb,
    .param .f32 beta, .param .u64 C_ptr, .param .u32 ldc
)
{
    .shared .align 16 .f32 sA[272];
    .shared .align 16 .f32 sB[272];
    .reg .pred %p<8>; .reg .b32 %r<24>; .reg .f32 %f<10>; .reg .b64 %rd<16>;
    mov.u32 %r0, %tid.x; mov.u32 %r1, %tid.y; mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ctaid.y;
    shl.b32 %r4, %r2, 4; add.u32 %r4, %r4, %r0;
    shl.b32 %r5, %r3, 4; add.u32 %r5, %r5, %r1;
    ld.param.u32 %r6, [M]; ld.param.u32 %r7, [N]; ld.param.u32 %r8, [K];
    ld.param.u32 %r9, [lda]; ld.param.u32 %r10, [ldb];
    ld.param.u32 %r11, [trans_a]; ld.param.u32 %r12, [trans_b];
    ld.param.u64 %rd0, [A_ptr]; ld.param.u64 %rd1, [B_ptr];
    setp.ne.u32 %p0, %r11, 0; setp.ne.u32 %p1, %r12, 0;
    mad.lo.s32 %r13, %r1, 17, %r0; mul.wide.u32 %rd9, %r13, 4;
    mov.u64 %rd10, sA; add.u64 %rd11, %rd10, %rd9;
    mov.u64 %rd12, sB; add.u64 %rd13, %rd12, %rd9;
    mov.f32 %f0, 0f00000000; mov.u32 %r15, 0; setp.ge.u32 %p2, %r15, %r8; @%p2 bra STORE_T16;
TILE_LOOP:
    add.u32 %r16, %r15, %r0; setp.lt.u32 %p3, %r5, %r6; setp.lt.u32 %p4, %r16, %r8; and.pred %p3, %p3, %p4;
    mov.f32 %f1, 0f00000000; @!%p3 bra SKIP_LA;
    mad.lo.s32 %r17, %r5, %r9, %r16; mad.lo.s32 %r18, %r16, %r9, %r5; selp.u32 %r17, %r18, %r17, %p0;
    mul.wide.u32 %rd2, %r17, 4; add.s64 %rd3, %rd0, %rd2; ld.global.f32 %f1, [%rd3];
SKIP_LA: st.shared.f32 [%rd11], %f1;
    add.u32 %r19, %r15, %r1; setp.lt.u32 %p5, %r19, %r8; setp.lt.u32 %p6, %r4, %r7; and.pred %p5, %p5, %p6;
    mov.f32 %f2, 0f00000000; @!%p5 bra SKIP_LB;
    mad.lo.s32 %r20, %r19, %r10, %r4; mad.lo.s32 %r21, %r4, %r10, %r19; selp.u32 %r20, %r21, %r20, %p1;
    mul.wide.u32 %rd4, %r20, 4; add.s64 %rd5, %rd1, %rd4; ld.global.f32 %f2, [%rd5];
SKIP_LB: st.shared.f32 [%rd13], %f2;
    bar.sync 0;
    mul.wide.u32 %rd14, %r1, 68; add.u64 %rd14, %rd10, %rd14;
    mul.wide.u32 %rd15, %r0, 4;  add.u64 %rd15, %rd12, %rd15;
    mov.u32 %r16, 0;
INNER_16:
    ld.shared.f32 %f3, [%rd14]; ld.shared.f32 %f4, [%rd15]; fma.rn.f32 %f0, %f3, %f4, %f0;
    add.u64 %rd14, %rd14, 4; add.u64 %rd15, %rd15, 68;
    add.u32 %r16, %r16, 1; setp.lt.u32 %p7, %r16, 16; @%p7 bra INNER_16;
    bar.sync 0;
    add.u32 %r15, %r15, 16; setp.lt.u32 %p2, %r15, %r8; @%p2 bra TILE_LOOP;
STORE_T16:
    setp.lt.u32 %p3, %r5, %r6; setp.lt.u32 %p4, %r4, %r7; and.pred %p3, %p3, %p4; @!%p3 bra DONE_T16;
    ld.param.f32 %f5, [alpha]; ld.param.f32 %f6, [beta]; ld.param.u64 %rd6, [C_ptr]; ld.param.u32 %r17, [ldc];
    mad.lo.s32 %r18, %r5, %r17, %r4; mul.wide.u32 %rd7, %r18, 4; add.s64 %rd8, %rd6, %rd7;
    mul.f32 %f7, %f0, %f5; setp.ne.f32 %p5, %f6, 0f00000000; @!%p5 bra WR_T16;
    ld.global.f32 %f8, [%rd8]; fma.rn.f32 %f7, %f6, %f8, %f7;
WR_T16: st.global.f32 [%rd8], %f7;
DONE_T16: ret;
}
)PTX";

inline constexpr const char* kKeplerCorePtxPart1b = R"PTX(
// ----------------------------------------------------------------------------
// 3. SGEMM v2: Coalesced GK104 SMX 64x64x16 2D Register-Blocked (4x4/thread)
// ----------------------------------------------------------------------------
.visible .entry sgemm_smx64(
    .param .u32 trans_a, .param .u32 trans_b,
    .param .u32 M, .param .u32 N, .param .u32 K,
    .param .f32 alpha, .param .u64 A_ptr, .param .u32 lda,
    .param .u64 B_ptr, .param .u32 ldb,
    .param .f32 beta, .param .u64 C_ptr, .param .u32 ldc,
    .param .u64 bias_ptr, .param .u32 act_mode
)
{
    .shared .align 16 .f32 sA[1088];
    .shared .align 16 .f32 sB[1088];
    .reg .pred %p<10>;
    .reg .b32 %r<26>;
    .reg .f32 %c<16>;
    .reg .f32 %a<4>;
    .reg .f32 %b<4>;
    .reg .f32 %t<6>;
    .reg .b64 %rd<18>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %tid.y;
    shl.b32 %r2, %r1, 4; add.u32 %r2, %r2, %r0;
    mov.u32 %r3, %ctaid.y; shl.b32 %r3, %r3, 6;
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6;

    ld.param.u32 %r5, [M]; ld.param.u32 %r6, [N]; ld.param.u32 %r7, [K];
    ld.param.u32 %r8, [lda]; ld.param.u32 %r9, [ldb];
    ld.param.u32 %r10, [trans_a]; ld.param.u32 %r11, [trans_b];
    ld.param.u64 %rd0, [A_ptr]; ld.param.u64 %rd1, [B_ptr];
    setp.ne.u32 %p0, %r10, 0; setp.ne.u32 %p1, %r11, 0;

    mov.f32 %c0,  0f00000000; mov.f32 %c1,  0f00000000; mov.f32 %c2,  0f00000000; mov.f32 %c3,  0f00000000;
    mov.f32 %c4,  0f00000000; mov.f32 %c5,  0f00000000; mov.f32 %c6,  0f00000000; mov.f32 %c7,  0f00000000;
    mov.f32 %c8,  0f00000000; mov.f32 %c9,  0f00000000; mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;
    mov.f32 %c12, 0f00000000; mov.f32 %c13, 0f00000000; mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;

    and.b32 %r12, %r2, 15; shr.u32 %r13, %r2, 4;
    mad.lo.s32 %r14, %r12, 68, %r13; mul.wide.u32 %rd10, %r14, 4;
    mov.u64 %rd11, sA; add.u64 %rd12, %rd11, %rd10;

    and.b32 %r14, %r2, 63; shr.u32 %r15, %r2, 6;
    mad.lo.s32 %r21, %r15, 68, %r14; mul.wide.u32 %rd10, %r21, 4;
    mov.u64 %rd13, sB; add.u64 %rd14, %rd13, %rd10;

    add.u32 %r16, %r3, %r13; add.u32 %r17, %r4, %r14;
    mul.wide.u32 %rd15, %r1, 16; add.u64 %rd15, %rd11, %rd15;
    mul.wide.u32 %rd16, %r0, 16; add.u64 %rd16, %rd13, %rd16;

    mov.u32 %r20, 0;
    setp.ge.u32 %p2, %r20, %r7; @%p2 bra V2_EPI;

V2_LOOP:
    add.u32 %r21, %r20, %r12; setp.lt.u32 %p4, %r21, %r7;
    mov.f32 %t0, 0f00000000; add.u32 %r24, %r16, 0;  setp.lt.u32 %p3, %r24, %r5; and.pred %p3, %p3, %p4;
    @!%p3 bra V2A0; mad.lo.s32 %r22,%r24,%r8,%r21; mad.lo.s32 %r23,%r21,%r8,%r24; selp.u32 %r22,%r23,%r22,%p0; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd0,%rd2; ld.global.f32 %t0,[%rd3];
V2A0: st.shared.f32 [%rd12], %t0;
    mov.f32 %t1, 0f00000000; add.u32 %r24, %r16, 16; setp.lt.u32 %p3, %r24, %r5; and.pred %p3, %p3, %p4;
    @!%p3 bra V2A1; mad.lo.s32 %r22,%r24,%r8,%r21; mad.lo.s32 %r23,%r21,%r8,%r24; selp.u32 %r22,%r23,%r22,%p0; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd0,%rd2; ld.global.f32 %t1,[%rd3];
V2A1: st.shared.f32 [%rd12 + 64], %t1;
    mov.f32 %t2, 0f00000000; add.u32 %r24, %r16, 32; setp.lt.u32 %p3, %r24, %r5; and.pred %p3, %p3, %p4;
    @!%p3 bra V2A2; mad.lo.s32 %r22,%r24,%r8,%r21; mad.lo.s32 %r23,%r21,%r8,%r24; selp.u32 %r22,%r23,%r22,%p0; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd0,%rd2; ld.global.f32 %t2,[%rd3];
V2A2: st.shared.f32 [%rd12 + 128], %t2;
    mov.f32 %t3, 0f00000000; add.u32 %r24, %r16, 48; setp.lt.u32 %p3, %r24, %r5; and.pred %p3, %p3, %p4;
    @!%p3 bra V2A3; mad.lo.s32 %r22,%r24,%r8,%r21; mad.lo.s32 %r23,%r21,%r8,%r24; selp.u32 %r22,%r23,%r22,%p0; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd0,%rd2; ld.global.f32 %t3,[%rd3];
V2A3: st.shared.f32 [%rd12 + 192], %t3;

    setp.lt.u32 %p6, %r17, %r6; add.u32 %r21, %r20, %r15;
    mov.f32 %t0, 0f00000000; add.u32 %r24, %r21, 0;  setp.lt.u32 %p5, %r24, %r7; and.pred %p5, %p5, %p6;
    @!%p5 bra V2B0; mad.lo.s32 %r22,%r24,%r9,%r17; mad.lo.s32 %r23,%r17,%r9,%r24; selp.u32 %r22,%r23,%r22,%p1; mul.wide.u32 %rd4,%r22,4; add.s64 %rd5,%rd1,%rd4; ld.global.f32 %t0,[%rd5];
V2B0: st.shared.f32 [%rd14], %t0;
    mov.f32 %t1, 0f00000000; add.u32 %r24, %r21, 4;  setp.lt.u32 %p5, %r24, %r7; and.pred %p5, %p5, %p6;
    @!%p5 bra V2B1; mad.lo.s32 %r22,%r24,%r9,%r17; mad.lo.s32 %r23,%r17,%r9,%r24; selp.u32 %r22,%r23,%r22,%p1; mul.wide.u32 %rd4,%r22,4; add.s64 %rd5,%rd1,%rd4; ld.global.f32 %t1,[%rd5];
V2B1: st.shared.f32 [%rd14 + 1088], %t1;
    mov.f32 %t2, 0f00000000; add.u32 %r24, %r21, 8;  setp.lt.u32 %p5, %r24, %r7; and.pred %p5, %p5, %p6;
    @!%p5 bra V2B2; mad.lo.s32 %r22,%r24,%r9,%r17; mad.lo.s32 %r23,%r17,%r9,%r24; selp.u32 %r22,%r23,%r22,%p1; mul.wide.u32 %rd4,%r22,4; add.s64 %rd5,%rd1,%rd4; ld.global.f32 %t2,[%rd5];
V2B2: st.shared.f32 [%rd14 + 2176], %t2;
    mov.f32 %t3, 0f00000000; add.u32 %r24, %r21, 12; setp.lt.u32 %p5, %r24, %r7; and.pred %p5, %p5, %p6;
    @!%p5 bra V2B3; mad.lo.s32 %r22,%r24,%r9,%r17; mad.lo.s32 %r23,%r17,%r9,%r24; selp.u32 %r22,%r23,%r22,%p1; mul.wide.u32 %rd4,%r22,4; add.s64 %rd5,%rd1,%rd4; ld.global.f32 %t3,[%rd5];
V2B3: st.shared.f32 [%rd14 + 3264], %t3;

    bar.sync 0;
    mov.u64 %rd2, %rd15; mov.u64 %rd3, %rd16; mov.u32 %r25, 0;
V2_INNER:
    ld.shared.v4.f32 {%a0,%a1,%a2,%a3}, [%rd2];
    ld.shared.v4.f32 {%b0,%b1,%b2,%b3}, [%rd3];
    fma.rn.f32 %c0,%a0,%b0,%c0;   fma.rn.f32 %c1,%a0,%b1,%c1;   fma.rn.f32 %c2,%a0,%b2,%c2;   fma.rn.f32 %c3,%a0,%b3,%c3;
    fma.rn.f32 %c4,%a1,%b0,%c4;   fma.rn.f32 %c5,%a1,%b1,%c5;   fma.rn.f32 %c6,%a1,%b2,%c6;   fma.rn.f32 %c7,%a1,%b3,%c7;
    fma.rn.f32 %c8,%a2,%b0,%c8;   fma.rn.f32 %c9,%a2,%b1,%c9;   fma.rn.f32 %c10,%a2,%b2,%c10; fma.rn.f32 %c11,%a2,%b3,%c11;
    fma.rn.f32 %c12,%a3,%b0,%c12; fma.rn.f32 %c13,%a3,%b1,%c13; fma.rn.f32 %c14,%a3,%b2,%c14; fma.rn.f32 %c15,%a3,%b3,%c15;
    add.u64 %rd2, %rd2, 272; add.u64 %rd3, %rd3, 272;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p7, %r25, 16; @%p7 bra V2_INNER;

    bar.sync 0;
    add.u32 %r20, %r20, 16; setp.lt.u32 %p2, %r20, %r7; @%p2 bra V2_LOOP;

V2_EPI:
    ld.param.f32 %t0, [alpha]; ld.param.f32 %t1, [beta];
    ld.param.u64 %rd6, [C_ptr]; ld.param.u32 %r12, [ldc];
    ld.param.u64 %rd7, [bias_ptr]; ld.param.u32 %r13, [act_mode];
    setp.ne.f32 %p5, %t1, 0f00000000; setp.ne.u64 %p6, %rd7, 0;
    shl.b32 %r14, %r1, 2; add.u32 %r14, %r3, %r14;
    shl.b32 %r15, %r0, 2; add.u32 %r15, %r4, %r15;

    mov.f32 %b0, 0f00000000; mov.f32 %b1, 0f00000000; mov.f32 %b2, 0f00000000; mov.f32 %b3, 0f00000000;
    @!%p6 bra V2_NB;
    add.u32 %r21,%r15,0; setp.lt.u32 %p7,%r21,%r6; @!%p7 bra V2B_0; mul.wide.u32 %rd8,%r21,4; add.s64 %rd9,%rd7,%rd8; ld.global.f32 %b0,[%rd9];
V2B_0:
    add.u32 %r21,%r15,1; setp.lt.u32 %p7,%r21,%r6; @!%p7 bra V2B_1; mul.wide.u32 %rd8,%r21,4; add.s64 %rd9,%rd7,%rd8; ld.global.f32 %b1,[%rd9];
V2B_1:
    add.u32 %r21,%r15,2; setp.lt.u32 %p7,%r21,%r6; @!%p7 bra V2B_2; mul.wide.u32 %rd8,%r21,4; add.s64 %rd9,%rd7,%rd8; ld.global.f32 %b2,[%rd9];
V2B_2:
    add.u32 %r21,%r15,3; setp.lt.u32 %p7,%r21,%r6; @!%p7 bra V2B_3; mul.wide.u32 %rd8,%r21,4; add.s64 %rd9,%rd7,%rd8; ld.global.f32 %b3,[%rd9];
V2B_3:
V2_NB:
    fma.rn.f32 %c0,%c0,%t0,%b0; fma.rn.f32 %c1,%c1,%t0,%b1; fma.rn.f32 %c2,%c2,%t0,%b2; fma.rn.f32 %c3,%c3,%t0,%b3;
    fma.rn.f32 %c4,%c4,%t0,%b0; fma.rn.f32 %c5,%c5,%t0,%b1; fma.rn.f32 %c6,%c6,%t0,%b2; fma.rn.f32 %c7,%c7,%t0,%b3;
    fma.rn.f32 %c8,%c8,%t0,%b0; fma.rn.f32 %c9,%c9,%t0,%b1; fma.rn.f32 %c10,%c10,%t0,%b2; fma.rn.f32 %c11,%c11,%t0,%b3;
    fma.rn.f32 %c12,%c12,%t0,%b0; fma.rn.f32 %c13,%c13,%t0,%b1; fma.rn.f32 %c14,%c14,%t0,%b2; fma.rn.f32 %c15,%c15,%t0,%b3;

    setp.eq.u32 %p7, %r13, 0; @%p5 bra V2_SL; @!%p7 bra V2_SL;
    add.u32 %r21, %r14, 3; add.u32 %r22, %r15, 3;
    setp.lt.u32 %p8, %r21, %r5; setp.lt.u32 %p9, %r22, %r6; and.pred %p8, %p8, %p9; @!%p8 bra V2_SL;
    and.b32 %r23, %r12, 3; setp.eq.u32 %p9, %r23, 0; @!%p9 bra V2_SL;
    mad.lo.s32 %r24, %r14, %r12, %r15; mul.wide.u32 %rd8, %r24, 4; add.s64 %rd9, %rd6, %rd8; mul.wide.u32 %rd2, %r12, 4;
    st.global.v4.f32 [%rd9], {%c0,%c1,%c2,%c3};   add.s64 %rd9, %rd9, %rd2;
    st.global.v4.f32 [%rd9], {%c4,%c5,%c6,%c7};   add.s64 %rd9, %rd9, %rd2;
    st.global.v4.f32 [%rd9], {%c8,%c9,%c10,%c11}; add.s64 %rd9, %rd9, %rd2;
    st.global.v4.f32 [%rd9], {%c12,%c13,%c14,%c15};
    ret;

V2_SL:
    mul.wide.u32 %rd17, %r2, 16; add.u64 %rd17, %rd11, %rd17;
    mov.u32 %r20, 0;
V2_ROW:
    setp.eq.u32 %p8, %r20, 0; @!%p8 bra V2R1; st.shared.v4.f32 [%rd17], {%c0,%c1,%c2,%c3}; bra V2R_GO;
V2R1: setp.eq.u32 %p8, %r20, 1; @!%p8 bra V2R2; st.shared.v4.f32 [%rd17], {%c4,%c5,%c6,%c7}; bra V2R_GO;
V2R2: setp.eq.u32 %p8, %r20, 2; @!%p8 bra V2R3; st.shared.v4.f32 [%rd17], {%c8,%c9,%c10,%c11}; bra V2R_GO;
V2R3: st.shared.v4.f32 [%rd17], {%c12,%c13,%c14,%c15};
V2R_GO:
    add.u32 %r21, %r14, %r20; setp.ge.u32 %p8, %r21, %r5; @%p8 bra V2_NR;
    mov.u32 %r22, 0;
V2_COL:
    add.u32 %r23, %r15, %r22; setp.ge.u32 %p9, %r23, %r6; @%p9 bra V2_NC;
    mul.wide.u32 %rd2, %r22, 4; add.u64 %rd2, %rd17, %rd2; ld.shared.f32 %t2, [%rd2];
    mad.lo.s32 %r25, %r21, %r12, %r23; mul.wide.u32 %rd8, %r25, 4; add.s64 %rd9, %rd6, %rd8;
    @!%p5 bra V2_NBETA; ld.global.f32 %t3, [%rd9]; fma.rn.f32 %t2, %t1, %t3, %t2;
V2_NBETA:
    setp.eq.u32 %p7, %r13, 1; @!%p7 bra V2_CG; max.f32 %t2, %t2, 0f00000000; bra V2_WR;
V2_CG: setp.eq.u32 %p7, %r13, 2; @!%p7 bra V2_CS;
    mul.f32 %t4,%t2,0fBFD9DB23; mul.f32 %t4,%t4,0f3FB8AA3B; ex2.approx.f32 %t5,%t4; add.f32 %t5,%t5,0f3F800000; rcp.approx.f32 %t5,%t5; mul.f32 %t2,%t2,%t5; bra V2_WR;
V2_CS: setp.eq.u32 %p7, %r13, 3; @!%p7 bra V2_WR;
    neg.f32 %t4,%t2; mul.f32 %t4,%t4,0f3FB8AA3B; ex2.approx.f32 %t5,%t4; add.f32 %t5,%t5,0f3F800000; rcp.approx.f32 %t5,%t5; mul.f32 %t2,%t2,%t5;
V2_WR: st.global.f32 [%rd9], %t2;
V2_NC: add.u32 %r22, %r22, 1; setp.lt.u32 %p9, %r22, 4; @%p9 bra V2_COL;
V2_NR: add.u32 %r20, %r20, 1; setp.lt.u32 %p8, %r20, 4; @%p8 bra V2_ROW;
    ret;
}
)PTX";

inline constexpr const char* kKeplerCorePtxPart2 = R"PTX(
// ----------------------------------------------------------------------------
// 4. SGEMM v3: Vectorized float4 + Double-Buffered Register-Pipelined 64x64x16
//    - 16x16 = 256 threads/block, 4x4 = 16 accumulators + double-buffered a[8], b[8]
//    - Strictly <= 60 registers/thread on sm_30 -> ZERO .local spills, 4 blocks/SMX!
//    - 128-bit coalesced ld.global.v4.f32 (ld.global.nc.v4.f32 on sm_35/37!) for
//      BOTH NN (A @ B) AND NT (PyTorch nn.Linear A @ W^T)!
//    - Register ping-pong completely hides 24-cycle SMEM latency behind 16 FMAs!
// ----------------------------------------------------------------------------
.visible .entry sgemm_smx64_vec(
    .param .u32 trans_a, .param .u32 trans_b,
    .param .u32 M, .param .u32 N, .param .u32 K,
    .param .f32 alpha, .param .u64 A_ptr, .param .u32 lda,
    .param .u64 B_ptr, .param .u32 ldb,
    .param .f32 beta, .param .u64 C_ptr, .param .u32 ldc,
    .param .u64 bias_ptr, .param .u32 act_mode
)
{
    .shared .align 16 .f32 sA[1088]; // 16 x 68 (4352B)
    .shared .align 16 .f32 sB[1088]; // 16 x 68 (4352B) -> 8704B total => 4 blocks/SMX!

    .reg .pred %p<10>;
    .reg .b32 %r<28>;
    .reg .f32 %c<16>;
    .reg .f32 %a<8>;
    .reg .f32 %b<8>;
    .reg .f32 %t<6>;
    .reg .b64 %rd<12>;

    mov.u32 %r0, %tid.x;             // tx 0..15
    mov.u32 %r1, %tid.y;             // ty 0..15
    shl.b32 %r2, %r1, 4; add.u32 %r2, %r2, %r0; // tid 0..255
    mov.u32 %r3, %ctaid.y; shl.b32 %r3, %r3, 6; // block_row0
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 6; // block_col0

    ld.param.u32 %r5, [M]; ld.param.u32 %r6, [N]; ld.param.u32 %r7, [K];
    ld.param.u32 %r8, [lda]; ld.param.u32 %r9, [ldb];
    ld.param.u32 %r10, [trans_a]; ld.param.u32 %r11, [trans_b];
    ld.param.u64 %rd0, [A_ptr]; ld.param.u64 %rd1, [B_ptr];
    setp.ne.u32 %p0, %r10, 0; setp.ne.u32 %p1, %r11, 0;

    mov.f32 %c0,  0f00000000; mov.f32 %c1,  0f00000000; mov.f32 %c2,  0f00000000; mov.f32 %c3,  0f00000000;
    mov.f32 %c4,  0f00000000; mov.f32 %c5,  0f00000000; mov.f32 %c6,  0f00000000; mov.f32 %c7,  0f00000000;
    mov.f32 %c8,  0f00000000; mov.f32 %c9,  0f00000000; mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;
    mov.f32 %c12, 0f00000000; mov.f32 %c13, 0f00000000; mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;

    // Precompute fast-path flags (16-byte base alignment + stride%4==0 + full tile):
    // %r18 = 1 iff trans_a==0 && (lda%4==0) && (A_ptr%16==0) && (block_row0+64 <= M)
    add.u32 %r21, %r3, 64; setp.le.u32 %p3, %r21, %r5;
    and.b32 %r22, %r8, 3;  setp.eq.u32 %p4, %r22, 0;
    setp.eq.u32 %p5, %r10, 0;
    and.b64 %rd2, %rd0, 15; setp.eq.u64 %p6, %rd2, 0;
    and.pred %p3, %p3, %p4; and.pred %p3, %p3, %p5; and.pred %p3, %p3, %p6;
    selp.u32 %r18, 1, 0, %p3;

    // %r19 = 1 iff (ldb%4==0) && (B_ptr%16==0) && (block_col0+64 <= N)  [supports BOTH NN and NT!]
    add.u32 %r21, %r4, 64; setp.le.u32 %p3, %r21, %r6;
    and.b32 %r22, %r9, 3;  setp.eq.u32 %p4, %r22, 0;
    and.b64 %rd2, %rd1, 15; setp.eq.u64 %p6, %rd2, 0;
    and.pred %p3, %p3, %p4; and.pred %p3, %p3, %p6;
    selp.u32 %r19, 1, 0, %p3;

    // Precompute compact 32-bit SMEM write offsets for fast float4 paths:
    // %r12 = sA_fast_off: row=tid>>2 (0..63), k4=(tid&3)<<2 (0,4,8,12) => (k4*68 + row)*4
    shr.u32 %r21, %r2, 2; and.b32 %r22, %r2, 3; shl.b32 %r22, %r22, 2;
    mad.lo.s32 %r12, %r22, 68, %r21; shl.b32 %r12, %r12, 2;

    // %r13 = sB_fast_nn_off: bk=tid>>4 (0..15), bn4=(tid&15)<<2 (0..60) => (bk*68 + bn4)*4
    shr.u32 %r21, %r2, 4; and.b32 %r22, %r2, 15; shl.b32 %r22, %r22, 2;
    mad.lo.s32 %r13, %r21, 68, %r22; shl.b32 %r13, %r13, 2;

    // Base global pointers for fast A (row = block_row0 + (tid>>2), col = (tid&3)<<2)
    shr.u32 %r21, %r2, 2; add.u32 %r21, %r3, %r21;
    and.b32 %r22, %r2, 3; shl.b32 %r22, %r22, 2;
    mad.lo.s32 %r23, %r21, %r8, %r22;
    mul.wide.u32 %rd6, %r23, 4; add.u64 %rd6, %rd0, %rd6; // gA_fast_ptr (+64B per K-tile)

    // Base global pointers for fast B (NN vs NT)
    @%p1 bra V3_INIT_BNT;
    shr.u32 %r21, %r2, 4; and.b32 %r22, %r2, 15; shl.b32 %r22, %r22, 2; add.u32 %r22, %r4, %r22;
    mad.lo.s32 %r23, %r21, %r9, %r22;
    mul.wide.u32 %rd7, %r23, 4; add.u64 %rd7, %rd1, %rd7; // gB_fast_ptr (+ldb*64 per K-tile)
    shl.b32 %r14, %r9, 6; // B step in bytes = ldb * 16 * 4
    bra V3_INIT_DONE;
V3_INIT_BNT:
    shr.u32 %r21, %r2, 2; add.u32 %r21, %r4, %r21; // col_n = block_col0 + (tid>>2)
    and.b32 %r22, %r2, 3; shl.b32 %r22, %r22, 2;   // k4 = (tid&3)<<2
    mad.lo.s32 %r23, %r21, %r9, %r22;
    mul.wide.u32 %rd7, %r23, 4; add.u64 %rd7, %rd1, %rd7; // gB_fast_ptr (+64B per K-tile!)
    mov.u32 %r14, 64;
V3_INIT_DONE:

    mov.u32 %r20, 0; // tile_k = 0
    setp.ge.u32 %p2, %r20, %r7; @%p2 bra V3_EPI;

V3_LOOP:
    add.u32 %r21, %r20, 16;
    setp.le.u32 %p4, %r21, %r7; // full K tile?

    // -------- LOAD A TILE (64x16) --------
    setp.ne.u32 %p3, %r18, 0; and.pred %p3, %p3, %p4;
    @!%p3 bra V3_LA_SLOW;
    ld.global.v4.f32 {%t0,%t1,%t2,%t3}, [%rd6];
    mov.u64 %rd4, sA; cvt.u64.u32 %rd5, %r12; add.u64 %rd4, %rd4, %rd5;
    st.shared.f32 [%rd4 + 0],   %t0;
    st.shared.f32 [%rd4 + 272], %t1;
    st.shared.f32 [%rd4 + 544], %t2;
    st.shared.f32 [%rd4 + 816], %t3;
    bra V3_LA_DONE;

V3_LA_SLOW:
    and.b32 %r15, %r2, 15; shr.u32 %r16, %r2, 4;
    mad.lo.s32 %r22, %r15, 68, %r16; mul.wide.u32 %rd5, %r22, 4;
    mov.u64 %rd4, sA; add.u64 %rd4, %rd4, %rd5;
    add.u32 %r21, %r20, %r15; setp.lt.u32 %p5, %r21, %r7;
    add.u32 %r16, %r3, %r16;
    mov.f32 %t0,0f00000000; add.u32 %r24,%r16,0;  setp.lt.u32 %p3,%r24,%r5; and.pred %p3,%p3,%p5; @!%p3 bra V3SA0; mad.lo.s32 %r22,%r24,%r8,%r21; mad.lo.s32 %r23,%r21,%r8,%r24; selp.u32 %r22,%r23,%r22,%p0; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd0,%rd2; ld.global.f32 %t0,[%rd3];
V3SA0: st.shared.f32 [%rd4 + 0],   %t0;
    mov.f32 %t1,0f00000000; add.u32 %r24,%r16,16; setp.lt.u32 %p3,%r24,%r5; and.pred %p3,%p3,%p5; @!%p3 bra V3SA1; mad.lo.s32 %r22,%r24,%r8,%r21; mad.lo.s32 %r23,%r21,%r8,%r24; selp.u32 %r22,%r23,%r22,%p0; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd0,%rd2; ld.global.f32 %t1,[%rd3];
V3SA1: st.shared.f32 [%rd4 + 64],  %t1;
    mov.f32 %t2,0f00000000; add.u32 %r24,%r16,32; setp.lt.u32 %p3,%r24,%r5; and.pred %p3,%p3,%p5; @!%p3 bra V3SA2; mad.lo.s32 %r22,%r24,%r8,%r21; mad.lo.s32 %r23,%r21,%r8,%r24; selp.u32 %r22,%r23,%r22,%p0; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd0,%rd2; ld.global.f32 %t2,[%rd3];
V3SA2: st.shared.f32 [%rd4 + 128], %t2;
    mov.f32 %t3,0f00000000; add.u32 %r24,%r16,48; setp.lt.u32 %p3,%r24,%r5; and.pred %p3,%p3,%p5; @!%p3 bra V3SA3; mad.lo.s32 %r22,%r24,%r8,%r21; mad.lo.s32 %r23,%r21,%r8,%r24; selp.u32 %r22,%r23,%r22,%p0; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd0,%rd2; ld.global.f32 %t3,[%rd3];
V3SA3: st.shared.f32 [%rd4 + 192], %t3;
V3_LA_DONE:

    // -------- LOAD B TILE (16x64) --------
    setp.ne.u32 %p3, %r19, 0; and.pred %p3, %p3, %p4;
    @!%p3 bra V3_LB_SLOW;
    ld.global.v4.f32 {%t0,%t1,%t2,%t3}, [%rd7];
    @%p1 bra V3_LB_FAST_NT;
    mov.u64 %rd4, sB; cvt.u64.u32 %rd5, %r13; add.u64 %rd4, %rd4, %rd5;
    st.shared.v4.f32 [%rd4], {%t0,%t1,%t2,%t3};
    bra V3_LB_DONE;
V3_LB_FAST_NT:
    mov.u64 %rd4, sB; cvt.u64.u32 %rd5, %r12; add.u64 %rd4, %rd4, %rd5;
    st.shared.f32 [%rd4 + 0],   %t0;
    st.shared.f32 [%rd4 + 272], %t1;
    st.shared.f32 [%rd4 + 544], %t2;
    st.shared.f32 [%rd4 + 816], %t3;
    bra V3_LB_DONE;

V3_LB_SLOW:
    and.b32 %r15, %r2, 63; shr.u32 %r16, %r2, 6;
    mad.lo.s32 %r22, %r16, 68, %r15; mul.wide.u32 %rd5, %r22, 4;
    mov.u64 %rd4, sB; add.u64 %rd4, %rd4, %rd5;
    add.u32 %r17, %r4, %r15; setp.lt.u32 %p6, %r17, %r6;
    add.u32 %r21, %r20, %r16;
    mov.f32 %t0,0f00000000; add.u32 %r24,%r21,0;  setp.lt.u32 %p5,%r24,%r7; and.pred %p5,%p5,%p6; @!%p5 bra V3SB0; mad.lo.s32 %r22,%r24,%r9,%r17; mad.lo.s32 %r23,%r17,%r9,%r24; selp.u32 %r22,%r23,%r22,%p1; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd1,%rd2; ld.global.f32 %t0,[%rd3];
V3SB0: st.shared.f32 [%rd4 + 0],    %t0;
    mov.f32 %t1,0f00000000; add.u32 %r24,%r21,4;  setp.lt.u32 %p5,%r24,%r7; and.pred %p5,%p5,%p6; @!%p5 bra V3SB1; mad.lo.s32 %r22,%r24,%r9,%r17; mad.lo.s32 %r23,%r17,%r9,%r24; selp.u32 %r22,%r23,%r22,%p1; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd1,%rd2; ld.global.f32 %t1,[%rd3];
V3SB1: st.shared.f32 [%rd4 + 1088], %t1;
    mov.f32 %t2,0f00000000; add.u32 %r24,%r21,8;  setp.lt.u32 %p5,%r24,%r7; and.pred %p5,%p5,%p6; @!%p5 bra V3SB2; mad.lo.s32 %r22,%r24,%r9,%r17; mad.lo.s32 %r23,%r17,%r9,%r24; selp.u32 %r22,%r23,%r22,%p1; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd1,%rd2; ld.global.f32 %t2,[%rd3];
V3SB2: st.shared.f32 [%rd4 + 2176], %t2;
    mov.f32 %t3,0f00000000; add.u32 %r24,%r21,12; setp.lt.u32 %p5,%r24,%r7; and.pred %p5,%p5,%p6; @!%p5 bra V3SB3; mad.lo.s32 %r22,%r24,%r9,%r17; mad.lo.s32 %r23,%r17,%r9,%r24; selp.u32 %r22,%r23,%r22,%p1; mul.wide.u32 %rd2,%r22,4; add.s64 %rd3,%rd1,%rd2; ld.global.f32 %t3,[%rd3];
V3SB3: st.shared.f32 [%rd4 + 3264], %t3;
V3_LB_DONE:

    bar.sync 0;

    // -------- DOUBLE-BUFFERED REGISTER-PIPELINED INNER K-LOOP (16 steps) --------
    mov.u64 %rd2, sA; mul.wide.u32 %rd4, %r1, 16; add.u64 %rd2, %rd2, %rd4;
    mov.u64 %rd3, sB; mul.wide.u32 %rd4, %r0, 16; add.u64 %rd3, %rd3, %rd4;

    // Prefetch k=0
    ld.shared.v4.f32 {%a0,%a1,%a2,%a3}, [%rd2];
    ld.shared.v4.f32 {%b0,%b1,%b2,%b3}, [%rd3];
    mov.u32 %r25, 0;
V3_IN:
    // Prefetch k+1 while computing k -> ZERO SMEM stall!
    ld.shared.v4.f32 {%a4,%a5,%a6,%a7}, [%rd2 + 272];
    ld.shared.v4.f32 {%b4,%b5,%b6,%b7}, [%rd3 + 272];
    fma.rn.f32 %c0,%a0,%b0,%c0;   fma.rn.f32 %c1,%a0,%b1,%c1;   fma.rn.f32 %c2,%a0,%b2,%c2;   fma.rn.f32 %c3,%a0,%b3,%c3;
    fma.rn.f32 %c4,%a1,%b0,%c4;   fma.rn.f32 %c5,%a1,%b1,%c5;   fma.rn.f32 %c6,%a1,%b2,%c6;   fma.rn.f32 %c7,%a1,%b3,%c7;
    fma.rn.f32 %c8,%a2,%b0,%c8;   fma.rn.f32 %c9,%a2,%b1,%c9;   fma.rn.f32 %c10,%a2,%b2,%c10; fma.rn.f32 %c11,%a2,%b3,%c11;
    fma.rn.f32 %c12,%a3,%b0,%c12; fma.rn.f32 %c13,%a3,%b1,%c13; fma.rn.f32 %c14,%a3,%b2,%c14; fma.rn.f32 %c15,%a3,%b3,%c15;

    // Prefetch k+2 while computing k+1
    ld.shared.v4.f32 {%a0,%a1,%a2,%a3}, [%rd2 + 544];
    ld.shared.v4.f32 {%b0,%b1,%b2,%b3}, [%rd3 + 544];
    fma.rn.f32 %c0,%a4,%b4,%c0;   fma.rn.f32 %c1,%a4,%b5,%c1;   fma.rn.f32 %c2,%a4,%b6,%c2;   fma.rn.f32 %c3,%a4,%b7,%c3;
    fma.rn.f32 %c4,%a5,%b4,%c4;   fma.rn.f32 %c5,%a5,%b5,%c5;   fma.rn.f32 %c6,%a5,%b6,%c6;   fma.rn.f32 %c7,%a5,%b7,%c7;
    fma.rn.f32 %c8,%a6,%b4,%c8;   fma.rn.f32 %c9,%a6,%b5,%c9;   fma.rn.f32 %c10,%a6,%b6,%c10; fma.rn.f32 %c11,%a6,%b7,%c11;
    fma.rn.f32 %c12,%a7,%b4,%c12; fma.rn.f32 %c13,%a7,%b5,%c13; fma.rn.f32 %c14,%a7,%b6,%c14; fma.rn.f32 %c15,%a7,%b7,%c15;

    add.u64 %rd2, %rd2, 544; add.u64 %rd3, %rd3, 544;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p7, %r25, 7; @%p7 bra V3_IN;

    // Final 2 steps (k=14 already in a0..3/b0..3, prefetch k=15 into a4..7/b4..7)
    ld.shared.v4.f32 {%a4,%a5,%a6,%a7}, [%rd2 + 272];
    ld.shared.v4.f32 {%b4,%b5,%b6,%b7}, [%rd3 + 272];
    fma.rn.f32 %c0,%a0,%b0,%c0;   fma.rn.f32 %c1,%a0,%b1,%c1;   fma.rn.f32 %c2,%a0,%b2,%c2;   fma.rn.f32 %c3,%a0,%b3,%c3;
    fma.rn.f32 %c4,%a1,%b0,%c4;   fma.rn.f32 %c5,%a1,%b1,%c5;   fma.rn.f32 %c6,%a1,%b2,%c6;   fma.rn.f32 %c7,%a1,%b3,%c7;
    fma.rn.f32 %c8,%a2,%b0,%c8;   fma.rn.f32 %c9,%a2,%b1,%c9;   fma.rn.f32 %c10,%a2,%b2,%c10; fma.rn.f32 %c11,%a2,%b3,%c11;
    fma.rn.f32 %c12,%a3,%b0,%c12; fma.rn.f32 %c13,%a3,%b1,%c13; fma.rn.f32 %c14,%a3,%b2,%c14; fma.rn.f32 %c15,%a3,%b3,%c15;

    fma.rn.f32 %c0,%a4,%b4,%c0;   fma.rn.f32 %c1,%a4,%b5,%c1;   fma.rn.f32 %c2,%a4,%b6,%c2;   fma.rn.f32 %c3,%a4,%b7,%c3;
    fma.rn.f32 %c4,%a5,%b4,%c4;   fma.rn.f32 %c5,%a5,%b5,%c5;   fma.rn.f32 %c6,%a5,%b6,%c6;   fma.rn.f32 %c7,%a5,%b7,%c7;
    fma.rn.f32 %c8,%a6,%b4,%c8;   fma.rn.f32 %c9,%a6,%b5,%c9;   fma.rn.f32 %c10,%a6,%b6,%c10; fma.rn.f32 %c11,%a6,%b7,%c11;
    fma.rn.f32 %c12,%a7,%b4,%c12; fma.rn.f32 %c13,%a7,%b5,%c13; fma.rn.f32 %c14,%a7,%b6,%c14; fma.rn.f32 %c15,%a7,%b7,%c15;

    bar.sync 0;
    add.u64 %rd6, %rd6, 64;
    cvt.u64.u32 %rd4, %r14; add.u64 %rd7, %rd7, %rd4;
    add.u32 %r20, %r20, 16;
    setp.lt.u32 %p2, %r20, %r7;
    @%p2 bra V3_LOOP;
)PTX";

inline constexpr const char* kKeplerCorePtxPart2b = R"PTX(
V3_EPI:
    ld.param.f32 %t0, [alpha]; ld.param.f32 %t1, [beta];
    ld.param.u64 %rd6, [C_ptr]; ld.param.u32 %r12, [ldc];
    ld.param.u64 %rd7, [bias_ptr]; ld.param.u32 %r13, [act_mode];
    setp.ne.f32 %p5, %t1, 0f00000000; setp.ne.u64 %p6, %rd7, 0;
    shl.b32 %r14, %r1, 2; add.u32 %r14, %r3, %r14;
    shl.b32 %r15, %r0, 2; add.u32 %r15, %r4, %r15;

    mov.f32 %b0, 0f00000000; mov.f32 %b1, 0f00000000; mov.f32 %b2, 0f00000000; mov.f32 %b3, 0f00000000;
    @!%p6 bra V3_NB;
    add.u32 %r21,%r15,0; setp.lt.u32 %p7,%r21,%r6; @!%p7 bra V3NB0; mul.wide.u32 %rd8,%r21,4; add.s64 %rd9,%rd7,%rd8; ld.global.f32 %b0,[%rd9];
V3NB0:
    add.u32 %r21,%r15,1; setp.lt.u32 %p7,%r21,%r6; @!%p7 bra V3NB1; mul.wide.u32 %rd8,%r21,4; add.s64 %rd9,%rd7,%rd8; ld.global.f32 %b1,[%rd9];
V3NB1:
    add.u32 %r21,%r15,2; setp.lt.u32 %p7,%r21,%r6; @!%p7 bra V3NB2; mul.wide.u32 %rd8,%r21,4; add.s64 %rd9,%rd7,%rd8; ld.global.f32 %b2,[%rd9];
V3NB2:
    add.u32 %r21,%r15,3; setp.lt.u32 %p7,%r21,%r6; @!%p7 bra V3NB3; mul.wide.u32 %rd8,%r21,4; add.s64 %rd9,%rd7,%rd8; ld.global.f32 %b3,[%rd9];
V3NB3:
V3_NB:
    fma.rn.f32 %c0,%c0,%t0,%b0; fma.rn.f32 %c1,%c1,%t0,%b1; fma.rn.f32 %c2,%c2,%t0,%b2; fma.rn.f32 %c3,%c3,%t0,%b3;
    fma.rn.f32 %c4,%c4,%t0,%b0; fma.rn.f32 %c5,%c5,%t0,%b1; fma.rn.f32 %c6,%c6,%t0,%b2; fma.rn.f32 %c7,%c7,%t0,%b3;
    fma.rn.f32 %c8,%c8,%t0,%b0; fma.rn.f32 %c9,%c9,%t0,%b1; fma.rn.f32 %c10,%c10,%t0,%b2; fma.rn.f32 %c11,%c11,%t0,%b3;
    fma.rn.f32 %c12,%c12,%t0,%b0; fma.rn.f32 %c13,%c13,%t0,%b1; fma.rn.f32 %c14,%c14,%t0,%b2; fma.rn.f32 %c15,%c15,%t0,%b3;

    setp.eq.u32 %p7, %r13, 0; @%p5 bra V3_SL; @!%p7 bra V3_SL;
    add.u32 %r21, %r14, 3; add.u32 %r22, %r15, 3;
    setp.lt.u32 %p8, %r21, %r5; setp.lt.u32 %p9, %r22, %r6; and.pred %p8, %p8, %p9; @!%p8 bra V3_SL;
    and.b32 %r23, %r12, 3; setp.eq.u32 %p9, %r23, 0; @!%p9 bra V3_SL;
    and.b64 %rd2, %rd6, 15; setp.eq.u64 %p9, %rd2, 0; @!%p9 bra V3_SL;
    mad.lo.s32 %r24, %r14, %r12, %r15; mul.wide.u32 %rd8, %r24, 4; add.s64 %rd9, %rd6, %rd8; mul.wide.u32 %rd2, %r12, 4;
    st.global.v4.f32 [%rd9], {%c0,%c1,%c2,%c3};   add.s64 %rd9, %rd9, %rd2;
    st.global.v4.f32 [%rd9], {%c4,%c5,%c6,%c7};   add.s64 %rd9, %rd9, %rd2;
    st.global.v4.f32 [%rd9], {%c8,%c9,%c10,%c11}; add.s64 %rd9, %rd9, %rd2;
    st.global.v4.f32 [%rd9], {%c12,%c13,%c14,%c15};
    ret;

V3_SL:
    mov.u64 %rd5, sA; mul.wide.u32 %rd4, %r2, 16; add.u64 %rd5, %rd5, %rd4;
    mov.u32 %r20, 0;
V3_ROW:
    setp.eq.u32 %p8, %r20, 0; @!%p8 bra V3R1; st.shared.v4.f32 [%rd5], {%c0,%c1,%c2,%c3}; bra V3R_GO;
V3R1: setp.eq.u32 %p8, %r20, 1; @!%p8 bra V3R2; st.shared.v4.f32 [%rd5], {%c4,%c5,%c6,%c7}; bra V3R_GO;
V3R2: setp.eq.u32 %p8, %r20, 2; @!%p8 bra V3R3; st.shared.v4.f32 [%rd5], {%c8,%c9,%c10,%c11}; bra V3R_GO;
V3R3: st.shared.v4.f32 [%rd5], {%c12,%c13,%c14,%c15};
V3R_GO:
    add.u32 %r21, %r14, %r20; setp.ge.u32 %p8, %r21, %r5; @%p8 bra V3_NR;
    mov.u32 %r22, 0;
V3_COL:
    add.u32 %r23, %r15, %r22; setp.ge.u32 %p9, %r23, %r6; @%p9 bra V3_NC;
    mul.wide.u32 %rd2, %r22, 4; add.u64 %rd2, %rd5, %rd2; ld.shared.f32 %t2, [%rd2];
    mad.lo.s32 %r25, %r21, %r12, %r23; mul.wide.u32 %rd8, %r25, 4; add.s64 %rd9, %rd6, %rd8;
    @!%p5 bra V3_NBETA; ld.global.f32 %t3, [%rd9]; fma.rn.f32 %t2, %t1, %t3, %t2;
V3_NBETA:
    setp.eq.u32 %p7, %r13, 1; @!%p7 bra V3_CG; max.f32 %t2, %t2, 0f00000000; bra V3_WR;
V3_CG: setp.eq.u32 %p7, %r13, 2; @!%p7 bra V3_CS;
    mul.f32 %t4,%t2,0fBFD9DB23; mul.f32 %t4,%t4,0f3FB8AA3B; ex2.approx.f32 %t5,%t4; add.f32 %t5,%t5,0f3F800000; rcp.approx.f32 %t5,%t5; mul.f32 %t2,%t2,%t5; bra V3_WR;
V3_CS: setp.eq.u32 %p7, %r13, 3; @!%p7 bra V3_WR;
    neg.f32 %t4,%t2; mul.f32 %t4,%t4,0f3FB8AA3B; ex2.approx.f32 %t5,%t4; add.f32 %t5,%t5,0f3F800000; rcp.approx.f32 %t5,%t5; mul.f32 %t2,%t2,%t5;
V3_WR: st.global.f32 [%rd9], %t2;
V3_NC: add.u32 %r22, %r22, 1; setp.lt.u32 %p9, %r22, 4; @%p9 bra V3_COL;
V3_NR: add.u32 %r20, %r20, 1; setp.lt.u32 %p8, %r20, 4; @%p8 bra V3_ROW;
    ret;
}
)PTX";

inline constexpr const char* kKeplerCorePtxPart3 = R"PTX(
// ----------------------------------------------------------------------------
// 5. Elementwise, Fill, Broadcast & Activation Kernels (Forward & Backward)
// ----------------------------------------------------------------------------
.visible .entry fill_f32(.param .u64 o, .param .u64 n, .param .f32 val) {
    .reg .pred %p; .reg .u64 %rd<4>; .reg .u32 %r<4>; .reg .f32 %f0;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_FIL;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [o]; ld.param.f32 %f0, [val];
    add.u64 %rd3, %rd3, %rd2; st.global.f32 [%rd3], %f0;
D_FIL: ret;
}

.visible .entry add_f32(.param .u64 a, .param .u64 b, .param .u64 o, .param .u64 n, .param .f32 alpha) {
    .reg .pred %p; .reg .u64 %rd<8>; .reg .u32 %r<4>; .reg .f32 %f<4>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_ADD;
    shl.b64 %rd2, %rd0, 2;
    ld.param.u64 %rd3, [a]; ld.param.u64 %rd4, [b]; ld.param.u64 %rd5, [o]; ld.param.f32 %f2, [alpha];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4]; fma.rn.f32 %f3, %f1, %f2, %f0; st.global.f32 [%rd5], %f3;
D_ADD: ret;
}

.visible .entry add_scalar_f32(.param .u64 x, .param .u64 o, .param .u64 n, .param .f32 s) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_ADDS;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x]; ld.param.u64 %rd4, [o]; ld.param.f32 %f1, [s];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; add.f32 %f2, %f0, %f1; st.global.f32 [%rd4], %f2;
D_ADDS: ret;
}

.visible .entry sub_f32(.param .u64 a, .param .u64 b, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<8>; .reg .u32 %r<4>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_SUB;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [a]; ld.param.u64 %rd4, [b]; ld.param.u64 %rd5, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4]; sub.f32 %f2, %f0, %f1; st.global.f32 [%rd5], %f2;
D_SUB: ret;
}

.visible .entry mul_f32(.param .u64 a, .param .u64 b, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<8>; .reg .u32 %r<4>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_MUL;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [a]; ld.param.u64 %rd4, [b]; ld.param.u64 %rd5, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4]; mul.f32 %f2, %f0, %f1; st.global.f32 [%rd5], %f2;
D_MUL: ret;
}

.visible .entry div_f32(.param .u64 a, .param .u64 b, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<8>; .reg .u32 %r<4>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_DIV;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [a]; ld.param.u64 %rd4, [b]; ld.param.u64 %rd5, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4]; div.rn.f32 %f2, %f0, %f1; st.global.f32 [%rd5], %f2;
D_DIV: ret;
}

.visible .entry scale_f32(.param .u64 x, .param .u64 o, .param .u64 n, .param .f32 s) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_SC;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x]; ld.param.u64 %rd4, [o]; ld.param.f32 %f1, [s];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; mul.f32 %f2, %f0, %f1; st.global.f32 [%rd4], %f2;
D_SC: ret;
}

.visible .entry square_f32(.param .u64 x, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_SQ;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x]; ld.param.u64 %rd4, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; mul.f32 %f1, %f0, %f0; st.global.f32 [%rd4], %f1;
D_SQ: ret;
}

.visible .entry add_bias_row(.param .u64 x, .param .u64 b, .param .u64 o, .param .u32 rows, .param .u32 cols, .param .f32 alpha) {
    .reg .pred %p; .reg .u32 %r<8>; .reg .u64 %rd<7>; .reg .f32 %f<4>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [rows]; ld.param.u32 %r5, [cols]; mul.lo.u32 %r6, %r4, %r5;
    setp.ge.u32 %p, %r3, %r6; @%p bra D_BR;
    rem.u32 %r7, %r3, %r5;
    ld.param.u64 %rd0, [x]; ld.param.u64 %rd1, [b]; ld.param.u64 %rd2, [o]; ld.param.f32 %f3, [alpha];
    mul.wide.u32 %rd3, %r3, 4; mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd0, %rd0, %rd3; add.u64 %rd1, %rd1, %rd4; add.u64 %rd2, %rd2, %rd3;
    ld.global.f32 %f0, [%rd0]; ld.global.f32 %f1, [%rd1]; fma.rn.f32 %f2, %f1, %f3, %f0; st.global.f32 [%rd2], %f2;
D_BR: ret;
}

.visible .entry mul_bias_row(.param .u64 x, .param .u64 v, .param .u64 o, .param .u32 rows, .param .u32 cols) {
    .reg .pred %p; .reg .u32 %r<8>; .reg .u64 %rd<7>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [rows]; ld.param.u32 %r5, [cols]; mul.lo.u32 %r6, %r4, %r5;
    setp.ge.u32 %p, %r3, %r6; @%p bra D_MBR;
    rem.u32 %r7, %r3, %r5;
    ld.param.u64 %rd0, [x]; ld.param.u64 %rd1, [v]; ld.param.u64 %rd2, [o];
    mul.wide.u32 %rd3, %r3, 4; mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd0, %rd0, %rd3; add.u64 %rd1, %rd1, %rd4; add.u64 %rd2, %rd2, %rd3;
    ld.global.f32 %f0, [%rd0]; ld.global.f32 %f1, [%rd1]; mul.f32 %f2, %f0, %f1; st.global.f32 [%rd2], %f2;
D_MBR: ret;
}

.visible .entry add_bias_nchw(.param .u64 x, .param .u64 b, .param .u64 o, .param .u32 N, .param .u32 C, .param .u32 HW) {
    .reg .pred %p; .reg .u32 %r<10>; .reg .u64 %rd<7>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [N]; ld.param.u32 %r5, [C]; ld.param.u32 %r6, [HW];
    mul.lo.u32 %r7, %r5, %r6; mul.lo.u32 %r8, %r4, %r7;
    setp.ge.u32 %p, %r3, %r8; @%p bra D_BNCHW;
    div.u32 %r9, %r3, %r6; rem.u32 %r9, %r9, %r5; // channel c = (idx / HW) % C
    ld.param.u64 %rd0, [x]; ld.param.u64 %rd1, [b]; ld.param.u64 %rd2, [o];
    mul.wide.u32 %rd3, %r3, 4; mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd0, %rd0, %rd3; add.u64 %rd1, %rd1, %rd4; add.u64 %rd2, %rd2, %rd3;
    ld.global.f32 %f0, [%rd0]; ld.global.f32 %f1, [%rd1]; add.f32 %f2, %f0, %f1; st.global.f32 [%rd2], %f2;
D_BNCHW: ret;
}

.visible .entry binary_bcast_2d(
    .param .u64 a, .param .u64 b, .param .u64 o,
    .param .u32 rows, .param .u32 cols,
    .param .u32 sa_r, .param .u32 sa_c, .param .u32 sb_r, .param .u32 sb_c,
    .param .u32 op
) {
    .reg .pred %p<4>; .reg .u32 %r<16>; .reg .u64 %rd<8>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [rows]; ld.param.u32 %r5, [cols]; mul.lo.u32 %r6, %r4, %r5;
    setp.ge.u32 %p0, %r3, %r6; @%p0 bra D_BB2;
    div.u32 %r7, %r3, %r5; rem.u32 %r8, %r3, %r5; // r, c
    ld.param.u32 %r9,  [sa_r]; ld.param.u32 %r10, [sa_c];
    ld.param.u32 %r11, [sb_r]; ld.param.u32 %r12, [sb_c];
    mul.lo.u32 %r13, %r7, %r9;  mad.lo.u32 %r13, %r8, %r10, %r13;
    mul.lo.u32 %r14, %r7, %r11; mad.lo.u32 %r14, %r8, %r12, %r14;
    ld.param.u64 %rd0, [a]; ld.param.u64 %rd1, [b]; ld.param.u64 %rd2, [o];
    mul.wide.u32 %rd3, %r13, 4; add.u64 %rd0, %rd0, %rd3; ld.global.f32 %f0, [%rd0];
    mul.wide.u32 %rd4, %r14, 4; add.u64 %rd1, %rd1, %rd4; ld.global.f32 %f1, [%rd1];
    ld.param.u32 %r15, [op];
    setp.eq.u32 %p1, %r15, 0; @!%p1 bra BB_SUB; add.f32 %f2, %f0, %f1; bra BB_ST;
BB_SUB: setp.eq.u32 %p1, %r15, 1; @!%p1 bra BB_MUL; sub.f32 %f2, %f0, %f1; bra BB_ST;
BB_MUL: setp.eq.u32 %p1, %r15, 2; @!%p1 bra BB_DIV; mul.f32 %f2, %f0, %f1; bra BB_ST;
BB_DIV: div.rn.f32 %f2, %f0, %f1;
BB_ST: mul.wide.u32 %rd5, %r3, 4; add.u64 %rd2, %rd2, %rd5; st.global.f32 [%rd2], %f2;
D_BB2: ret;
}
)PTX";

inline constexpr const char* kKeplerCorePtxPart3a = R"PTX(
.visible .entry relu_f32(.param .u64 x, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_RL;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x]; ld.param.u64 %rd4, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; max.f32 %f1, %f0, 0f00000000; st.global.f32 [%rd4], %f1;
D_RL: ret;
}

.visible .entry relu_bwd(.param .u64 go, .param .u64 x, .param .u64 gi, .param .u64 n) {
    .reg .pred %p<2>; .reg .u64 %rd<7>; .reg .u32 %r<4>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p0, %rd0, %rd1; @%p0 bra D_RLB;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [go]; ld.param.u64 %rd4, [x]; ld.param.u64 %rd5, [gi];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4];
    setp.gt.f32 %p1, %f1, 0f00000000; selp.f32 %f2, %f0, 0f00000000, %p1; st.global.f32 [%rd5], %f2;
D_RLB: ret;
}

.visible .entry gelu_f32(.param .u64 x, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .f32 %f<10>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_GL;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x]; ld.param.u64 %rd4, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, %f0; mul.f32 %f1, %f1, %f0;
    fma.rn.f32 %f2, %f1, 0f3D372713, %f0; mul.f32 %f2, %f2, 0f3F4C422A;
    mul.f32 %f3, %f2, 0fC0000000; mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f3; add.f32 %f5, %f4, 0f3F800000; rcp.approx.f32 %f5, %f5;
    mul.f32 %f6, %f0, %f5; st.global.f32 [%rd4], %f6;
D_GL: ret;
}

.visible .entry gelu_bwd(.param .u64 go, .param .u64 x, .param .u64 gi, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<7>; .reg .u32 %r<4>; .reg .f32 %f<12>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_GLB;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [go]; ld.param.u64 %rd4, [x]; ld.param.u64 %rd5, [gi];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4];
    mul.f32 %f2, %f1, %f1; mul.f32 %f3, %f2, %f1;
    fma.rn.f32 %f4, %f3, 0f3D372713, %f1; mul.f32 %f4, %f4, 0f3F4C422A;
    mul.f32 %f5, %f4, 0fC0000000; mul.f32 %f5, %f5, 0f3FB8AA3B; ex2.approx.f32 %f5, %f5;
    add.f32 %f5, %f5, 0f3F800000; rcp.approx.f32 %f6, %f5;
    sub.f32 %f7, 0f3F800000, %f6; mul.f32 %f7, %f7, %f6;
    fma.rn.f32 %f8, %f2, 0f3E095CA7, 0f3F800000; mul.f32 %f8, %f8, 0f3FCC422A;
    mul.f32 %f9, %f1, %f7; fma.rn.f32 %f10, %f9, %f8, %f6; mul.f32 %f11, %f0, %f10;
    st.global.f32 [%rd5], %f11;
D_GLB: ret;
}

.visible .entry silu_f32(.param .u64 x, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .f32 %f<5>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_SL;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x]; ld.param.u64 %rd4, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; neg.f32 %f1, %f0; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f2, %f1;
    add.f32 %f2, %f2, 0f3F800000; rcp.approx.f32 %f3, %f2; mul.f32 %f4, %f0, %f3; st.global.f32 [%rd4], %f4;
D_SL: ret;
}

.visible .entry silu_bwd(.param .u64 go, .param .u64 x, .param .u64 gi, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<7>; .reg .u32 %r<4>; .reg .f32 %f<8>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_SLB;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [go]; ld.param.u64 %rd4, [x]; ld.param.u64 %rd5, [gi];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4];
    neg.f32 %f2, %f1; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 0f3F800000; rcp.approx.f32 %f4, %f3;
    sub.f32 %f5, 0f3F800000, %f4; mul.f32 %f5, %f5, %f1; add.f32 %f5, %f5, 0f3F800000;
    mul.f32 %f6, %f4, %f5; mul.f32 %f7, %f0, %f6; st.global.f32 [%rd5], %f7;
D_SLB: ret;
}

.visible .entry sigmoid_f32(.param .u64 x, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .f32 %f<4>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_SG;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x]; ld.param.u64 %rd4, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; neg.f32 %f1, %f0; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f2, %f1;
    add.f32 %f2, %f2, 0f3F800000; rcp.approx.f32 %f3, %f2; st.global.f32 [%rd4], %f3;
D_SG: ret;
}

.visible .entry tanh_f32(.param .u64 x, .param .u64 o, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .f32 %f<5>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_TH;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x]; ld.param.u64 %rd4, [o];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; mul.f32 %f1, %f0, 0fC0000000; mul.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f1; add.f32 %f2, %f2, 0f3F800000; rcp.approx.f32 %f3, %f2;
    fma.rn.f32 %f4, %f3, 0f40000000, 0fBF800000; st.global.f32 [%rd4], %f4;
D_TH: ret;
}
)PTX";

inline constexpr const char* kKeplerCorePtxPart3b = R"PTX(
// ----------------------------------------------------------------------------
// 6. Reductions & Normalizations (Forward & Backward, Warp-Shuffle shfl.bfly!)
// ----------------------------------------------------------------------------
.visible .entry sum_all_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n, .param .f32 scale) {
    .shared .align 16 .f32 sSum[8];
    .reg .pred %p<4>; .reg .u32 %r<8>; .reg .u64 %rd<8>; .reg .f32 %f<6>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    and.b32 %r4, %r2, 31; shr.u32 %r5, %r2, 5;
    ld.param.u64 %rd0, [x_ptr]; ld.param.u64 %rd1, [n];
    mov.f32 %f0, 0f00000000;
    cvt.u64.u32 %rd2, %r3;
    setp.ge.u64 %p0, %rd2, %rd1; @%p0 bra SA_RED;
    shl.b64 %rd3, %rd2, 2; add.u64 %rd4, %rd0, %rd3; ld.global.f32 %f0, [%rd4];
SA_RED:
    shfl.bfly.b32 %f1, %f0, 16, 31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 8,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 4,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 2,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 1,  31; add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p1, %r4, 0; @!%p1 bra SA_W;
    mul.wide.u32 %rd5, %r5, 4; mov.u64 %rd6, sSum; add.u64 %rd6, %rd6, %rd5; st.shared.f32 [%rd6], %f0;
SA_W: bar.sync 0;
    setp.eq.u32 %p2, %r2, 0; @!%p2 bra D_SA;
    ld.shared.f32 %f2, [sSum + 0]; ld.shared.f32 %f1, [sSum + 4]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sSum + 8]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sSum + 12]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sSum + 16]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sSum + 20]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sSum + 24]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sSum + 28]; add.f32 %f2, %f2, %f1;
    ld.param.f32 %f3, [scale]; mul.f32 %f2, %f2, %f3;
    ld.param.u64 %rd7, [out_ptr];
    atom.global.add.f32 %f4, [%rd7], %f2;
D_SA: ret;
}

.visible .entry sum_dim0_f32(.param .u64 x_ptr, .param .u64 o_ptr, .param .u32 rows, .param .u32 cols) {
    .reg .pred %p<2>; .reg .u32 %r<8>; .reg .u64 %rd<7>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [rows]; ld.param.u32 %r5, [cols];
    setp.ge.u32 %p0, %r3, %r5; @%p0 bra D_SD0;
    ld.param.u64 %rd0, [x_ptr]; ld.param.u64 %rd1, [o_ptr];
    mul.wide.u32 %rd2, %r3, 4; add.u64 %rd3, %rd0, %rd2;
    mul.wide.u32 %rd4, %r5, 4;
    mov.f32 %f0, 0f00000000; mov.u32 %r6, 0;
SD0_L: setp.ge.u32 %p1, %r6, %r4; @%p1 bra SD0_ST;
    ld.global.f32 %f1, [%rd3]; add.f32 %f0, %f0, %f1;
    add.u64 %rd3, %rd3, %rd4; add.u32 %r6, %r6, 1; bra SD0_L;
SD0_ST:
    add.u64 %rd5, %rd1, %rd2; st.global.f32 [%rd5], %f0;
D_SD0: ret;
}

.visible .entry softmax_row(.param .u64 x_ptr, .param .u64 o_ptr, .param .u32 rows, .param .u32 cols) {
    .shared .align 16 .f32 sRed[8];
    .reg .pred %p<4>; .reg .u32 %r<10>; .reg .u64 %rd<8>; .reg .f32 %f<10>;
    mov.u32 %r0, %ctaid.x; ld.param.u32 %r1, [rows]; setp.ge.u32 %p0, %r0, %r1; @%p0 bra D_SM;
    ld.param.u32 %r2, [cols]; mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    ld.param.u64 %rd0, [x_ptr]; ld.param.u64 %rd1, [o_ptr];
    mul.lo.u32 %r6, %r0, %r2; mul.wide.u32 %rd2, %r6, 4; add.u64 %rd0, %rd0, %rd2; add.u64 %rd1, %rd1, %rd2;

    mov.f32 %f0, 0fFF7FFFFF; mov.u32 %r7, %r3;
SM_MAX_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra SM_MAX_R;
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd4, %rd0, %rd3; ld.global.f32 %f1, [%rd4]; max.f32 %f0, %f0, %f1;
    add.u32 %r7, %r7, 256; bra SM_MAX_L;
SM_MAX_R:
    shfl.bfly.b32 %f1, %f0, 16, 31; max.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 8,  31; max.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 4,  31; max.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 2,  31; max.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 1,  31; max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r4, 0; @!%p2 bra SM_M_W; mul.wide.u32 %rd6, %r5, 4; mov.u64 %rd7, sRed; add.u64 %rd7, %rd7, %rd6; st.shared.f32 [%rd7], %f0;
SM_M_W: bar.sync 0;
    ld.shared.f32 %f2, [sRed + 0]; ld.shared.f32 %f1, [sRed + 4]; max.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sRed + 8]; max.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sRed + 12]; max.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sRed + 16]; max.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sRed + 20]; max.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sRed + 24]; max.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sRed + 28]; max.f32 %f2, %f2, %f1;
    bar.sync 0;

    mov.f32 %f3, 0f00000000; mov.u32 %r7, %r3;
SM_SUM_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra SM_SUM_R;
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd4, %rd0, %rd3; add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4]; sub.f32 %f1, %f1, %f2; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f4, %f1;
    st.global.f32 [%rd5], %f4; add.f32 %f3, %f3, %f4; add.u32 %r7, %r7, 256; bra SM_SUM_L;
SM_SUM_R:
    shfl.bfly.b32 %f4, %f3, 16, 31; add.f32 %f3, %f3, %f4;
    shfl.bfly.b32 %f4, %f3, 8,  31; add.f32 %f3, %f3, %f4;
    shfl.bfly.b32 %f4, %f3, 4,  31; add.f32 %f3, %f3, %f4;
    shfl.bfly.b32 %f4, %f3, 2,  31; add.f32 %f3, %f3, %f4;
    shfl.bfly.b32 %f4, %f3, 1,  31; add.f32 %f3, %f3, %f4;
    @!%p2 bra SM_S_W; mul.wide.u32 %rd6, %r5, 4; mov.u64 %rd7, sRed; add.u64 %rd7, %rd7, %rd6; st.shared.f32 [%rd7], %f3;
SM_S_W: bar.sync 0;
    ld.shared.f32 %f5, [sRed + 0]; ld.shared.f32 %f4, [sRed + 4]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [sRed + 8]; add.f32 %f5, %f5, %f4; ld.shared.f32 %f4, [sRed + 12]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [sRed + 16]; add.f32 %f5, %f5, %f4; ld.shared.f32 %f4, [sRed + 20]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [sRed + 24]; add.f32 %f5, %f5, %f4; ld.shared.f32 %f4, [sRed + 28]; add.f32 %f5, %f5, %f4;
    rcp.rn.f32 %f6, %f5;
    mov.u32 %r7, %r3;
SM_NRM_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra D_SM;
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd5, %rd1, %rd3; ld.global.f32 %f4, [%rd5]; mul.f32 %f4, %f4, %f6; st.global.f32 [%rd5], %f4;
    add.u32 %r7, %r7, 256; bra SM_NRM_L;
D_SM: ret;
}

.visible .entry softmax_bwd_row(.param .u64 dy_ptr, .param .u64 y_ptr, .param .u64 dx_ptr, .param .u32 rows, .param .u32 cols) {
    .shared .align 16 .f32 sSB[8];
    .reg .pred %p<4>; .reg .u32 %r<10>; .reg .u64 %rd<10>; .reg .f32 %f<8>;
    mov.u32 %r0, %ctaid.x; ld.param.u32 %r1, [rows]; setp.ge.u32 %p0, %r0, %r1; @%p0 bra D_SMB;
    ld.param.u32 %r2, [cols]; mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    ld.param.u64 %rd0, [dy_ptr]; ld.param.u64 %rd1, [y_ptr]; ld.param.u64 %rd2, [dx_ptr];
    mul.lo.u32 %r6, %r0, %r2; mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd0, %rd0, %rd3; add.u64 %rd1, %rd1, %rd3; add.u64 %rd2, %rd2, %rd3;

    mov.f32 %f0, 0f00000000; mov.u32 %r7, %r3;
SMB_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra SMB_R;
    mul.wide.u32 %rd4, %r7, 4; add.u64 %rd5, %rd0, %rd4; add.u64 %rd6, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5]; ld.global.f32 %f2, [%rd6]; fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r7, %r7, 256; bra SMB_L;
SMB_R:
    shfl.bfly.b32 %f1, %f0, 16, 31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 8,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 4,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 2,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 1,  31; add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r4, 0; @!%p2 bra SMB_W; mul.wide.u32 %rd7, %r5, 4; mov.u64 %rd8, sSB; add.u64 %rd8, %rd8, %rd7; st.shared.f32 [%rd8], %f0;
SMB_W: bar.sync 0;
    ld.shared.f32 %f3, [sSB + 0]; ld.shared.f32 %f1, [sSB + 4]; add.f32 %f3, %f3, %f1;
    ld.shared.f32 %f1, [sSB + 8]; add.f32 %f3, %f3, %f1; ld.shared.f32 %f1, [sSB + 12]; add.f32 %f3, %f3, %f1;
    ld.shared.f32 %f1, [sSB + 16]; add.f32 %f3, %f3, %f1; ld.shared.f32 %f1, [sSB + 20]; add.f32 %f3, %f3, %f1;
    ld.shared.f32 %f1, [sSB + 24]; add.f32 %f3, %f3, %f1; ld.shared.f32 %f1, [sSB + 28]; add.f32 %f3, %f3, %f1;
    mov.u32 %r7, %r3;
SMB_O: setp.ge.u32 %p1, %r7, %r2; @%p1 bra D_SMB;
    mul.wide.u32 %rd4, %r7, 4; add.u64 %rd5, %rd0, %rd4; add.u64 %rd6, %rd1, %rd4; add.u64 %rd7, %rd2, %rd4;
    ld.global.f32 %f1, [%rd5]; ld.global.f32 %f2, [%rd6]; sub.f32 %f4, %f1, %f3; mul.f32 %f5, %f2, %f4;
    st.global.f32 [%rd7], %f5; add.u32 %r7, %r7, 256; bra SMB_O;
D_SMB: ret;
}
)PTX";

inline constexpr const char* kKeplerCorePtxPart3c = R"PTX(
.visible .entry layernorm_row(
    .param .u64 x_ptr, .param .u64 w_ptr, .param .u64 b_ptr,
    .param .u64 o_ptr, .param .u64 mean_ptr, .param .u64 rstd_ptr,
    .param .u32 rows, .param .u32 cols, .param .f32 eps
) {
    .shared .align 16 .f32 sM[8];
    .reg .pred %p<6>; .reg .u32 %r<10>; .reg .u64 %rd<12>; .reg .f32 %f<12>;
    mov.u32 %r0, %ctaid.x; ld.param.u32 %r1, [rows]; setp.ge.u32 %p0, %r0, %r1; @%p0 bra D_LN;
    ld.param.u32 %r2, [cols]; mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    ld.param.u64 %rd0, [x_ptr]; ld.param.u64 %rd1, [o_ptr];
    mul.lo.u32 %r6, %r0, %r2; mul.wide.u32 %rd2, %r6, 4; add.u64 %rd0, %rd0, %rd2; add.u64 %rd1, %rd1, %rd2;

    mov.f32 %f0, 0f00000000; mov.u32 %r7, %r3;
LN_M_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra LN_M_R;
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd4, %rd0, %rd3; ld.global.f32 %f1, [%rd4]; add.f32 %f0, %f0, %f1;
    add.u32 %r7, %r7, 256; bra LN_M_L;
LN_M_R:
    shfl.bfly.b32 %f1, %f0, 16, 31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 8,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 4,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 2,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 1,  31; add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r4, 0; @!%p2 bra LN_MW; mul.wide.u32 %rd10, %r5, 4; mov.u64 %rd11, sM; add.u64 %rd11, %rd11, %rd10; st.shared.f32 [%rd11], %f0;
LN_MW: bar.sync 0;
    ld.shared.f32 %f2, [sM + 0]; ld.shared.f32 %f1, [sM + 4]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sM + 8]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sM + 12]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sM + 16]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sM + 20]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sM + 24]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sM + 28]; add.f32 %f2, %f2, %f1;
    cvt.rn.f32.u32 %f3, %r2; rcp.rn.f32 %f3, %f3; mul.f32 %f2, %f2, %f3; bar.sync 0;

    mov.f32 %f4, 0f00000000; mov.u32 %r7, %r3;
LN_V_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra LN_V_R;
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd4, %rd0, %rd3; ld.global.f32 %f1, [%rd4]; sub.f32 %f1, %f1, %f2;
    fma.rn.f32 %f4, %f1, %f1, %f4; add.u32 %r7, %r7, 256; bra LN_V_L;
LN_V_R:
    shfl.bfly.b32 %f1, %f4, 16, 31; add.f32 %f4, %f4, %f1;
    shfl.bfly.b32 %f1, %f4, 8,  31; add.f32 %f4, %f4, %f1;
    shfl.bfly.b32 %f1, %f4, 4,  31; add.f32 %f4, %f4, %f1;
    shfl.bfly.b32 %f1, %f4, 2,  31; add.f32 %f4, %f4, %f1;
    shfl.bfly.b32 %f1, %f4, 1,  31; add.f32 %f4, %f4, %f1;
    @!%p2 bra LN_VW; mul.wide.u32 %rd10, %r5, 4; mov.u64 %rd11, sM; add.u64 %rd11, %rd11, %rd10; st.shared.f32 [%rd11], %f4;
LN_VW: bar.sync 0;
    ld.shared.f32 %f5, [sM + 0]; ld.shared.f32 %f1, [sM + 4]; add.f32 %f5, %f5, %f1;
    ld.shared.f32 %f1, [sM + 8]; add.f32 %f5, %f5, %f1; ld.shared.f32 %f1, [sM + 12]; add.f32 %f5, %f5, %f1;
    ld.shared.f32 %f1, [sM + 16]; add.f32 %f5, %f5, %f1; ld.shared.f32 %f1, [sM + 20]; add.f32 %f5, %f5, %f1;
    ld.shared.f32 %f1, [sM + 24]; add.f32 %f5, %f5, %f1; ld.shared.f32 %f1, [sM + 28]; add.f32 %f5, %f5, %f1;
    ld.param.f32 %f6, [eps]; fma.rn.f32 %f5, %f5, %f3, %f6; rsqrt.approx.f32 %f7, %f5;

    setp.eq.u32 %p3, %r3, 0; @!%p3 bra LN_OUT;
    ld.param.u64 %rd5, [mean_ptr]; setp.ne.u64 %p4, %rd5, 0; @!%p4 bra LN_SR;
    mul.wide.u32 %rd6, %r0, 4; add.u64 %rd5, %rd5, %rd6; st.global.f32 [%rd5], %f2;
LN_SR: ld.param.u64 %rd5, [rstd_ptr]; setp.ne.u64 %p4, %rd5, 0; @!%p4 bra LN_OUT;
    mul.wide.u32 %rd6, %r0, 4; add.u64 %rd5, %rd5, %rd6; st.global.f32 [%rd5], %f7;
LN_OUT:
    ld.param.u64 %rd6, [w_ptr]; ld.param.u64 %rd7, [b_ptr]; setp.ne.u64 %p4, %rd6, 0; setp.ne.u64 %p5, %rd7, 0;
    mov.u32 %r7, %r3;
LN_O_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra D_LN;
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd4, %rd0, %rd3; add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f8, [%rd4]; sub.f32 %f8, %f8, %f2; mul.f32 %f8, %f8, %f7;
    @!%p4 bra LN_NW; add.u64 %rd8, %rd6, %rd3; ld.global.f32 %f9, [%rd8]; mul.f32 %f8, %f8, %f9;
LN_NW: @!%p5 bra LN_NB; add.u64 %rd9, %rd7, %rd3; ld.global.f32 %f10, [%rd9]; add.f32 %f8, %f8, %f10;
LN_NB: st.global.f32 [%rd5], %f8; add.u32 %r7, %r7, 256; bra LN_O_L;
D_LN: ret;
}

.visible .entry layernorm_bwd_row(
    .param .u64 dy_ptr, .param .u64 x_ptr, .param .u64 w_ptr,
    .param .u64 mean_ptr, .param .u64 rstd_ptr,
    .param .u64 dx_ptr, .param .u64 dw_ptr, .param .u64 db_ptr,
    .param .u32 rows, .param .u32 cols
) {
    .shared .align 16 .f32 sC1[8];
    .shared .align 16 .f32 sC2[8];
    .reg .pred %p<7>; .reg .u32 %r<10>; .reg .u64 %rd<14>; .reg .f32 %f<16>;
    mov.u32 %r0, %ctaid.x; ld.param.u32 %r1, [rows]; setp.ge.u32 %p0, %r0, %r1; @%p0 bra D_LNB;
    ld.param.u32 %r2, [cols]; mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    ld.param.u64 %rd0, [dy_ptr]; ld.param.u64 %rd1, [x_ptr]; ld.param.u64 %rd2, [dx_ptr];
    ld.param.u64 %rd3, [w_ptr];  setp.ne.u64 %p3, %rd3, 0; setp.ne.u64 %p6, %rd2, 0;
    mul.lo.u32 %r6, %r0, %r2; mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd0, %rd0, %rd4; add.u64 %rd1, %rd1, %rd4; add.u64 %rd2, %rd2, %rd4;

    // Load scalar mean & rstd for row %r0
    mul.wide.u32 %rd5, %r0, 4;
    ld.param.u64 %rd6, [mean_ptr]; add.u64 %rd6, %rd6, %rd5; ld.global.f32 %f2, [%rd6]; // mean
    ld.param.u64 %rd6, [rstd_ptr]; add.u64 %rd6, %rd6, %rd5; ld.global.f32 %f3, [%rd6]; // rstd

    ld.param.u64 %rd7, [dw_ptr]; setp.ne.u64 %p4, %rd7, 0;
    ld.param.u64 %rd8, [db_ptr]; setp.ne.u64 %p5, %rd8, 0;

    mov.f32 %f0, 0f00000000; // sum(g)
    mov.f32 %f1, 0f00000000; // sum(g * xhat)
    mov.u32 %r7, %r3;
LNB_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra LNB_R;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd10, %rd0, %rd9; ld.global.f32 %f4, [%rd10]; // dy
    add.u64 %rd11, %rd1, %rd9; ld.global.f32 %f5, [%rd11]; // x
    sub.f32 %f6, %f5, %f2; mul.f32 %f6, %f6, %f3;          // xhat = (x - mean) * rstd
    // Accumulate dweight & dbias via native sm_30 atomicAdd!
    @!%p4 bra LNB_NDW;
    mul.f32 %f7, %f4, %f6; add.u64 %rd12, %rd7, %rd9; atom.global.add.f32 %f15, [%rd12], %f7;
LNB_NDW:
    @!%p5 bra LNB_NDB;
    add.u64 %rd12, %rd8, %rd9; atom.global.add.f32 %f15, [%rd12], %f4;
LNB_NDB:
    mov.f32 %f8, %f4;
    @!%p3 bra LNB_NW1;
    add.u64 %rd12, %rd3, %rd9; ld.global.f32 %f9, [%rd12]; mul.f32 %f8, %f4, %f9; // g = dy * w
LNB_NW1:
    add.f32 %f0, %f0, %f8;
    fma.rn.f32 %f1, %f8, %f6, %f1;
    add.u32 %r7, %r7, 256; bra LNB_L;

LNB_R:
    shfl.bfly.b32 %f10, %f0, 16, 31; add.f32 %f0, %f0, %f10;
    shfl.bfly.b32 %f10, %f0, 8,  31; add.f32 %f0, %f0, %f10;
    shfl.bfly.b32 %f10, %f0, 4,  31; add.f32 %f0, %f0, %f10;
    shfl.bfly.b32 %f10, %f0, 2,  31; add.f32 %f0, %f0, %f10;
    shfl.bfly.b32 %f10, %f0, 1,  31; add.f32 %f0, %f0, %f10;

    shfl.bfly.b32 %f10, %f1, 16, 31; add.f32 %f1, %f1, %f10;
    shfl.bfly.b32 %f10, %f1, 8,  31; add.f32 %f1, %f1, %f10;
    shfl.bfly.b32 %f10, %f1, 4,  31; add.f32 %f1, %f1, %f10;
    shfl.bfly.b32 %f10, %f1, 2,  31; add.f32 %f1, %f1, %f10;
    shfl.bfly.b32 %f10, %f1, 1,  31; add.f32 %f1, %f1, %f10;

    setp.eq.u32 %p2, %r4, 0; @!%p2 bra LNB_W;
    mul.wide.u32 %rd12, %r5, 4;
    mov.u64 %rd13, sC1; add.u64 %rd13, %rd13, %rd12; st.shared.f32 [%rd13], %f0;
    mov.u64 %rd13, sC2; add.u64 %rd13, %rd13, %rd12; st.shared.f32 [%rd13], %f1;
LNB_W: bar.sync 0;
    ld.shared.f32 %f11, [sC1 + 0]; ld.shared.f32 %f10, [sC1 + 4]; add.f32 %f11, %f11, %f10;
    ld.shared.f32 %f10, [sC1 + 8]; add.f32 %f11, %f11, %f10; ld.shared.f32 %f10, [sC1 + 12]; add.f32 %f11, %f11, %f10;
    ld.shared.f32 %f10, [sC1 + 16]; add.f32 %f11, %f11, %f10; ld.shared.f32 %f10, [sC1 + 20]; add.f32 %f11, %f11, %f10;
    ld.shared.f32 %f10, [sC1 + 24]; add.f32 %f11, %f11, %f10; ld.shared.f32 %f10, [sC1 + 28]; add.f32 %f11, %f11, %f10;

    ld.shared.f32 %f12, [sC2 + 0]; ld.shared.f32 %f10, [sC2 + 4]; add.f32 %f12, %f12, %f10;
    ld.shared.f32 %f10, [sC2 + 8]; add.f32 %f12, %f12, %f10; ld.shared.f32 %f10, [sC2 + 12]; add.f32 %f12, %f12, %f10;
    ld.shared.f32 %f10, [sC2 + 16]; add.f32 %f12, %f12, %f10; ld.shared.f32 %f10, [sC2 + 20]; add.f32 %f12, %f12, %f10;
    ld.shared.f32 %f10, [sC2 + 24]; add.f32 %f12, %f12, %f10; ld.shared.f32 %f10, [sC2 + 28]; add.f32 %f12, %f12, %f10;

    cvt.rn.f32.u32 %f13, %r2; rcp.rn.f32 %f13, %f13;
    mul.f32 %f11, %f11, %f13; // c1 = mean(g)
    mul.f32 %f12, %f12, %f13; // c2 = mean(g * xhat)

    @!%p6 bra D_LNB;
    mov.u32 %r7, %r3;
LNB_O: setp.ge.u32 %p1, %r7, %r2; @%p1 bra D_LNB;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd10, %rd0, %rd9; ld.global.f32 %f4, [%rd10];
    add.u64 %rd11, %rd1, %rd9; ld.global.f32 %f5, [%rd11];
    sub.f32 %f6, %f5, %f2; mul.f32 %f6, %f6, %f3; // xhat
    mov.f32 %f8, %f4;
    @!%p3 bra LNB_NW2;
    add.u64 %rd12, %rd3, %rd9; ld.global.f32 %f9, [%rd12]; mul.f32 %f8, %f4, %f9;
LNB_NW2:
    sub.f32 %f14, %f8, %f11;
    neg.f32 %f10, %f12;
    fma.rn.f32 %f14, %f6, %f10, %f14; // g - c1 - xhat * c2
    mul.f32 %f14, %f14, %f3;          // * rstd
    add.u64 %rd12, %rd2, %rd9; st.global.f32 [%rd12], %f14;
    add.u32 %r7, %r7, 256; bra LNB_O;
D_LNB: ret;
}

.visible .entry rmsnorm_row(.param .u64 x_ptr, .param .u64 w_ptr, .param .u64 o_ptr, .param .u32 rows, .param .u32 cols, .param .f32 eps) {
    .shared .align 16 .f32 sR[8];
    .reg .pred %p<5>; .reg .u32 %r<10>; .reg .u64 %rd<10>; .reg .f32 %f<9>;
    mov.u32 %r0, %ctaid.x; ld.param.u32 %r1, [rows]; setp.ge.u32 %p0, %r0, %r1; @%p0 bra D_RM;
    ld.param.u32 %r2, [cols]; mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    ld.param.u64 %rd0, [x_ptr]; ld.param.u64 %rd1, [o_ptr];
    mul.lo.u32 %r6, %r0, %r2; mul.wide.u32 %rd2, %r6, 4; add.u64 %rd0, %rd0, %rd2; add.u64 %rd1, %rd1, %rd2;
    mov.f32 %f0, 0f00000000; mov.u32 %r7, %r3;
RM_L: setp.ge.u32 %p1, %r7, %r2; @%p1 bra RM_R;
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd4, %rd0, %rd3; ld.global.f32 %f1, [%rd4]; fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r7, %r7, 256; bra RM_L;
RM_R:
    shfl.bfly.b32 %f1, %f0, 16, 31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 8,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 4,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 2,  31; add.f32 %f0, %f0, %f1;
    shfl.bfly.b32 %f1, %f0, 1,  31; add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r4, 0; @!%p2 bra RM_W; mul.wide.u32 %rd8, %r5, 4; mov.u64 %rd9, sR; add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f0;
RM_W: bar.sync 0;
    ld.shared.f32 %f2, [sR + 0]; ld.shared.f32 %f1, [sR + 4]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sR + 8]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sR + 12]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sR + 16]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sR + 20]; add.f32 %f2, %f2, %f1;
    ld.shared.f32 %f1, [sR + 24]; add.f32 %f2, %f2, %f1; ld.shared.f32 %f1, [sR + 28]; add.f32 %f2, %f2, %f1;
    cvt.rn.f32.u32 %f3, %r2; rcp.rn.f32 %f3, %f3; ld.param.f32 %f4, [eps];
    fma.rn.f32 %f2, %f2, %f3, %f4; rsqrt.approx.f32 %f5, %f2;
    ld.param.u64 %rd6, [w_ptr]; setp.ne.u64 %p3, %rd6, 0; mov.u32 %r7, %r3;
RM_O: setp.ge.u32 %p1, %r7, %r2; @%p1 bra D_RM;
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd4, %rd0, %rd3; add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f6, [%rd4]; mul.f32 %f6, %f6, %f5;
    @!%p3 bra RM_NW; add.u64 %rd7, %rd6, %rd3; ld.global.f32 %f7, [%rd7]; mul.f32 %f6, %f6, %f7;
RM_NW: st.global.f32 [%rd5], %f6; add.u32 %r7, %r7, 256; bra RM_O;
D_RM: ret;
}
)PTX";

inline constexpr const char* kKeplerCorePtxPart4 = R"PTX(
// ----------------------------------------------------------------------------
// 7. Bank-Conflict-Free 2D Transpose, Im2Col, Col2Im, FP16/BF16, AdamW
// ----------------------------------------------------------------------------
.visible .entry transpose_2d(.param .u64 in_ptr, .param .u64 out_ptr, .param .u32 rows, .param .u32 cols) {
    .shared .align 16 .f32 tile[272];
    .reg .pred %p<4>; .reg .u32 %r<12>; .reg .u64 %rd<8>; .reg .f32 %f0;
    mov.u32 %r0, %tid.x; mov.u32 %r1, %tid.y; mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ctaid.y;
    ld.param.u32 %r4, [rows]; ld.param.u32 %r5, [cols];
    shl.b32 %r6, %r2, 4; add.u32 %r6, %r6, %r0; shl.b32 %r7, %r3, 4; add.u32 %r7, %r7, %r1;
    setp.lt.u32 %p0, %r7, %r4; setp.lt.u32 %p1, %r6, %r5; and.pred %p0, %p0, %p1; @!%p0 bra TR_SYNC;
    ld.param.u64 %rd0, [in_ptr]; mad.lo.u32 %r8, %r7, %r5, %r6; mul.wide.u32 %rd1, %r8, 4; add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f0, [%rd2];
    mad.lo.u32 %r9, %r1, 17, %r0; mul.wide.u32 %rd6, %r9, 4; mov.u64 %rd7, tile; add.u64 %rd7, %rd7, %rd6; st.shared.f32 [%rd7], %f0;
TR_SYNC: bar.sync 0;
    shl.b32 %r6, %r3, 4; add.u32 %r6, %r6, %r0; shl.b32 %r7, %r2, 4; add.u32 %r7, %r7, %r1;
    setp.lt.u32 %p2, %r6, %r4; setp.lt.u32 %p3, %r7, %r5; and.pred %p2, %p2, %p3; @!%p2 bra TR_DONE;
    mad.lo.u32 %r10, %r0, 17, %r1; mul.wide.u32 %rd6, %r10, 4; mov.u64 %rd7, tile; add.u64 %rd7, %rd7, %rd6; ld.shared.f32 %f0, [%rd7];
    ld.param.u64 %rd3, [out_ptr]; mad.lo.u32 %r11, %r7, %r4, %r6; mul.wide.u32 %rd4, %r11, 4; add.u64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f0;
TR_DONE: ret;
}

.visible .entry im2col_2d(
    .param .u64 im_ptr, .param .u32 C, .param .u32 H, .param .u32 W,
    .param .u32 kH, .param .u32 kW, .param .u32 padH, .param .u32 padW,
    .param .u32 strideH, .param .u32 strideW, .param .u32 outH, .param .u32 outW,
    .param .u64 col_ptr
) {
    .reg .pred %p<5>; .reg .s32 %r<26>; .reg .u64 %rd<6>; .reg .f32 %f0;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.s32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [C]; ld.param.u32 %r5, [outH]; ld.param.u32 %r6, [outW];
    mul.lo.s32 %r7, %r5, %r6; mul.lo.s32 %r8, %r4, %r7; setp.ge.s32 %p0, %r3, %r8; @%p0 bra I2C_DONE;
    rem.s32 %r9, %r3, %r6; div.s32 %r10, %r3, %r6; rem.s32 %r11, %r10, %r5; div.s32 %r12, %r10, %r5;
    ld.param.u32 %r13, [H]; ld.param.u32 %r14, [W]; ld.param.u32 %r15, [kH]; ld.param.u32 %r16, [kW];
    ld.param.u32 %r17, [padH]; ld.param.u32 %r18, [padW]; ld.param.u32 %r19, [strideH]; ld.param.u32 %r20, [strideW];
    ld.param.u64 %rd0, [im_ptr]; ld.param.u64 %rd1, [col_ptr];
    mul.lo.s32 %r21, %r11, %r19; sub.s32 %r21, %r21, %r17;
    mul.lo.s32 %r22, %r9,  %r20; sub.s32 %r22, %r22, %r18;
    mul.lo.s32 %r10, %r15, %r16; mul.lo.s32 %r10, %r12, %r10;
    mad.lo.s32 %r8,  %r11, %r6, %r9;
    mov.s32 %r23, 0;
I2C_I: mov.s32 %r24, 0;
I2C_J: add.s32 %r0, %r21, %r23; add.s32 %r1, %r22, %r24; mov.f32 %f0, 0f00000000;
    setp.ge.s32 %p1, %r0, 0; setp.lt.s32 %p2, %r0, %r13; and.pred %p1, %p1, %p2;
    setp.ge.s32 %p3, %r1, 0; setp.lt.s32 %p4, %r1, %r14; and.pred %p3, %p3, %p4;
    and.pred %p1, %p1, %p3; @!%p1 bra I2C_ST;
    mad.lo.s32 %r2, %r12, %r13, %r0; mad.lo.s32 %r2, %r2, %r14, %r1;
    mul.wide.s32 %rd2, %r2, 4; add.s64 %rd3, %rd0, %rd2; ld.global.f32 %f0, [%rd3];
I2C_ST: mad.lo.s32 %r25, %r23, %r16, %r24; add.s32 %r25, %r25, %r10; mad.lo.s32 %r25, %r25, %r7, %r8;
    mul.wide.s32 %rd4, %r25, 4; add.s64 %rd5, %rd1, %rd4; st.global.f32 [%rd5], %f0;
    add.s32 %r24, %r24, 1; setp.lt.s32 %p1, %r24, %r16; @%p1 bra I2C_J;
    add.s32 %r23, %r23, 1; setp.lt.s32 %p1, %r23, %r15; @%p1 bra I2C_I;
I2C_DONE: ret;
}

.visible .entry col2im_2d(
    .param .u64 col_ptr, .param .u32 C, .param .u32 H, .param .u32 W,
    .param .u32 kH, .param .u32 kW, .param .u32 padH, .param .u32 padW,
    .param .u32 strideH, .param .u32 strideW, .param .u32 outH, .param .u32 outW,
    .param .u64 im_ptr
) {
    .reg .pred %p<6>; .reg .s32 %r<26>; .reg .u64 %rd<6>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.s32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [C]; ld.param.u32 %r5, [H]; ld.param.u32 %r6, [W];
    mul.lo.s32 %r7, %r5, %r6; mul.lo.s32 %r8, %r4, %r7; setp.ge.s32 %p0, %r3, %r8; @%p0 bra C2I_DONE;
    rem.s32 %r9, %r3, %r6; div.s32 %r10, %r3, %r6; rem.s32 %r11, %r10, %r5; div.s32 %r12, %r10, %r5;
    ld.param.u32 %r13, [outH]; ld.param.u32 %r14, [outW]; ld.param.u32 %r15, [kH]; ld.param.u32 %r16, [kW];
    ld.param.u32 %r17, [padH]; ld.param.u32 %r18, [padW]; ld.param.u32 %r19, [strideH]; ld.param.u32 %r20, [strideW];
    ld.param.u64 %rd0, [col_ptr]; ld.param.u64 %rd1, [im_ptr];
    mul.lo.s32 %r7, %r13, %r14; mul.lo.s32 %r10, %r15, %r16; mul.lo.s32 %r10, %r12, %r10;
    add.s32 %r11, %r11, %r17; add.s32 %r9, %r9, %r18;
    mov.f32 %f0, 0f00000000; mov.s32 %r21, 0;
C2I_I: sub.s32 %r22, %r11, %r21; setp.lt.s32 %p1, %r22, 0; @%p1 bra C2I_NI;
    rem.s32 %r23, %r22, %r19; setp.ne.s32 %p1, %r23, 0; @%p1 bra C2I_NI;
    div.s32 %r22, %r22, %r19; setp.ge.s32 %p1, %r22, %r13; @%p1 bra C2I_NI;
    mov.s32 %r24, 0;
C2I_J: sub.s32 %r25, %r9, %r24; setp.lt.s32 %p2, %r25, 0; @%p2 bra C2I_NJ;
    rem.s32 %r0, %r25, %r20; setp.ne.s32 %p2, %r0, 0; @%p2 bra C2I_NJ;
    div.s32 %r25, %r25, %r20; setp.ge.s32 %p2, %r25, %r14; @%p2 bra C2I_NJ;
    mad.lo.s32 %r1, %r21, %r16, %r24; add.s32 %r1, %r1, %r10;
    mad.lo.s32 %r2, %r22, %r14, %r25; mad.lo.s32 %r1, %r1, %r7, %r2;
    mul.wide.s32 %rd2, %r1, 4; add.s64 %rd3, %rd0, %rd2; ld.global.f32 %f1, [%rd3]; add.f32 %f0, %f0, %f1;
C2I_NJ: add.s32 %r24, %r24, 1; setp.lt.s32 %p2, %r24, %r16; @%p2 bra C2I_J;
C2I_NI: add.s32 %r21, %r21, 1; setp.lt.s32 %p1, %r21, %r15; @%p1 bra C2I_I;
    mul.wide.s32 %rd4, %r3, 4; add.s64 %rd5, %rd1, %rd4; st.global.f32 [%rd5], %f0;
C2I_DONE: ret;
}

.visible .entry unpack_f16(.param .u64 src, .param .u64 dst, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .b16 %h0; .reg .f32 %f0;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_UF16;
    shl.b64 %rd2, %rd0, 1; shl.b64 %rd3, %rd0, 2; ld.param.u64 %rd4, [src]; ld.param.u64 %rd5, [dst];
    add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd3; ld.global.u16 %h0, [%rd4]; cvt.f32.f16 %f0, %h0; st.global.f32 [%rd5], %f0;
D_UF16: ret;
}

.visible .entry pack_f16(.param .u64 src, .param .u64 dst, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<4>; .reg .b16 %h0; .reg .f32 %f0;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_PF16;
    shl.b64 %rd2, %rd0, 2; shl.b64 %rd3, %rd0, 1; ld.param.u64 %rd4, [src]; ld.param.u64 %rd5, [dst];
    add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd3; ld.global.f32 %f0, [%rd4]; cvt.rn.f16.f32 %h0, %f0; st.global.u16 [%rd5], %h0;
D_PF16: ret;
}

.visible .entry unpack_bf16(.param .u64 src, .param .u64 dst, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<6>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_UBF;
    shl.b64 %rd2, %rd0, 1; shl.b64 %rd3, %rd0, 2; ld.param.u64 %rd4, [src]; ld.param.u64 %rd5, [dst];
    add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd3; ld.global.u16 %r4, [%rd4]; shl.b32 %r5, %r4, 16; st.global.u32 [%rd5], %r5;
D_UBF: ret;
}

.visible .entry pack_bf16(.param .u64 src, .param .u64 dst, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<6>; .reg .u32 %r<8>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_PBF;
    shl.b64 %rd2, %rd0, 2; shl.b64 %rd3, %rd0, 1; ld.param.u64 %rd4, [src]; ld.param.u64 %rd5, [dst];
    add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd3; ld.global.u32 %r4, [%rd4];
    shr.u32 %r5, %r4, 16; and.b32 %r5, %r5, 1; add.u32 %r6, %r5, 0x7FFF; add.u32 %r4, %r4, %r6;
    shr.u32 %r7, %r4, 16; st.global.u16 [%rd5], %r7;
D_PBF: ret;
}

.visible .entry adamw_step(
    .param .u64 p_ptr, .param .u64 g_ptr, .param .u64 m_ptr, .param .u64 v_ptr,
    .param .u64 n, .param .f32 lr, .param .f32 beta1, .param .f32 beta2,
    .param .f32 eps, .param .f32 wd, .param .f32 inv_bc1, .param .f32 inv_bc2
) {
    .reg .pred %p; .reg .u64 %rd<8>; .reg .u32 %r<4>; .reg .f32 %f<16>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_AW;
    shl.b64 %rd2, %rd0, 2;
    ld.param.u64 %rd3, [p_ptr]; ld.param.u64 %rd4, [g_ptr]; ld.param.u64 %rd5, [m_ptr]; ld.param.u64 %rd6, [v_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd5, %rd5, %rd2; add.u64 %rd6, %rd6, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4]; ld.global.f32 %f2, [%rd5]; ld.global.f32 %f3, [%rd6];
    ld.param.f32 %f4, [lr]; ld.param.f32 %f5, [beta1]; ld.param.f32 %f6, [beta2];
    ld.param.f32 %f7, [eps]; ld.param.f32 %f8, [wd]; ld.param.f32 %f9, [inv_bc1]; ld.param.f32 %f10, [inv_bc2];
    mul.f32 %f11, %f4, %f8; sub.f32 %f11, 0f3F800000, %f11; mul.f32 %f0, %f0, %f11;
    sub.f32 %f11, 0f3F800000, %f5; mul.f32 %f2, %f2, %f5; fma.rn.f32 %f2, %f11, %f1, %f2;
    sub.f32 %f12, 0f3F800000, %f6; mul.f32 %f3, %f3, %f6; mul.f32 %f13, %f1, %f1; fma.rn.f32 %f3, %f12, %f13, %f3;
    mul.f32 %f14, %f2, %f9; mul.f32 %f15, %f3, %f10; sqrt.approx.f32 %f15, %f15; add.f32 %f15, %f15, %f7;
    div.approx.f32 %f14, %f14, %f15; mul.f32 %f14, %f14, %f4; sub.f32 %f0, %f0, %f14;
    st.global.f32 [%rd3], %f0; st.global.f32 [%rd5], %f2; st.global.f32 [%rd6], %f3;
D_AW: ret;
}
)PTX";

// ============================================================================
// Part 5: Extended Transformer / Math / Lookup / Mask / ArgMax PTX 5.0 Kernels
// Zero register spills (<= 16 regs/thread across sm_30..sm_37)
// ============================================================================
inline constexpr const char* kKeplerCorePtxPart5 = R"PTX(
.visible .entry exp_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<5>; .reg .u32 %r<4>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_EXP;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x_ptr]; ld.param.u64 %rd4, [out_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; mul.f32 %f1, %f0, 0f3FB8AA3B; ex2.approx.ftz.f32 %f2, %f1;
    st.global.f32 [%rd4], %f2;
D_EXP: ret;
}

.visible .entry log_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<5>; .reg .u32 %r<4>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_LOG;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x_ptr]; ld.param.u64 %rd4, [out_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; lg2.approx.ftz.f32 %f1, %f0; mul.f32 %f2, %f1, 0f3F317218;
    st.global.f32 [%rd4], %f2;
D_LOG: ret;
}

.visible .entry sqrt_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<5>; .reg .u32 %r<4>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_SQRT;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x_ptr]; ld.param.u64 %rd4, [out_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; sqrt.rn.f32 %f1, %f0; st.global.f32 [%rd4], %f1;
D_SQRT: ret;
}

.visible .entry rsqrt_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<5>; .reg .u32 %r<4>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_RSQ;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x_ptr]; ld.param.u64 %rd4, [out_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; rsqrt.approx.ftz.f32 %f1, %f0; st.global.f32 [%rd4], %f1;
D_RSQ: ret;
}

.visible .entry sin_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<5>; .reg .u32 %r<4>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_SIN;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x_ptr]; ld.param.u64 %rd4, [out_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; sin.approx.ftz.f32 %f1, %f0; st.global.f32 [%rd4], %f1;
D_SIN: ret;
}

.visible .entry cos_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<5>; .reg .u32 %r<4>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_COS;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x_ptr]; ld.param.u64 %rd4, [out_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; cos.approx.ftz.f32 %f1, %f0; st.global.f32 [%rd4], %f1;
D_COS: ret;
}

.visible .entry neg_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<5>; .reg .u32 %r<4>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_NEG;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x_ptr]; ld.param.u64 %rd4, [out_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; neg.f32 %f1, %f0; st.global.f32 [%rd4], %f1;
D_NEG: ret;
}

.visible .entry abs_f32(.param .u64 x_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p; .reg .u64 %rd<5>; .reg .u32 %r<4>; .reg .f32 %f<2>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_ABS;
    shl.b64 %rd2, %rd0, 2; ld.param.u64 %rd3, [x_ptr]; ld.param.u64 %rd4, [out_ptr];
    add.u64 %rd3, %rd3, %rd2; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f0, [%rd3]; abs.f32 %f1, %f0; st.global.f32 [%rd4], %f1;
D_ABS: ret;
}

.visible .entry embedding_i64(
    .param .u64 w_ptr, .param .u64 idx_ptr, .param .u64 out_ptr,
    .param .u32 total_elems, .param .u32 dim, .param .u32 vocab
) {
    .reg .pred %p, %pbad; .reg .u64 %rd<9>; .reg .u32 %r<8>; .reg .f32 %f0;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [total_elems]; setp.ge.u32 %p, %r3, %r4; @%p bra D_EMB64;
    ld.param.u32 %r5, [dim]; div.u32 %r6, %r3, %r5; rem.u32 %r7, %r3, %r5;
    cvt.u64.u32 %rd0, %r6; shl.b64 %rd0, %rd0, 3;
    ld.param.u64 %rd1, [idx_ptr]; add.u64 %rd1, %rd1, %rd0;
    ld.global.s64 %rd2, [%rd1];
    ld.param.u32 %r4, [vocab]; cvt.u64.u32 %rd3, %r4;
    mov.f32 %f0, 0f00000000;
    setp.lt.s64 %pbad, %rd2, 0; @%pbad bra W_EMB64;
    setp.ge.u64 %pbad, %rd2, %rd3; @%pbad bra W_EMB64;
    cvt.u64.u32 %rd4, %r5; cvt.u64.u32 %rd5, %r7;
    mad.lo.u64 %rd6, %rd2, %rd4, %rd5; shl.b64 %rd6, %rd6, 2;
    ld.param.u64 %rd7, [w_ptr]; add.u64 %rd7, %rd7, %rd6;
    ld.global.f32 %f0, [%rd7];
W_EMB64:
    cvt.u64.u32 %rd8, %r3; shl.b64 %rd8, %rd8, 2;
    ld.param.u64 %rd7, [out_ptr]; add.u64 %rd7, %rd7, %rd8;
    st.global.f32 [%rd7], %f0;
D_EMB64: ret;
}

.visible .entry embedding_i32(
    .param .u64 w_ptr, .param .u64 idx_ptr, .param .u64 out_ptr,
    .param .u32 total_elems, .param .u32 dim, .param .u32 vocab
) {
    .reg .pred %p, %pbad; .reg .u64 %rd<8>; .reg .u32 %r<9>; .reg .s32 %rs0; .reg .f32 %f0;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [total_elems]; setp.ge.u32 %p, %r3, %r4; @%p bra D_EMB32;
    ld.param.u32 %r5, [dim]; div.u32 %r6, %r3, %r5; rem.u32 %r7, %r3, %r5;
    cvt.u64.u32 %rd0, %r6; shl.b64 %rd0, %rd0, 2;
    ld.param.u64 %rd1, [idx_ptr]; add.u64 %rd1, %rd1, %rd0;
    ld.global.s32 %rs0, [%rd1];
    ld.param.u32 %r8, [vocab];
    mov.f32 %f0, 0f00000000;
    setp.lt.s32 %pbad, %rs0, 0; @%pbad bra W_EMB32;
    mov.b32 %r4, %rs0; setp.ge.u32 %pbad, %r4, %r8; @%pbad bra W_EMB32;
    cvt.u64.u32 %rd2, %r4; cvt.u64.u32 %rd3, %r5; cvt.u64.u32 %rd4, %r7;
    mad.lo.u64 %rd5, %rd2, %rd3, %rd4; shl.b64 %rd5, %rd5, 2;
    ld.param.u64 %rd6, [w_ptr]; add.u64 %rd6, %rd6, %rd5;
    ld.global.f32 %f0, [%rd6];
W_EMB32:
    cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 2;
    ld.param.u64 %rd6, [out_ptr]; add.u64 %rd6, %rd6, %rd7;
    st.global.f32 [%rd6], %f0;
D_EMB32: ret;
}

.visible .entry masked_fill_u8(.param .u64 io_ptr, .param .u64 mask_ptr, .param .u64 n, .param .f32 val) {
    .reg .pred %p, %pm; .reg .u64 %rd<5>; .reg .u32 %r<5>; .reg .f32 %f0;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_MF;
    ld.param.u64 %rd2, [mask_ptr]; add.u64 %rd2, %rd2, %rd0;
    ld.global.u8 %r4, [%rd2]; setp.eq.u32 %pm, %r4, 0; @%pm bra D_MF;
    shl.b64 %rd3, %rd0, 2; ld.param.u64 %rd4, [io_ptr]; add.u64 %rd4, %rd4, %rd3;
    ld.param.f32 %f0, [val]; st.global.f32 [%rd4], %f0;
D_MF: ret;
}

.visible .entry where_u8(.param .u64 cond_ptr, .param .u64 x_ptr, .param .u64 y_ptr, .param .u64 out_ptr, .param .u64 n) {
    .reg .pred %p, %pc; .reg .u64 %rd<7>; .reg .u32 %r<5>; .reg .f32 %f<3>;
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3; ld.param.u64 %rd1, [n]; setp.ge.u64 %p, %rd0, %rd1; @%p bra D_WH;
    ld.param.u64 %rd2, [cond_ptr]; add.u64 %rd2, %rd2, %rd0; ld.global.u8 %r4, [%rd2];
    shl.b64 %rd3, %rd0, 2;
    ld.param.u64 %rd4, [x_ptr]; add.u64 %rd4, %rd4, %rd3; ld.global.f32 %f0, [%rd4];
    ld.param.u64 %rd5, [y_ptr]; add.u64 %rd5, %rd5, %rd3; ld.global.f32 %f1, [%rd5];
    setp.ne.u32 %pc, %r4, 0; selp.f32 %f2, %f0, %f1, %pc;
    ld.param.u64 %rd6, [out_ptr]; add.u64 %rd6, %rd6, %rd3; st.global.f32 [%rd6], %f2;
D_WH: ret;
}

.visible .entry argmax_row(.param .u64 x_ptr, .param .u64 out_ptr, .param .u32 rows, .param .u32 cols) {
    .shared .align 4 .f32 s_val[256];
    .shared .align 4 .u32 s_idx[256];
    .reg .pred %p, %pcmp; .reg .u64 %rd<6>; .reg .u32 %r<12>; .reg .f32 %f<4>;
    mov.u32 %r0, %ctaid.x; ld.param.u32 %r1, [rows]; setp.ge.u32 %p, %r0, %r1; @%p bra D_AMX;
    mov.u32 %r2, %tid.x; ld.param.u32 %r3, [cols];
    mov.f32 %f0, 0fFF800000; mov.u32 %r4, 0;
    cvt.u64.u32 %rd0, %r0; cvt.u64.u32 %rd1, %r3; mul.lo.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2;
    ld.param.u64 %rd2, [x_ptr]; add.u64 %rd2, %rd2, %rd0;
    mov.u32 %r5, %r2;
L_AMX_SCAN:
    setp.ge.u32 %p, %r5, %r3; @%p bra L_AMX_RED;
    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    setp.gt.f32 %pcmp, %f1, %f0;
    @%pcmp mov.f32 %f0, %f1;
    @%pcmp mov.u32 %r4, %r5;
    add.u32 %r5, %r5, 256;
    bra L_AMX_SCAN;
L_AMX_RED:
    shl.b32 %r6, %r2, 2;
    mov.u32 %r7, s_val; add.u32 %r7, %r7, %r6; st.shared.f32 [%r7], %f0;
    mov.u32 %r8, s_idx; add.u32 %r8, %r8, %r6; st.shared.u32 [%r8], %r4;
    bar.sync 0;
    mov.u32 %r9, 128;
L_AMX_TREE:
    setp.eq.u32 %p, %r9, 0; @%p bra L_AMX_OUT;
    setp.ge.u32 %p, %r2, %r9; @%p bra L_AMX_SYNC;
    add.u32 %r10, %r2, %r9; shl.b32 %r10, %r10, 2;
    mov.u32 %r11, s_val; add.u32 %r11, %r11, %r10; ld.shared.f32 %f2, [%r11];
    mov.u32 %r11, s_idx; add.u32 %r11, %r11, %r10; ld.shared.u32 %r5, [%r11];
    ld.shared.f32 %f1, [%r7]; ld.shared.u32 %r4, [%r8];
    setp.gt.f32 %pcmp, %f2, %f1;
    @%pcmp st.shared.f32 [%r7], %f2;
    @%pcmp st.shared.u32 [%r8], %r5;
    setp.eq.f32 %pcmp, %f2, %f1; @%pcmp setp.lt.u32 %pcmp, %r5, %r4;
    @%pcmp st.shared.u32 [%r8], %r5;
L_AMX_SYNC:
    bar.sync 0;
    shr.u32 %r9, %r9, 1;
    bra L_AMX_TREE;
L_AMX_OUT:
    setp.ne.u32 %p, %r2, 0; @%p bra D_AMX;
    ld.shared.u32 %r4, [%r8]; cvt.u64.u32 %rd4, %r4;
    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 3;
    ld.param.u64 %rd3, [out_ptr]; add.u64 %rd3, %rd3, %rd5;
    st.global.u64 [%rd3], %rd4;
D_AMX: ret;
}
)PTX";

inline std::string get_kepler_core_ptx(const KeplerArchProfile& arch = {}) {
    std::string s;
    s.reserve(76 * 1024);
    const int sm = (arch.sm_arch >= 30) ? arch.sm_arch : 30;
    s += ".version 5.0\n";
    s += ".target sm_" + std::to_string(sm) + "\n";
    s += ".address_size 64\n";
    s += kKeplerCorePtxPart1;
    s += kKeplerCorePtxPart1b;
    std::string p2 = kKeplerCorePtxPart2;
    // On Kepler GK110/GK210/GK20A (sm_32/sm_35/sm_37+), route read-only matrix loads through
    // the hardware 48 KB read-only texture cache via ld.global.nc.v4.f32!
    if (arch.has_ldg_ro_cache) {
        size_t pos = 0;
        const std::string from = "ld.global.v4.f32";
        const std::string to   = "ld.global.nc.v4.f32";
        while ((pos = p2.find(from, pos)) != std::string::npos) {
            p2.replace(pos, from.size(), to);
            pos += to.size();
        }
    }
    s += p2;
    s += kKeplerCorePtxPart2b;
    s += kKeplerCorePtxPart3;
    s += kKeplerCorePtxPart3a;
    s += kKeplerCorePtxPart3b;
    s += kKeplerCorePtxPart3c;
    s += kKeplerCorePtxPart4;
    s += kKeplerCorePtxPart5;
    return s;
}

} // namespace kepler
