// SPDX-License-Identifier: Apache-2.0
//
// Residual MLP kernel (int8):  c = sat( relu( q(a @ w) ) + a )
//
// Each compute tile in the snake pipeline applies this operation once on
// quantized activations. The weight matrix (w) is symmetric per-output-channel
// int8 and lives permanently in tile SRAM. The post-mmul rescale folds the
// per-channel weight scale into a single fixed-point multiply + shift, so the
// activation scales (which are tied across the residual stream) cancel out and
// never appear at runtime.
//
// Memory layout:
//   a:          [B × H] int8,  tiled as [B/8, H/8, 8, 8]
//   w:          [H × H] int8,  tiled as [H/8, H/8, 8, 8]
//   c:          [B × H] int8,  tiled as [B/8, H/8, 8, 8]
//   rescale:    [H]     int16  per-output-channel multiplier (loaded once)
//   shift:      scalar  uint8  (passed as kernel argument)
//
// The post-mmul step computes per output element:
//   y_i32  = sum_k a_i8[k] * w_i8[k]
//   y_q    = sat_i8( (y_i32 * rescale[j] + (1 << (shift-1))) >> shift )
//   c_i8   = sat_i8_add( max(y_q, 0), a_i8 )
//
// Compile with:
//   -DDIM_M=<B>  -DDIM_K=<H>  -DDIM_N=<H>

#define NOCPP

#include <aie_api/aie.hpp>

#ifndef DIM_M
#define DIM_M 8
#endif
#ifndef DIM_K
#define DIM_K 32
#endif
#ifndef DIM_N
#define DIM_N 32
#endif

// ── Per-output-block rescale + ReLU + saturating skip add ────────────────
//
// Takes the int32 accumulator vector for one 8×8 output block, multiplies
// element-wise by the int16 per-channel rescale, rounds and shifts to int8,
// applies ReLU, and stores `sat_add(relu_q, skip)` into pC.
//
// NOTE: aie::srs / aie::pack semantics on int32 → int8 vectors should be
// validated against the aie_api headers shipped with the toolchain; the
// expected behaviour is a saturating round-shift narrowing to int8.

template <typename MMUL, bool StoreMask, typename VecI8>
static inline void
store_relu_skip_i8(const MMUL &acc,
                   const int16 *__restrict pRescale,
                   const uint8 shift,
                   const int round_bias,
                   const int8 *__restrict pSkip,
                   int8 *__restrict pC,
                   int8 *__restrict pMask,
                   const VecI8 &zeros_i8,
                   const VecI8 &ones_i8)
{
    auto v_i32 = acc.template to_vector<int32>();
    auto v_mul = aie::load_v<MMUL::size_C>(pRescale);
    auto scaled = aie::mul(v_i32, v_mul);
    auto biased = aie::add(scaled, round_bias);
    auto v_q    = aie::srs(biased, shift);
    auto v_i8   = aie::pack<int8>(v_q);
    auto relu_v = aie::max(v_i8, zeros_i8);
    auto skip_v = aie::load_v<MMUL::size_C>(pSkip);
    aie::store_v(pC, aie::add_sat(relu_v, skip_v));

    if constexpr (StoreMask) {
        auto gt_mask = aie::gt(v_i8, zeros_i8);
        auto mask_v  = aie::select(zeros_i8, ones_i8, gt_mask);
        aie::store_v(pMask, mask_v);
    }
}

// ── Fused matmul + rescale + ReLU + skip ───────────────────────────────
//
// On AIE-ML / XDNA 2 the int8×int8→int32 mmul has roughly 2× the MAC density
// of the bfloat16 path; the 8×8×8 tile shape stays the same so the existing
// blocking strategy carries over. We accumulate ColBStep output-column blocks
// at once to amortise the A reload across multiple outputs.
//
// Rescale is applied once per output block (not per inner-k step), using the
// per-output-channel int16 multiplier that was precomputed at export time.

template <unsigned rowA, unsigned colA, unsigned colB, bool StoreMask, unsigned ColBStep>
static inline void
matmul_relu_blocked_i8(const int8 *__restrict pA,
                       const int8 *__restrict pB,
                       int8 *__restrict pC,
                       const int16 *__restrict pRescale,
                       const uint8 shift,
                       int8 *__restrict pMask = nullptr)
{
    constexpr unsigned r = 8, s = 8, t = 8;
    using MMUL = aie::mmul<r, s, t, int8, int8, acc32>;
    static_assert(ColBStep == 1 || ColBStep == 2 || ColBStep == 4, "Unsupported ColBStep");
    static_assert(colA == colB, "Residual skip requires square tiled activations");

    const auto zeros_i8 = aie::zeros<int8, MMUL::size_C>();
    const auto ones_i8  = aie::broadcast<int8, MMUL::size_C>((int8)1);
    const int round_bias = (shift > 0) ? (1 << (shift - 1)) : 0;

    event0();

    for (unsigned z = 0; z < rowA; z += 1) {
        int8 *__restrict pC_row = pC + z * colB * MMUL::size_C;
        int8 *__restrict pM_row = nullptr;
        if constexpr (StoreMask) {
            pM_row = pMask + z * colB * MMUL::size_C;
        }

        for (unsigned j = 0; j < colB; j += ColBStep)
        {
            const int8 *__restrict pA1 = pA + z * colA * MMUL::size_A;
            MMUL C00; C00.zero();
            const int8 *__restrict pB0 = pB + (j + 0) * MMUL::size_B;

            // Load the per-output-channel rescale multipliers for this tile
            // block. One int16 per output element (size_C = r*t = 64 here).
            const int16 *__restrict pR0 = pRescale + j * t;

            if constexpr (ColBStep == 1) {
                for (unsigned i = 0; i < colA; ++i)
                    chess_prepare_for_pipelining chess_loop_range(3, )
                {
                    auto A0 = aie::load_v<MMUL::size_A>(pA1);
                    pA1 += MMUL::size_A;
                    auto B0 = aie::load_v<MMUL::size_B>(pB0);
                    pB0 += MMUL::size_B * colB;
                    C00.mac(A0, B0);
                }

                const int8 *__restrict pSkip = pA + (z * colA + j) * MMUL::size_C;
                int8 *__restrict pC_block = pC_row + j * MMUL::size_C;
                int8 *__restrict pM_block = nullptr;
                if constexpr (StoreMask) {
                    pM_block = pM_row + j * MMUL::size_C;
                }

                store_relu_skip_i8<MMUL, StoreMask>(
                    C00, pR0, shift, round_bias,
                    pSkip, pC_block, pM_block,
                    zeros_i8, ones_i8);
            } else if constexpr (ColBStep == 2) {
                MMUL C01; C01.zero();
                const int8 *__restrict pB1 = pB + (j + 1) * MMUL::size_B;

                for (unsigned i = 0; i < colA; ++i)
                    chess_prepare_for_pipelining chess_loop_range(3, )
                {
                    auto A0 = aie::load_v<MMUL::size_A>(pA1);
                    pA1 += MMUL::size_A;

                    auto B0 = aie::load_v<MMUL::size_B>(pB0);
                    pB0 += MMUL::size_B * colB;
                    auto B1 = aie::load_v<MMUL::size_B>(pB1);
                    pB1 += MMUL::size_B * colB;

                    C00.mac(A0, B0);
                    C01.mac(A0, B1);
                }

                const int8 *__restrict pSkip = pA + (z * colA + j) * MMUL::size_C;
                int8 *__restrict pC_block = pC_row + j * MMUL::size_C;
                int8 *__restrict pM_block = nullptr;
                if constexpr (StoreMask) {
                    pM_block = pM_row + j * MMUL::size_C;
                }

                store_relu_skip_i8<MMUL, StoreMask>(
                    C00, pR0, shift, round_bias,
                    pSkip, pC_block, pM_block,
                    zeros_i8, ones_i8);
                store_relu_skip_i8<MMUL, StoreMask>(
                    C01, pR0 + MMUL::size_C, shift, round_bias,
                    pSkip + MMUL::size_C,
                    pC_block + MMUL::size_C,
                    pM_block ? pM_block + MMUL::size_C : nullptr,
                    zeros_i8, ones_i8);
            } else {
                MMUL C01; C01.zero();
                MMUL C02; C02.zero();
                MMUL C03; C03.zero();
                const int8 *__restrict pB1 = pB + (j + 1) * MMUL::size_B;
                const int8 *__restrict pB2 = pB + (j + 2) * MMUL::size_B;
                const int8 *__restrict pB3 = pB + (j + 3) * MMUL::size_B;

                for (unsigned i = 0; i < colA; ++i)
                    chess_prepare_for_pipelining chess_loop_range(3, )
                {
                    auto A0 = aie::load_v<MMUL::size_A>(pA1);
                    pA1 += MMUL::size_A;

                    auto B0 = aie::load_v<MMUL::size_B>(pB0);
                    pB0 += MMUL::size_B * colB;
                    auto B1 = aie::load_v<MMUL::size_B>(pB1);
                    pB1 += MMUL::size_B * colB;
                    auto B2 = aie::load_v<MMUL::size_B>(pB2);
                    pB2 += MMUL::size_B * colB;
                    auto B3 = aie::load_v<MMUL::size_B>(pB3);
                    pB3 += MMUL::size_B * colB;

                    C00.mac(A0, B0);
                    C01.mac(A0, B1);
                    C02.mac(A0, B2);
                    C03.mac(A0, B3);
                }

                const int8 *__restrict pSkip = pA + (z * colA + j) * MMUL::size_C;
                int8 *__restrict pC_block = pC_row + j * MMUL::size_C;
                int8 *__restrict pM_block = nullptr;
                if constexpr (StoreMask) {
                    pM_block = pM_row + j * MMUL::size_C;
                }

                store_relu_skip_i8<MMUL, StoreMask>(
                    C00, pR0, shift, round_bias,
                    pSkip, pC_block, pM_block,
                    zeros_i8, ones_i8);
                store_relu_skip_i8<MMUL, StoreMask>(
                    C01, pR0 + MMUL::size_C, shift, round_bias,
                    pSkip + MMUL::size_C,
                    pC_block + MMUL::size_C,
                    pM_block ? pM_block + MMUL::size_C : nullptr,
                    zeros_i8, ones_i8);
                store_relu_skip_i8<MMUL, StoreMask>(
                    C02, pR0 + 2 * MMUL::size_C, shift, round_bias,
                    pSkip + 2 * MMUL::size_C,
                    pC_block + 2 * MMUL::size_C,
                    pM_block ? pM_block + 2 * MMUL::size_C : nullptr,
                    zeros_i8, ones_i8);
                store_relu_skip_i8<MMUL, StoreMask>(
                    C03, pR0 + 3 * MMUL::size_C, shift, round_bias,
                    pSkip + 3 * MMUL::size_C,
                    pC_block + 3 * MMUL::size_C,
                    pM_block ? pM_block + 3 * MMUL::size_C : nullptr,
                    zeros_i8, ones_i8);
            }
        }
    }

    event1();
}

template <unsigned rowA, unsigned colA, unsigned colB, bool StoreMask>
static inline void
matmul_relu_i8(const int8 *__restrict pA,
               const int8 *__restrict pB,
               int8 *__restrict pC,
               const int16 *__restrict pRescale,
               const uint8 shift,
               int8 *__restrict pMask = nullptr)
{
    if constexpr (colB >= 4 && (colB % 4) == 0) {
        matmul_relu_blocked_i8<rowA, colA, colB, StoreMask, 4>(pA, pB, pC, pRescale, shift, pMask);
    } else if constexpr (colB >= 2 && (colB % 2) == 0) {
        matmul_relu_blocked_i8<rowA, colA, colB, StoreMask, 2>(pA, pB, pC, pRescale, shift, pMask);
    } else {
        matmul_relu_blocked_i8<rowA, colA, colB, StoreMask, 1>(pA, pB, pC, pRescale, shift, pMask);
    }
}

// ── Entry points ───────────────────────────────────────────────────────

extern "C" {

void matmul_relu_skip_i8(int8 *a, int8 *w, int8 *c,
                         int16 *rescale, uint8 shift,
                         int8 *mask_out, int mask_offset)
{
    static_assert(DIM_M % 8 == 0, "Batch must be multiple of 8");
    static_assert(DIM_K % 8 == 0, "Input dim must be multiple of 8");
    static_assert(DIM_N % 8 == 0, "Output dim must be multiple of 8");

    int8 *mask = mask_out + mask_offset;

    matmul_relu_i8<(DIM_M / 8), (DIM_K / 8), (DIM_N / 8), true>(a, w, c, rescale, shift, mask);
}

void matmul_relu_skip_infer_i8(int8 *a, int8 *w, int8 *c,
                               int16 *rescale, uint8 shift)
{
    static_assert(DIM_M % 8 == 0, "Batch must be multiple of 8");
    static_assert(DIM_K % 8 == 0, "Input dim must be multiple of 8");
    static_assert(DIM_N % 8 == 0, "Output dim must be multiple of 8");

    matmul_relu_i8<(DIM_M / 8), (DIM_K / 8), (DIM_N / 8), false>(a, w, c, rescale, shift);
}

} // extern "C"
