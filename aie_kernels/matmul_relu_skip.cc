// SPDX-License-Identifier: Apache-2.0
//
// Residual MLP kernel for one output slice of a layer:
//
//   c = relu(a @ w) + a[:, skip_col*8 : skip_col*8 + DIM_N]
//
// A layer of width H can be split over k tiles. Every tile receives the full
// input a [B x H], holds only its own H x (H/k) slice of the weights, and
// produces its own H/k output columns. With k = 1 this is the plain layer
// y = relu(a @ w) + a.
//
// Memory layout (bf16, 8x8 blocks, stored COLUMN-block major so that a slice
// of output columns is one contiguous chunk of memory):
//   a: [B x DIM_K]  block (row-block z, col-block i) at (i * B/8 + z) * 64
//   w: [DIM_K x DIM_N] tiled as [DIM_K/8, DIM_N/8, 8, 8]  (resident in L1)
//   c: [B x DIM_N]  block (z, j) at (j * B/8 + z) * 64
//
// Compile with:
//   -DDIM_M=<B>  -DDIM_K=<H>  -DDIM_N=<H/k>
//   -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16
//
// Several output-column blocks are accumulated at once (ColBStep), so each A
// block is loaded once and MAC'd into all live accumulators. The residual add
// is fused into the final store.

#define NOCPP

#include <aie_api/aie.hpp>

#ifndef DIM_M
#define DIM_M 8
#endif
#ifndef DIM_K
#define DIM_K 160
#endif
#ifndef DIM_N
#define DIM_N 160
#endif

template <typename T, typename MMUL, typename Vec>
static inline void
store_relu_skip(const MMUL &acc, const T *__restrict pSkip, T *__restrict pC, const Vec &zeros)
{
    auto relu_c = aie::max(acc.template to_vector<T>(), zeros);
    auto skip_v = aie::load_v<MMUL::size_C>(pSkip);
    aie::store_v(pC, aie::add(relu_c, skip_v));
}

template <typename T, unsigned rowA, unsigned colA, unsigned colB, unsigned ColBStep>
static inline void
matmul_relu_skip(const T *__restrict pA,
                 const T *__restrict pB,
                 T *__restrict pC,
                 unsigned skip_col)
{
    constexpr unsigned r = 8, s = 8, t = 8;
    using MMUL = aie::mmul<r, s, t, T, T, accauto>;
    static_assert(ColBStep == 1 || ColBStep == 2 || ColBStep == 4, "Unsupported ColBStep");
    static_assert(colB % ColBStep == 0, "ColBStep must divide the output blocks");
    constexpr unsigned colStride = rowA * MMUL::size_A; // next col-block of A / C / skip
    const auto zeros = aie::zeros<T, MMUL::size_C>();

    event0();

    for (unsigned z = 0; z < rowA; z += 1) {
        for (unsigned j = 0; j < colB; j += ColBStep) {
            const T *__restrict pA1 = pA + z * MMUL::size_A;
            const T *__restrict pB0 = pB + (j + 0) * MMUL::size_B;
            const T *__restrict pSkip = pA + ((skip_col + j) * rowA + z) * MMUL::size_C;
            T *__restrict pC_block = pC + (j * rowA + z) * MMUL::size_C;

            if constexpr (ColBStep == 1) {
                MMUL C00(zeros);

                for (unsigned i = 0; i < colA; ++i)
                    chess_prepare_for_pipelining chess_loop_range(3, )
                {
                    auto A0 = aie::load_v<MMUL::size_A>(pA1);
                    pA1 += colStride;
                    auto B0 = aie::load_v<MMUL::size_B>(pB0);
                    pB0 += MMUL::size_B * colB;
                    C00.mac(A0, B0);
                }

                store_relu_skip<T, MMUL>(C00, pSkip, pC_block, zeros);
            } else if constexpr (ColBStep == 2) {
                MMUL C00(zeros), C01(zeros);
                const T *__restrict pB1 = pB + (j + 1) * MMUL::size_B;

                for (unsigned i = 0; i < colA; ++i)
                    chess_prepare_for_pipelining chess_loop_range(3, )
                {
                    auto A0 = aie::load_v<MMUL::size_A>(pA1);
                    pA1 += colStride;

                    auto B0 = aie::load_v<MMUL::size_B>(pB0);
                    pB0 += MMUL::size_B * colB;
                    auto B1 = aie::load_v<MMUL::size_B>(pB1);
                    pB1 += MMUL::size_B * colB;

                    C00.mac(A0, B0);
                    C01.mac(A0, B1);
                }

                store_relu_skip<T, MMUL>(C00, pSkip, pC_block, zeros);
                store_relu_skip<T, MMUL>(C01, pSkip + colStride, pC_block + colStride, zeros);
            } else {
                MMUL C00(zeros), C01(zeros), C02(zeros), C03(zeros);
                const T *__restrict pB1 = pB + (j + 1) * MMUL::size_B;
                const T *__restrict pB2 = pB + (j + 2) * MMUL::size_B;
                const T *__restrict pB3 = pB + (j + 3) * MMUL::size_B;

                for (unsigned i = 0; i < colA; ++i)
                    chess_prepare_for_pipelining chess_loop_range(3, )
                {
                    auto A0 = aie::load_v<MMUL::size_A>(pA1);
                    pA1 += colStride;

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

                store_relu_skip<T, MMUL>(C00, pSkip, pC_block, zeros);
                store_relu_skip<T, MMUL>(C01, pSkip + colStride, pC_block + colStride, zeros);
                store_relu_skip<T, MMUL>(C02, pSkip + 2 * colStride, pC_block + 2 * colStride, zeros);
                store_relu_skip<T, MMUL>(C03, pSkip + 3 * colStride, pC_block + 3 * colStride, zeros);
            }
        }
    }

    event1();
}

extern "C" {

// skip_col: first 8-wide column block of `a` that this tile's output covers
// (tile_index * DIM_N / 8 when a layer is split over several tiles, else 0).
void matmul_relu_skip_infer_bf16(bfloat16 *a, bfloat16 *w, bfloat16 *c, int skip_col)
{
    static_assert(DIM_M % 8 == 0, "Batch must be multiple of 8");
    static_assert(DIM_K % 8 == 0, "Input dim must be multiple of 8");
    static_assert(DIM_N % 8 == 0, "Output dim must be multiple of 8");

    constexpr unsigned colB = DIM_N / 8;
    constexpr unsigned step = (colB % 4 == 0) ? 4 : (colB % 2 == 0) ? 2 : 1;
    matmul_relu_skip<bfloat16, (DIM_M / 8), (DIM_K / 8), colB, step>(a, w, c, skip_col);
}

} // extern "C"
