// SPDX-License-Identifier: Apache-2.0
#define NOCPP
#include <aie_api/aie.hpp>

// The hot layer is scheduled in schedule.py. This file holds only the
// readout and the repeat loop used by the single-tile ceiling measurement.
extern "C" void layer(uint8_t *x, int8_t *w, uint8_t *y);

extern "C" void head(uint8_t *__restrict x, int8_t *__restrict w, int16_t *__restrict y) {
    auto rnd = aie::swap_rounding(aie::rounding_mode::positive_inf);
    auto sat = aie::swap_saturation(aie::saturation_mode::saturate);
    for (int row = 0; row < 8; ++row) {
        aie::mmul<8, 8, 8, uint8_t, int8_t, acc32> acc;
        acc.mul(aie::load_v<64>(x), aie::load_v<64>(w));
        for (int k = 1; k < 16; ++k)
            acc.mac(aie::load_v<64>(x + 64 * k), aie::load_v<64>(w + 64 * k));
        auto v = acc.to_vector<int16_t>(HEAD_SHIFT);
        for (int r = 0; r < 8; ++r)  // column 0 only, back in the host's event order
            y[8 * r + row] = v[8 * r];
        x += 1024;
    }
    aie::set_rounding(rnd);
    aie::set_saturation(sat);
}

#ifdef REPS
#ifdef CYCLES  // low word of the free-running core counter; Peano lacks get_cycles()
extern "C" uint32_t cycles();
asm(".text\n.globl cycles\n.p2align 4\n.type cycles,@function\ncycles:\n"
    "mov r1:r0, cntr\nret lr\nnop\nnop\nnop\nnop\nnop\n");
#endif
extern "C" void repeat(uint8_t *x, int8_t *w, uint8_t *y, uint8_t *scratch) {
    static_assert(REPS % 2 == 0);
#ifdef CYCLES
    uint32_t start = cycles();
#endif
    layer(x, w, scratch);
    layer(scratch, w, y);
    for (int r = 2; r < REPS; r += 2) {
        layer(y, w, scratch);
        layer(scratch, w, y);
    }
#ifdef CYCLES  // report elapsed core cycles in place of the first output bytes
    *reinterpret_cast<uint32_t *>(y) = cycles() - start;
#endif
}
#endif
