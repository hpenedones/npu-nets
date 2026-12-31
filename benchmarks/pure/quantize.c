#include <math.h>
#include <stdint.h>

// Raw features -> uint8 rows. Must equal model.quantize_inputs bit for bit, so
// build with -ffp-contract=off. Bytes 28-31 hold constants and are left alone.
void quantize(const float *restrict raw, const float *restrict lo,
              const float *restrict scale, uint8_t *restrict out, long n) {
    for (long i = 0; i < n; ++i, raw += 28, out += 32)
        for (int j = 0; j < 28; ++j) {
            float v = rintf((raw[j] - lo[j]) * scale[j]);
            v = v > 0 ? v : 0;
            out[j] = (uint8_t)(int)(v < 255 ? v : 255);
        }
}
