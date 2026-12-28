#include <cstdint>

// D2.7 Span8 counts the two orientations separately. The Python caller
// validates a contiguous uint8 array of exactly 2048 side-33 grids.
extern "C" void scan_lines(const std::uint8_t* x, std::uint8_t* scores) {
    for (int m = 0; m < 2048; ++m, x += 33 * 33) {
        int total = 0;
        for (int j = 4; j <= 28; ++j) {
            const auto* row = x + j * 33;
            total += !(row[4] | row[12] | row[20] | row[28]);
            total += !(x[4*33+j] | x[12*33+j] | x[20*33+j] | x[28*33+j]);
        }
        scores[m] = static_cast<std::uint8_t>(total);
    }
}
