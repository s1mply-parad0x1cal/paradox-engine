#include "gemma_depth.h"
#include <cassert>

int main() {
    using pdx::gemma::parse_depth;
    assert(parse_depth("auto") == -1);
    for (int k : {0, 1, 2, 4})
        assert(parse_depth(std::to_string(k)) == k);
    for (auto invalid : {"", "3", "0x1", "-1", "4junk", "8", "AUTO"}) {
        try {
            parse_depth(invalid);
            return 1;
        } catch (const std::runtime_error &) {}
    }
    using pdx::gemma::cursor_depth;
    assert(cursor_depth(0)==0 && cursor_depth(11585)==4 && cursor_depth(11586)==2);
    assert(cursor_depth(185363)==2 && cursor_depth(185364)==1);
    for (int pos = 0; pos < 262144; ++pos) {
        const int k = pdx::gemma::cursor_depth(pos);
        assert(k == 0 || k == 1 || k == 2 || k == 4);
    }
}
