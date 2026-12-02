#include "apl_policy.hpp"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
    prefix_convexity::AdaptivePrefixLandlord cache(/*capacity=*/16, /*alpha=*/10.0, /*beta=*/1.0);
    auto [h1, c1] = cache.serve_request({1, 2, 3, 4});
    assert(h1 == 0 && c1 == 10.0 + 11.0 + 12.0 + 13.0);

    auto [h2, c2] = cache.serve_request({1, 2, 3, 4, 5});
    assert(h2 == 4 && c2 == 14.0);

    // Flood with 15 single-turn cold requests (enough to wipe a 16-slot LRU cache down to 1 block);
    // deep verified prefix blocks should survive in APL!
    for (uint64_t t = 0; t < 15; ++t) {
        cache.serve_request({1000 + t});
    }
    auto [h3, c3] = cache.serve_request({1, 2, 3, 4, 5});
    assert(h3 >= 4);
    std::cout << "APL header-only smoke test PASSED (hits_after_flood=" << h3
              << "/5, p_new=" << cache.p_new() << ")\n";
    return 0;
}
