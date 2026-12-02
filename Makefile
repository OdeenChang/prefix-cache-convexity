CXX := g++
CXXFLAGS := -O3 -std=c++20 -fopenmp -march=native -Iinclude

.PHONY: all clean test verify-thm3 closed-loop closed-loop-crn figures audit

all: bin/full_benchmark bin/radix_pd_benchmark bin/closed_loop_10seed bin/closed_loop_20seed_crn bin/verify_thm3a_exact

bin:
	mkdir -p bin

bin/full_benchmark: src/full_benchmark.cpp | bin
	$(CXX) $(CXXFLAGS) $< -lzstd -o $@

bin/radix_pd_benchmark: src/radix_pd_benchmark.cpp | bin
	$(CXX) $(CXXFLAGS) $< -lzstd -o $@

bin/closed_loop_10seed: src/closed_loop_10seed.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@

bin/closed_loop_20seed_crn: src/closed_loop_20seed_crn.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@

closed-loop-crn: bin/closed_loop_20seed_crn
	./bin/closed_loop_20seed_crn

bin/verify_thm3a_exact: src/verify_thm3a_exact.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@

verify-thm3: bin/verify_thm3a_exact
	./bin/verify_thm3a_exact

closed-loop: bin/closed_loop_10seed
	./bin/closed_loop_10seed

figures:
	python3 scripts/make_figures.py

audit:
	python3 scripts/audit_paper_numbers.py

bin/apl_smoke_test: src/apl_smoke_test.cpp include/apl_policy.hpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@

test: all bin/apl_smoke_test verify-thm3
	./bin/apl_smoke_test

clean:
	rm -rf bin
