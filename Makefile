CC = gcc
BASE = -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -fno-fast-math -fno-associative-math -ffp-contract=off -fexcess-precision=standard -frounding-math -fno-builtin-powf -fno-builtin-sinf -fno-builtin-cosf -fno-builtin-expf
STRICT = -O2 $(BASE)
REF = $(STRICT) -Wno-unknown-pragmas -Wno-sign-compare -Ibuild
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export BLIS_NUM_THREADS = 1
export NUMEXPR_NUM_THREADS = 1
export CUDA_VISIBLE_DEVICES =
export PYTHONPATH := $(CURDIR)

.PHONY: all fetch refs
all: refs build/libnoetome.so build/fp64.so build/phase64.so
fetch:
	python scripts/fetch.py
refs: build/r1 build/r1-trace
build:
	mkdir -p build
build/observed.c: reference/upstream/run.c reference/trace.patch | build
	sha256sum -c reference/upstream.sha256
	patch -s --fuzz=0 -o $@ $^
build/r1: reference/driver.c reference/upstream/run.c Makefile scripts/build.py | build
	python scripts/build.py $^ -- $(CC) $(REF) $< -o $@ -lm
build/r1-trace: reference/driver.c build/observed.c Makefile reference/upstream/run.c reference/trace.patch scripts/build.py | build
	python scripts/build.py $^ -- $(CC) $(REF) -DCAPTURE $< -o $@ -lm
build/libnoetome.so: src/core.c src/core.h Makefile scripts/build.py | build
	python scripts/build.py $^ -- $(CC) $(STRICT) -Werror -fPIC -shared $< -o $@ -lm
build/fp64.so: src/core.c src/core.h Makefile scripts/build.py | build
	python scripts/build.py $^ -- $(CC) $(STRICT) -DNT_FP64 -fno-builtin-pow -fno-builtin-sin -fno-builtin-cos -fno-builtin-exp -Werror -fPIC -shared $< -o $@ -lm
build/phase64.c: src/core.c experiments/phase64.patch | build
	patch -s --fuzz=0 -o $@ $^
build/phase64.so: build/phase64.c src/core.h Makefile src/core.c experiments/phase64.patch scripts/build.py | build
	python scripts/build.py $^ -- $(CC) $(STRICT) -Isrc -Werror -fPIC -shared $< -o $@ -lm
build/test.so: src/core.c src/core.h Makefile scripts/build.py | build
	python scripts/build.py $^ -- $(CC) $(STRICT) -Werror -DNT_TEST -fPIC -shared $< -o $@ -lm
build/reverse.so: src/core.c src/core.h Makefile scripts/build.py | build
	python scripts/build.py $^ -- $(CC) $(STRICT) -Werror -DNT_REVERSE -fPIC -shared $< -o $@ -lm
build/probe: scripts/probe.c | build
	$(CC) -std=c11 -O2 -Wall $< -o $@
.PHONY: sanitize test
build/safety: src/core.c src/core.h tests/safety.c Makefile | build
	$(CC) -g -O1 $(BASE) -Werror -Isrc -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer tests/safety.c src/core.c -lm -o $@
build/attention-safety: src/core.c src/core.h tests/attention.c Makefile | build
	$(CC) -g -O1 $(BASE) -Werror -Isrc -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer tests/attention.c -lm -o $@
build/safety64: src/core.c src/core.h tests/safety.c Makefile | build
	$(CC) -g -O1 $(BASE) -DNT_FP64 -Werror -Isrc -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer tests/safety.c src/core.c -lm -o $@
build/attention-safety64: src/core.c src/core.h tests/attention.c Makefile | build
	$(CC) -g -O1 $(BASE) -DNT_FP64 -Werror -Isrc -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer tests/attention.c -lm -o $@
sanitize: build/safety build/attention-safety build/safety64 build/attention-safety64
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/attention-safety64
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/safety64
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/attention-safety
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/safety
test: all build/test.so build/reverse.so
	python -m unittest discover -v -s tests
build/suffix.so: src/suffix.c src/core.c src/core.h Makefile scripts/build.py | build
	python scripts/build.py $^ -- $(CC) $(STRICT) -Werror -fPIC -shared $< -o $@ -lm
build/suffix-safety: src/core.c src/core.h src/suffix.c tests/suffix_safety.c Makefile | build
	$(CC) -g -O1 $(BASE) -Werror -Isrc -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer tests/suffix_safety.c src/suffix.c -lm -o $@
.PHONY: sanitize-suffix
sanitize-suffix: build/suffix-safety
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/suffix-safety
build/bench: scripts/bench.c src/core.h build/libnoetome.so Makefile
	$(CC) -O2 $(BASE) -Werror -Isrc $< -Lbuild -lnoetome -Wl,-rpath,'$$ORIGIN' -lm -o $@

# Optional local architectural & receipt checks (never a runtime dependency of the instrument).
AEL ?= ael
.PHONY: ael-check ael-receipts ael-contracts ael-map ael-workbench
ael-check:
	@command -v $(AEL) >/dev/null 2>&1 || { echo "ael CLI not found; install pinned @0xff-ai/ael@0.2.0 (see docs/AEL-REMEDIATION-001.md)" >&2; exit 1; }
	$(AEL) --no-daemon check --strict --depth
ael-receipts:
	python tools/ael/verify_receipts.py
ael-contracts:
	python -m unittest -v tests/test_numerical_contracts.py
ael-map:
	@command -v $(AEL) >/dev/null 2>&1 || { echo "ael CLI not found; install pinned @0xff-ai/ael@0.2.0 (see docs/AEL-REMEDIATION-001.md)" >&2; exit 1; }
	$(AEL) --no-daemon map
ael-workbench:
	@command -v $(AEL) >/dev/null 2>&1 || { echo "ael CLI not found; install pinned @0xff-ai/ael@0.2.0 (see docs/AEL-REMEDIATION-001.md)" >&2; exit 1; }
	$(AEL) serve --host 127.0.0.1 --port 5273
