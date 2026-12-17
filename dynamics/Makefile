# Invoke from the repository root. Standalone executables only.
STRICT := -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror \
          -fno-fast-math -fno-associative-math -ffp-contract=off \
          -fexcess-precision=standard -frounding-math \
          -fno-builtin-powf -fno-builtin-sinf -fno-builtin-cosf -fno-builtin-expf \
          -fno-builtin-pow -fno-builtin-sin -fno-builtin-cos -fno-builtin-exp
COMMON := dynamics/guard.h dynamics/Makefile scripts/build.py
.PHONY: all
all: build/dyn-mpfr build/dyn-tangent

build/dyn-tangent: dynamics/tangent.c $(COMMON) | build
	python scripts/build.py $^ -- gcc $(STRICT) $< -o $@ -lcrypto -lm

build:
	mkdir -p $@

build/dyn-mpfr: dynamics/mpfr.c $(COMMON) | build
	python scripts/build.py $^ -- gcc $(STRICT) $< -o $@ -lmpfr -lgmp -lcrypto -lm

build/dyn-wire-test: dynamics/mpfr.c $(COMMON) | build
	gcc $(STRICT) -DDYN_WIRE_TEST $< -o $@ -lmpfr -lgmp -lm

build/dyn-tangent-test: dynamics/test_tangent.c dynamics/tangent.c $(COMMON) | build
	gcc $(STRICT) $< -o $@ -lcrypto -lm
