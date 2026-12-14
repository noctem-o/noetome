# Supplement only. Phase64 has a separate diagnostic binary in the main Makefile.
.PHONY: diagnostics
diagnostics: build/phase64.so build/clang.so
build/clang.so: src/core.c src/core.h Makefile experiments/profiles.mk | build
	clang $(STRICT) -Werror -fPIC -shared $< -o $@ -lm
