# Supplement only. No link from these targets to the strict CLI.
.PHONY: diagnostics
diagnostics: build/phase64.so build/clang.so
build/phase64.c: src/core.c experiments/phase64.patch | build
	patch -s --fuzz=0 -o $@ $^
build/phase64.so: build/phase64.c src/core.h Makefile experiments/profiles.mk
	$(CC) $(STRICT) -Isrc -Werror -fPIC -shared $< -o $@ -lm
build/clang.so: src/core.c src/core.h Makefile experiments/profiles.mk | build
	clang $(STRICT) -Werror -fPIC -shared $< -o $@ -lm
