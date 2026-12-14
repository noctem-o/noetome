# Run from the worktree root with make -f native/Makefile.
B=build/vm
FLAGS=-O2 -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fno-tree-vectorize -fno-pie -no-pie -static -Wl,-z,noexecstack,-z,separate-code,-z,relro,-z,now
.PHONY: preflight
preflight: $(B)/init $(B)/preflight
$(B):
	mkdir -p $@
$(B)/init: native/init.c native/Makefile | $(B)
	gcc $(FLAGS) $< -o $@
$(B)/preflight: native/preflight.c native/Makefile | $(B)
	gcc $(FLAGS) $< -o $@
.PHONY: static-review
$(B)/prefix.bin $(B)/final.bin &: native/encode.py | $(B)
	python native/encode.py
$(B)/dot.o: native/dot.S | $(B)
	gcc -c $< -o $@
$(B)/fixed.o: native/fixed.S $(B)/prefix.bin $(B)/final.bin | $(B)
	gcc -c $< -o $@
$(B)/conventional.o: native/conventional.c native/Makefile | $(B)
	gcc $(FLAGS) -c $< -o $@
static-review: $(B)/dot.o $(B)/fixed.o $(B)/conventional.o
	objcopy -O binary --only-section=.text.asm_prefix $(B)/dot.o $(B)/asm-prefix.bin
	objcopy -O binary --only-section=.text.asm_final $(B)/dot.o $(B)/asm-final.bin
	cmp $(B)/asm-prefix.bin $(B)/prefix.bin
	cmp $(B)/asm-final.bin $(B)/final.bin
	objdump -d -Mintel --no-show-raw-insn $(B)/fixed.o > $(B)/direct.dis
	objdump -d -Mintel --no-show-raw-insn $(B)/dot.o > $(B)/assembly.dis
	objdump -d -Mintel --no-show-raw-insn $(B)/conventional.o > $(B)/conventional.dis
.PHONY: trial-review
$(B)/vectors: native/vectors.py | $(B)
	python $<
$(B)/trial: native/trial.c native/abi.S $(B)/dot.o $(B)/fixed.o $(B)/conventional.o native/Makefile
	gcc $(FLAGS) native/trial.c native/abi.S $(B)/dot.o $(B)/fixed.o $(B)/conventional.o -o $@
	chmod 0444 $@
trial-review: preflight static-review $(B)/trial $(B)/vectors
	readelf -W -l $(B)/trial > $(B)/segments.txt
	nm -nS $(B)/trial | grep -E ' (raw_|asm_|intrinsic_|c_(prefix|final)|verify_call)' > $(B)/functions.txt
	objdump -d --disassemble=verify_call $(B)/trial > $(B)/abi.dis
