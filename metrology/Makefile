# Optional laboratory tools. No dependency from ordinary inference.
CC = gcc
FLAGS = -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
build/oracle: metrology/oracle.c metrology/Makefile scripts/build.py
	mkdir -p build
	python scripts/build.py $^ -- $(CC) $(FLAGS) $< -o $@ -lmpfr -lgmp -lm
build/oracle-asan: metrology/oracle.c metrology/Makefile
	mkdir -p build
	$(CC) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer $< -o $@ -lmpfr -lgmp -lm
