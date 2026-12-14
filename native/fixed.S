/* Immutable non-writable .text sections only. */
.section .text.raw_final,"ax",@progbits
.balign 64
.global raw_final
.type raw_final,@function
raw_final:
    .incbin "build/vm/final.bin"
.size raw_final,.-raw_final
.section .text.raw_prefix,"ax",@progbits
.balign 64
.global raw_prefix
.type raw_prefix,@function
raw_prefix:
    .incbin "build/vm/prefix.bin"
.size raw_prefix,.-raw_prefix
.section .note.GNU-stack,"",@progbits
