/* Independently assembled discriminator. rdi, rsi are 64 read-only floats,
   rdx receives either 8 checkpoints or the last sum. SysV caller-saved XMMs. */
.macro dot name, observe
.section .text.\name,"ax",@progbits
.balign 64
.global \name
.type \name,@function
\name:
    xorps %xmm0,%xmm0
    .set index,0
    .rept 64
        movss 4*index(%rdi),%xmm1
        mulss 4*index(%rsi),%xmm1
        addss %xmm1,%xmm0
        .set index,index+1
        .if (\observe && ((index % 8)==0))
            movss %xmm0,(index/8-1)*4(%rdx)
        .endif
    .endr
    .if !\observe
        movss %xmm0,(%rdx)
    .endif
    ret
.size \name,.-\name
.endm
dot asm_final,0
dot asm_prefix,1
.section .note.GNU-stack,"",@progbits
