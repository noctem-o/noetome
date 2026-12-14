/* int verify_call(const float *, const float *, float *, leaf);
   Preserve the caller's SysV registers, then seed all six callee-saved GPRs.
   A returning arithmetic leaf must preserve them and the stack pointer. */
.text
.global verify_call
.type verify_call,@function
verify_call:
    push %rbx
    push %rbp
    push %r12
    push %r13
    push %r14
    push %r15
    push %rsp
    mov $101,%ebx
    mov $102,%ebp
    mov $103,%r12d
    mov $104,%r13d
    mov $105,%r14d
    mov $106,%r15d
    call *%rcx
    xor %eax,%eax
    lea 8(%rsp),%rdx
    cmp %rdx,(%rsp)
    jne 1f
    cmp $101,%rbx
    jne 1f
    cmp $102,%rbp
    jne 1f
    cmp $103,%r12
    jne 1f
    cmp $104,%r13
    jne 1f
    cmp $105,%r14
    jne 1f
    cmp $106,%r15
    jne 1f
    mov $1,%eax
1:
    add $8,%rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbp
    pop %rbx
    ret
.size verify_call,.-verify_call
.section .note.GNU-stack,"",@progbits
