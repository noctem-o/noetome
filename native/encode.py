"""Single x86-64 SSE dot product, SysV (a,b,prefixes). Static data for the linker.
No executable allocations. The only observable switch is eight prefixes vs final."""
from pathlib import Path
import struct


def dot64(trace):
    code=bytearray.fromhex("0f 57 c0")  # xorps xmm0,xmm0
    for i in range(64):
        # movss a[i],xmm1 and mulss b[i],xmm1. Register-indirect, disp8 or disp32.
        k=4*i
        if k==0:
            mode,offset=0,b""
        elif k<128:
            mode,offset=0x40,bytes([k])
        else:
            mode,offset=0x80,struct.pack("<i",k)
        code.extend((0xf3,0x0f,0x10,mode|0x0f))
        code.extend(offset)
        code.extend((0xf3,0x0f,0x59,mode|0x0e))
        code.extend(offset)
        code.extend(bytes.fromhex("f3 0f 58 c1"))  # addss xmm1,xmm0
        if (trace and i%8==7) or i==63:
            j=4*(i//8) if trace else 0
            code.extend((0xf3,0x0f,0x11,0x42 if j else 0x02))
            if j:
                code.append(j)
    code.append(0xc3)
    return bytes(code)


for observed in (False,True):
    Path("build/vm/"+("prefix" if observed else "final")+".bin").write_bytes(dot64(observed))
