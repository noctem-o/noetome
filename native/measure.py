"""Guest-only arithmetic leaf measurement, after preflight and static validation."""
import argparse
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import json

from native.vm import BUILD,boot,digest,preflight

NAMES=("asm_final","asm_prefix","c_final","c_prefix","raw_final","raw_prefix",
       "intrinsic_final","intrinsic_prefix")


def expected(observe):
    def addr(reg,i):
        offset=f"+0x{4*i:x}" if i else ""
        return f"dwordptr[{reg}{offset}]"
    yield "xorpsxmm0,xmm0"
    for i in range(64):
        yield "movssxmm1,"+addr("rdi",i)
        yield "mulssxmm1,"+addr("rsi",i)
        yield "addssxmm0,xmm1"
        if observe and i%8==7:
            yield "movss"+addr("rdx",i//8)+",xmm0"
    if not observe:
        yield "movss"+addr("rdx",0)+",xmm0"
    yield "ret"


def review(root):
    binary=BUILD/"trial"
    result={}
    for mode in ("final","prefix"):
        data=(BUILD/(mode+".bin")).read_bytes()
        if data!=(BUILD/("asm-"+mode+".bin")).read_bytes():
            raise ValueError("discriminator disagrees")
        for source in ("raw_","asm_"):
            name=source+mode
            listing=subprocess.check_output(["objdump","-d","-Mintel","--no-show-raw-insn",
                                             "--disassemble="+name,binary],text=True)
            (root/(name+".dis")).write_text(listing)
            decoded=["".join(line.split()).lower() for line in
                     re.findall(r"^\s*[0-9a-f]+:\s*(.+)$",listing,re.M)]
            if decoded!=list(expected(mode=="prefix")):
                raise ValueError(f"unexpected operation, destination or displacement in {name}")
        result[mode]={"bytes":len(data),"sha256":digest(data),"instructions":len(decoded)}
    segments=subprocess.check_output(["readelf","-W","-l",binary],text=True)
    for line in segments.splitlines():
        if line.strip().startswith(("LOAD ","GNU_STACK ")):
            flags="".join(line.split()[6:-1])
            if ("W" in flags and "E" in flags) or ("GNU_STACK" in line and "E" in flags):
                raise ValueError("unexpected executable mapping")
    for file in ("functions.txt","segments.txt","abi.dis","conventional.dis","direct.dis","assembly.dis"):
        shutil.copyfile(BUILD/file,root/file)
    result["binary"]=digest(binary.read_bytes())
    result["fixture"]=digest((BUILD/"vectors").read_bytes())
    (root/"review.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main(root):
    preflight(root)
    reviewed=review(root)
    logs=[]
    boots=[]
    for run in ("trial","repeat"):
        if digest((BUILD/"trial").read_bytes())!=reviewed["binary"]:
            raise ValueError("binary has changed")
        boot_id,log=boot(root,run,BUILD/"trial",BUILD/"vectors","DOT64 PASS")
        if boot_id in boots or "ORACLE PASS vectors=256 guarded_calls=4096" not in log:
            raise ValueError("missing evidence")
        boots.append(boot_id)
        draws={i:[] for i in range(8)}
        lines=re.findall(r"^TIME (\d+) (\d+) (\d+) (\d+)$",log,re.M)
        if len(lines)!=248 or len({(r,i) for r,i,n,v in lines})!=248:
            raise ValueError("missing samples")
        for r,i,n,v in lines:
            if not (0<=int(r)<31 and int(n)==20000):
                raise ValueError("timing schedule")
            draws[int(i)].append(int(v)/int(n))
        medians={NAMES[i]:statistics.median(samples) for i,samples in draws.items()}
        logs.append({"boot":boot_id,"median_ns_per_call":medians,
                     "observer_increment_ns":{k:medians[k+"_prefix"]-medians[k+"_final"]
                       for k in ("asm","raw","c","intrinsic")}})
    result={"status":"PASS","scope":"guest only","label_order":NAMES,
            "identical_streams":True,"measurements":logs}
    (root/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
