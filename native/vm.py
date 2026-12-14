"""Offline diskless one-shot KVM guest. Host process never executes a trial binary."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import tempfile
import time

BUILD=Path("build/vm")
KERNEL=Path("/usr/lib/modules")/os.uname().release/"vmlinuz"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def image(test,fixture):
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        d=Path(tmp)
        for name in ("proc","dev"):
            (d/name).mkdir(mode=0o555)
        for name,src in (("init",BUILD/"init"),("trial",test),("vectors",fixture)):
            (d/name).write_bytes(src.read_bytes())
            (d/name).chmod(0o444 if name=="vectors" else 0o555)
        items=sorted(d.iterdir())
        for item in items:
            os.utime(item,(0,0))
        cp=subprocess.run(["cpio","--quiet","--reproducible","-o","-H","newc","--owner=0:0"],
                          cwd=d,input=b"".join((f.name+"\n").encode() for f in items),
                          stdout=subprocess.PIPE,check=True)
        return gzip.compress(cp.stdout,mtime=0)


def bounded(cmd,log):
    # Both deadline and serial output limit are enforced by the host.
    start=time.monotonic()
    raw=bytearray()
    with subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as proc,selectors.DefaultSelector() as poll:
        poll.register(proc.stdout,selectors.EVENT_READ)
        try:
            while True:
                left=35-(time.monotonic()-start)
                if left<=0 or not poll.select(left):
                    raise TimeoutError("VM deadline")
                data=os.read(proc.stdout.fileno(),4096)
                if not data:
                    break
                raw.extend(data)
                if len(raw)>131072:
                    raise ValueError("serial output exceeded bound")
            if proc.wait(timeout=2):
                raise RuntimeError("QEMU exited unsuccessfully")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.write_bytes(raw)
    return raw.decode(errors="replace").replace("\r","")


def boot(root,name,executable,fixture,success):
    if os.geteuid()==0:
        raise ValueError("host must be unprivileged")
    initrd=image(executable,fixture)
    with tempfile.NamedTemporaryFile(dir=BUILD,suffix=".cpio.gz") as temp:
        temp.write(initrd)
        temp.flush()
        cmd=["qemu-system-x86_64","-no-user-config","-nodefaults","-no-reboot",
             "-display","none","-monitor","none","-serial","stdio","-nic","none",
             "-accel","kvm","-cpu","host","-smp","1","-m","384M",
             "-sandbox","on,obsolete=deny,elevateprivileges=deny,spawn=deny,resourcecontrol=deny",
             "-kernel",str(KERNEL),"-initrd",temp.name,"-append",
             "console=ttyS0 quiet loglevel=3 panic=-1 rdinit=/init"]
        meta={"host_uid":os.getuid(),"command":cmd,"kernel":digest(KERNEL.read_bytes()),
              "initramfs":digest(initrd),"init":digest((BUILD/"init").read_bytes()),
              "fixture":digest(fixture.read_bytes()),"executable":digest(executable.read_bytes())}
        (root/(name+".json")).write_text(json.dumps(meta,indent=2)+"\n")
        log=bounded(cmd,root/(name+".log"))
    marker=re.search(r"^BOOT ([0-9a-f-]{36})$",log,re.M)
    if not (marker and "ISOLATION PASS" in log and "GUEST_EXIT 0" in log and success in log):
        raise RuntimeError(f"isolation or execution failed, inspect {name}.log")
    return marker[1],log


def preflight(root):
    root.mkdir(parents=True,exist_ok=False)
    fixture=BUILD/"probe.bin"
    fixture.write_bytes(b"ordinary control only\n")
    ids=[]
    for name in ("first","restore"):
        uid,log=boot(root,name,BUILD/"preflight",fixture,"PREFLIGHT PASS")
        ids.append(uid)
        print(log,flush=True)
    if ids[0]==ids[1]:
        raise RuntimeError("fresh restore not established")
    (root/"isolation.json").write_text(json.dumps({"status":"PASS","boot_ids":ids},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    preflight(p.parse_args().out)
