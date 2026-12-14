"""Independent exact dyadic oracle. No kernel or process-under-test imports."""
from fractions import Fraction
from pathlib import Path
import random
import struct


def single(q):
    if q==0:
        return Fraction(0)
    size=abs(q.numerator).bit_length()-q.denominator.bit_length()
    if abs(q)<Fraction(2)**size:
        size-=1
    unit=Fraction(2)**max(size-23,-149)
    return unit*round(q/unit)


def sample(a,b):
    expected=[]
    acc=Fraction()
    for k,(x,y) in enumerate(zip(a,b,strict=True)):
        term=single(Fraction(x)*Fraction(y))
        acc=single(acc+term)
        if k%8==7:
            expected.append(float(acc))
    return struct.pack("<136f",*a,*b,*expected)


def inputs():
    yield ([0.]*64,[1.]*64)
    yield ([1.]*64,[1.]*64)
    yield ([2**24,1.,-2**24,1.]*16,[1.]*64)
    yield ([1.,2.**-24,0.,0.,-1.,2.**-149,2.**-148,0.]*8,[1.]*64)
    yield ([2.**-126]*64,[.5]*64)
    rng=random.Random(64000260)
    for _ in range(251):
        def vector():
            # Signed dyadic numbers with no more than 24 significant bits.
            return [rng.randint(-(2**23),2**23)*2.**rng.randint(-50,-10) for _ in range(64)]
        yield vector(),vector()


if __name__=="__main__":
    Path("build/vm/vectors").write_bytes(b"".join(sample(a,b) for a,b in inputs()))
