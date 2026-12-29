import numpy as np
from tinygrad import Tensor
def case(name, f):
    w = Tensor([1., 2., 3.]).clone().realize(); old = f(w); w.assign(w + 10); Tensor.realize(old, w); print(name, "old", old.tolist(), "w", w.tolist())
case("w itself            ", lambda w: w)
case("w.contiguous()      ", lambda w: w.contiguous())
case("w.pad((0,0))        ", lambda w: w.pad((0, 0)))
case("w.pad((0,1))        ", lambda w: w.pad((0, 1)))
case("w.pad((0,1)).contig ", lambda w: w.pad((0, 1)).contiguous())
case("w[0:3]              ", lambda w: w[0:3])
case("w[0:2]              ", lambda w: w[0:2])
case("w[0:2].contiguous() ", lambda w: w[0:2].contiguous())
case("w + 0               ", lambda w: w + 0)
case("w * 1               ", lambda w: w * 1)
case("w * 2               ", lambda w: w * 2)
case("w.clone()           ", lambda w: w.clone())
