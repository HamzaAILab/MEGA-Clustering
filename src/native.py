"""Optional native acceleration of exactly the row-major update order."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    path=Path(__file__).with_name('mega_fast.so')
    if not path.is_file():
        raise RuntimeError('Build src/mega_fast.so as described in README.md first')
    fn=ctypes.CDLL(str(path)).mega_sweep
    matrix=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
    fn.argtypes=[matrix,matrix,ctypes.c_int64]
    fn.restype=ctypes.c_int64
    return fn


def fast_sweep(b,s):
    if b.ndim!=2 or b.shape!=s.shape or b.shape[0]!=b.shape[1]:
        raise ValueError('Expected two square matrices of equal size')
    out=np.array(b,dtype=np.float64,order='C',copy=True)
    idx=_kernel()(out,np.ascontiguousarray(s,dtype=np.float64),len(out))
    if idx>=0:
        raise ValueError(f'Invalid weights at {divmod(idx,len(out))}')
    return out
