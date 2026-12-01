"""Memoize only unchanged input-to-map arithmetic; execute the complete frozen Newton solve."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import textwrap
import numpy as np


def bits(value):
    a=np.asarray(value)
    return a.dtype.str,a.shape,a.strides,a.tobytes()


def install(descriptor, output):
    from tm02.s1_material import ReferenceColumns

    original=ReferenceColumns.step
    source=textwrap.dedent(inspect.getsource(original))
    start=source.index('    maps = np.where(')
    end=source.index('    q = qprev.copy()',start)
    # Both cache misses and the ordinary path run the five original NumPy statements.
    environment=dict(original.__globals__)
    compute_source='def compute(self, n, normal, displacement):\n'+source[start:end]+'    return maps, origin, derivative\n'
    exec(compile(compute_source,original.__code__.co_filename+':map-arithmetic','exec'),environment)
    compute=environment['compute']
    proof_pending=True
    def intermediates(law,n,normal,dt,mask):
        nonlocal proof_pending
        if n<32 or normal.ndim!=1 or mask.ndim!=1 or normal.dtype!=np.float64 or mask.dtype!=np.bool_:
            return compute(law,n,normal,mask)
        fixed=bool(mask[0])
        if (fixed and not mask.all()) or (not fixed and mask.any()):
            return compute(law,n,normal,mask)
        # Exact signed input bytes and array layouts, including current material coefficients.
        # The previous strain and internal state are consumed by the original solver below.
        key=(bits(normal),bits(mask),bits(dt),tuple(np.geterr().items()),tuple(bits(x) for x in (
            law.mixed_map,law.free_map,law.ct,law.co,law.ce,law.v,law.a,law.o)))
        cache=getattr(law,'_w62_reference_maps',None)
        if cache is None:
            cache={};law._w62_reference_maps=cache
        previous=cache.get(fixed)
        if previous is not None and previous[0]==key:
            if proof_pending:
                path=Path(output)/'w62-reference-map-hit.json'
                proof=dict(lease=os.environ['W62_M1_LEASE'],pid=os.getpid(),rows=n,dt=float(dt),fixed=fixed,
                           normal_sha256=sha256(key[0][-1]).hexdigest(),mask_sha256=sha256(key[1][-1]).hexdigest(),
                           source_sha256=descriptor['sha256'],original_function_sha256=descriptor['original_function_sha256'],
                           cached_arrays={k:list(x.shape) for k,x in zip(('maps','origin','derivative'),previous[1])})
                tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(proof,indent=2)+'\n');tmp.replace(path)
                proof_pending=False
            return previous[1]
        result=compute(law,n,normal,mask)
        for a in result:a.flags.writeable=False
        cache[fixed]=(key,result)
        return result
    environment['_w62_maps']=intermediates
    replacement=source[:start]+'    maps, origin, derivative = _w62_maps(self,n,normal,dt,displacement)\n'+source[end:]
    exec(compile(replacement,original.__code__.co_filename+':registered-map-cache','exec'),environment)
    ReferenceColumns.step=environment['step']
