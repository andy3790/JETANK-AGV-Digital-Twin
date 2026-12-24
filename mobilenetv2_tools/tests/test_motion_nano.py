"""Binding transport tests with a fake GPU; these are not Nano benchmarks."""
import sys
import types
import numpy as np
import pytest

from jetank_ml.common import ROOT, contract, input_shapes, output_shapes, output_names, file_hash, write_json
from jetank_ml.motion import candidates
from jetank_ml.nano import TRTRunner


def test_two_inputs_and_persistent_tensor_buffers(tmp_path, monkeypatch):
    spec=contract(ROOT/"configs/contract_motion_v6.json")
    shapes=dict(input_shapes(spec), **dict(zip(output_names(spec),output_shapes(spec))))
    keys=list(shapes)
    allocations=[]
    class Device:
        def __init__(self,n): self.data=np.zeros(n//4,np.float32);allocations.append(self)
        def __int__(self): return allocations.index(self)+1
    class Context:
        def execute_async_v2(self,bindings,stream_handle):
            assert allocations[1].data.shape==(80,)
            for i in range(2,len(keys)): allocations[i].data[:]=i
            return True
    class Engine:
        num_bindings=len(keys)
        def get_binding_name(self,i): return keys[i]
        def get_binding_shape(self,i): return shapes[keys[i]]
        def get_binding_dtype(self,i): return np.float32
        def binding_is_input(self,i): return keys[i] in input_shapes(spec)
        def create_execution_context(self): return Context()
    class Logger:
        WARNING=1
        def __init__(self,*a): pass
    class Runtime:
        def __init__(self,*a): pass
        def deserialize_cuda_engine(self,*a): return Engine()
    trt=types.ModuleType("tensorrt")
    trt.Logger=Logger;trt.Runtime=Runtime;trt.nptype=lambda t:t
    driver=types.ModuleType("pycuda.driver")
    driver.Stream=lambda:types.SimpleNamespace(handle=1,synchronize=lambda:None)
    driver.pagelocked_empty=lambda n,dtype:np.zeros(n,dtype)
    driver.mem_alloc=Device
    driver.memcpy_htod_async=lambda device,host,stream:np.copyto(device.data,host)
    driver.memcpy_dtoh_async=lambda host,device,stream:np.copyto(host,device.data)
    cuda=types.ModuleType("pycuda");cuda.__path__=[];cuda.driver=driver
    for name,module in (("tensorrt",trt),("pycuda",cuda),("pycuda.driver",driver),("pycuda.autoinit",types.ModuleType("pycuda.autoinit"))):
        monkeypatch.setitem(sys.modules,name,module)
    path=tmp_path/"test.engine";path.write_bytes(b"fake-not-tensorrt")
    write_json(path.with_suffix(".json"),{"engine_sha256":file_hash(path),"contract":spec})
    runner=TRTRunner(path)
    x=np.zeros((1,3,224,224),np.float32)
    a=candidates(spec,[0.,0.])[None]
    out=runner(x,a)
    assert [v.shape for v in out]==list(output_shapes(spec))
    ids=[id(v) for v in allocations]
    a=candidates(spec,[.08,.6])[None]
    runner(x,a)
    assert ids==[id(v) for v in allocations]
    np.testing.assert_array_equal(allocations[1].data,a.ravel())
    with pytest.raises(ValueError): runner(x)
    with pytest.raises(ValueError): runner(x,a[:,:3])
