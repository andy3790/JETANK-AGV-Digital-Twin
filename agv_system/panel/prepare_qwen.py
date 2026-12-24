"""Optional one-time, local GGUF conversion for the Pi. Original stays intact."""
import ctypes
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare():
    import llama_cpp as llama
    if not os.getenv("LLAMA_MODEL_PATH"):
        raise SystemExit("LLAMA_MODEL_PATH에 원본 GGUF 파일을 지정하세요.")
    source = Path(os.environ["LLAMA_MODEL_PATH"]).expanduser()
    dest = Path("phase12deploy/Qwen3-0.6B-Q4_K_M.gguf")
    if dest.exists() or not source.is_file():
        raise SystemExit("기존 변환본 또는 원본 모델 경로를 확인하세요.")
    dest.parent.mkdir(exist_ok=True)
    llama.llama_backend_init()
    params = llama.llama_model_quantize_default_params()
    params.nthread = 2
    params.ftype = llama.LLAMA_FTYPE_MOSTLY_Q4_K_M
    with TemporaryDirectory(dir=dest.parent) as folder:
        output = Path(folder)/dest.name
        rc = llama.llama_model_quantize(os.fsencode(source),os.fsencode(output),ctypes.byref(params))
        if rc or not output.stat().st_size:
            raise RuntimeError("GGUF 변환 실패")
        os.link(output,dest)
    print(dest)


if __name__=="__main__":
    prepare()
