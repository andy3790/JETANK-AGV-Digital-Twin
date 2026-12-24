"""Verify every ZIP payload hash and CRC before extracting; standard Python."""
import argparse
import hashlib
import json
from pathlib import PurePosixPath
import zipfile


def verify(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names):
            raise ValueError("Unsafe or duplicate ZIP path")
        manifests=[n for n in names if n.count("/")==1 and n.endswith("/PACKAGE_MANIFEST.json")]
        if len(manifests)!=1:
            raise ValueError("Expected one package manifest")
        manifest=json.loads(z.read(manifests[0]))
        prefix=manifests[0].split("/")[0]+"/"
        expected={prefix+n for n in manifest["files"]}|{manifests[0]}
        if expected!=set(names):
            raise ValueError("ZIP contents differ from package manifest")
        for name,entry in manifest["files"].items():
            h=hashlib.sha256();size=0
            with z.open(prefix+name) as source:
                for chunk in iter(lambda:source.read(1024*1024),b""):
                    h.update(chunk);size+=len(chunk)
            if size!=entry["bytes"] or h.hexdigest()!=entry["sha256"]:
                raise ValueError("Payload fingerprint mismatch: "+name)
    return {"path":str(path),"role":manifest["role"],"files":len(manifest["files"]),
            "source_commit":manifest["source_commit"],"verified":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("zip")
    print(json.dumps(verify(p.parse_args().zip),indent=2))
