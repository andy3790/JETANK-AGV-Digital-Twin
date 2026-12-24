"""Create five self-contained source/data/tool ZIPs; never install or train."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_package import verify

ROLES={"maintenance":"01_project_maintenance", "collision":"02_collision_head", "road":"03_road_head",
       "simulator":"04_virtual_simulator", "integration":"05_integration_test"}
NOTEBOOKS={"collision":"Collision_Head", "road":"Road_Head", "integration":"Integration", "simulator":"Data_Collection", "maintenance":"Data_Collection"}
SKIP_DIRS={".git",".venv",".venv-jetson",".runtime",".validation",".pytest_cache","__pycache__", ".notebook_runtime",".notebook_state",".ipynb_checkpoints",".preview_temp","deliverables",".aws",".codex",".agents",".vscode",".idea"}
STARTER=["mobilenetv2_tools/runs/auto_labels_20261116_01", "mobilenetv2_tools/runs/action_v6_20261116/prepared_bounded"]


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT).decode("utf-8").strip()


def eligible(path):
    return not any(p in SKIP_DIRS for p in path.parts) and not path.name.startswith(".env") and not path.name.endswith((".pyc",".blend1"))


def walk(folder):
    for base,dirs,files in os.walk(folder,followlinks=False):
        dirs[:]=[d for d in dirs if d not in SKIP_DIRS and not (Path(base)/d).is_symlink()]
        for name in files:
            p=Path(base)/name
            if p.is_symlink():
                raise ValueError("Archive a resolved source explicitly, not a symlink: "+str(p))
            if eligible(p.relative_to(ROOT)):
                yield p


def selected(role):
    if role=="maintenance":
        return {p.relative_to(ROOT).as_posix():p for p in walk(ROOT)}
    paths=git("ls-files","--cached","--others","--exclude-standard","-z").split("\0")
    result={}
    keep_notebooks={NOTEBOOKS[role],"Data_Collection"}
    if role!="simulator":keep_notebooks.add("Jetank_Test")
    for name in paths:
        if not name:continue
        p=Path(name)
        if not eligible(p):continue
        if "team_tools/notebooks/" in name and p.stem not in keep_notebooks:continue
        if name.startswith("PJT07_번역본/") or name=="mobilenetv2_tools/notebooks/Jetank_Training.ipynb":continue
        result[p.as_posix()]=ROOT/p
    for folder in STARTER:
        for p in walk(ROOT/folder):result[p.relative_to(ROOT).as_posix()]=p
    for name in ("team_tools/reference/shared_backbone_v6.pt","mobilenetv2_tools/data/latest_collection.json"):
        result[name]=ROOT/name
    return result


def start_text(role,commit):
    title={"maintenance":"전체 유지관리", "collision":"Collision Check 담당", "road":"Road Following 담당", "simulator":"가상 시뮬레이터", "integration":"최종 통합·시험"}[role]
    device_note = ("실차 검사는 헤드 제작 또는 통합 ZIP의 `Jetank_Test.ipynb`를 사용하세요." if role=="simulator" else
                   "실차는 `team_tools/notebooks/Jetank_Test.ipynb`의 환경/카메라 추론 검사 단계까지 준비되어 있습니다.")
    return f'''# JETANK — {title}

소스 커밋: `{commit}`. 공통 릴리스: `jetank-team-v6-20261116`.
ZIP 전체를 한 폴더에 풀고 원래 상대 폴더 구조를 유지하세요. 다른 패키지의 설치/결과에 의존하지 않습니다.

1. `team_tools/README.md`를 읽고 Python 3.11/3.12와 Blender를 준비합니다.
2. Windows: `powershell -NoProfile -ExecutionPolicy Bypass -File "team_tools/Setup Team.ps1" -Profile {"sim" if role=="simulator" else "cpu"}`. NVIDIA PC는 `-Profile cuda`를 선택할 수 있습니다.
3. `team_tools/Start Here.cmd`를 실행하고 `team_tools/notebooks/{NOTEBOOKS[role]}.ipynb`를 사용합니다.
4. agent에게 `team_tools/prompts/{role}.md`를 전달하세요. 데이터 생성은 학습을 시작하지 않습니다.
5. 헤드 제작은 각자의 데이터로 진행하고 전달 ZIP만 통합 담당자에게 보냅니다.

포함된 24장/120조건은 점검용입니다. 학습된 v6 헤드나 완성 모델은 포함하지 않습니다.
공통 백본 파일은 모든 역할 ZIP에서 동일합니다. `team_tools/reference/release.json`으로 검사합니다.
{device_note} v6 모터 제어는 실측 속도 공급과 보정 전에는 거부됩니다.
전체 구성, 제외 항목, 파일별 SHA256은 `PACKAGE_MANIFEST.json`에 있습니다.
''' + ('''
## 전체 프로젝트 복구
이 ZIP은 원본 사진·번역 노트북·생성 데이터·기존 학습 가중치·평가 기록과 `project-history.bundle`을 포함합니다.
Git 작업 이력이 필요하면 다른 빈 폴더에 `git clone project-history.bundle restored_source`를 실행한 뒤 이 ZIP의 데이터/가중치 폴더를 같은 상대 위치로 복사하세요.
Python 가상환경·Jupyter 캐시·Blender 실행 파일은 각 PC에 재설치합니다. 역사 기록의 절대 경로는 당시 증거이며 현재 활성 파일 경로로 쓰지 않습니다.
''' if role=="maintenance" else "")


def add(z,prefix,name,value):
    h=hashlib.sha256();size=0
    with z.open(prefix+name,"w",force_zip64=True) as out:
        if isinstance(value,bytes):
            out.write(value);h.update(value);size=len(value)
        else:
            stat=value.stat()
            with value.open("rb") as src:
                for chunk in iter(lambda:src.read(1024*1024),b""):
                    out.write(chunk);h.update(chunk);size+=len(chunk)
            if (stat.st_size,stat.st_mtime_ns)!=(value.stat().st_size,value.stat().st_mtime_ns):
                raise ValueError("Source changed while packaging: "+str(value))
    return {"bytes":size,"sha256":h.hexdigest()}


def build(output,allow_dirty=False):
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/"deliverables"):
        raise ValueError("Write release archives under this workspace's deliverables folder")
    if output.exists():raise FileExistsError(output)
    if git("status","--porcelain") and not allow_dirty:
        raise ValueError("Commit validated source before release packaging")
    lock=json.loads((ROOT/"team_tools/reference/release.json").read_text(encoding="utf-8"))
    h=hashlib.sha256((ROOT/lock["backbone_file"]).read_bytes()).hexdigest()
    if h!=lock["backbone_file_sha256"]:raise ValueError("Shared reference changed")
    output.mkdir(parents=True)
    commit=git("rev-parse","HEAD")
    bundle=output/"project-history.bundle"
    subprocess.run(["git","bundle","create",str(bundle),"--all"],cwd=ROOT,check=True)
    subprocess.run(["git","bundle","verify",str(bundle)],cwd=ROOT,check=True,capture_output=True)
    catalog={"source_commit":commit,"source_dirty":bool(git("status","--porcelain")), "release":lock,
             "training_executed":False,"packages":[],"excluded":["nonportable virtual environments", "Jupyter/cache/temp files", "Blender installation", ".validation diagnostic fixtures", "secret/editor config"],
             "verification":"Every archived payload is read back and SHA256/CRC checked."}
    for role,label in ROLES.items():
        print("PACKAGING "+role,flush=True)
        paths=selected(role)
        paths["START_HERE.md"]=start_text(role,commit).encode("utf-8")
        paths["package_profile.json"]=json.dumps({"role":role,"source_commit":commit}).encode()
        if role=="maintenance":paths["project-history.bundle"]=bundle
        path=output/(label+".zip")
        prefix="jetank_"+role+"/"
        manifest={"format":"jetank-tool-package-v1","role":role,"source_commit":commit,"source_dirty":catalog["source_dirty"],
                  "reference":lock,"excluded":catalog["excluded"],"files":{}}
        with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            for name,value in sorted(paths.items()):
                manifest["files"][name]=add(z,prefix,name,value)
            z.writestr(prefix+"PACKAGE_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2))
        result=verify(path)
        digest=hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
        result.update(zip=path.name,bytes=path.stat().st_size,sha256=digest.hexdigest())
        catalog["packages"].append(result)
        print("VERIFIED "+role+" "+str(path.stat().st_size),flush=True)
        (output/"catalog.json").write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (output/"SHA256SUMS.txt").write_text("".join(p["sha256"]+"  "+p["zip"]+"\n" for p in catalog["packages"]),encoding="utf-8")
    return catalog


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"deliverables/team_20261116")
    p.add_argument("--allow-dirty",action="store_true",help="Development QA only; release records dirty state")
    args=p.parse_args()
    print(json.dumps(build(args.output,args.allow_dirty),ensure_ascii=False,indent=2))
