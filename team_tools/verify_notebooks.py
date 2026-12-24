"""Execute pristine default-OFF notebooks in real local Jupyter kernels."""
import ast
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"mobilenetv2_tools"))
from open_notebook import notebook_environment,RUNTIME


def main():
    os.environ.update(notebook_environment())
    sys.path.insert(0,str(RUNTIME))
    import nbformat
    from nbclient import NotebookClient
    directory=ROOT/".validation/notebooks_default"
    directory.mkdir(parents=True,exist_ok=True)
    for path in sorted((ROOT/"team_tools/notebooks").glob("*.ipynb")):
        nb=nbformat.read(path,as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type!="code":continue
            for node in ast.walk(ast.parse(cell.source)):
                if isinstance(node,ast.Assign):
                    for target in node.targets:
                        if isinstance(target,ast.Name) and target.id.startswith("RUN_") and target.id!="RUN_DIRECTORY":
                            if not isinstance(node.value,ast.Constant) or node.value.value is not False:
                                raise ValueError("Refusing enabled action: "+target.id+" in "+str(path))
        print("CHECK "+path.name,flush=True)
        NotebookClient(nb,timeout=90,startup_timeout=45,kernel_name="jetank",
                       resources={"metadata":{"path":str(ROOT)}}).execute()
        nbformat.write(nb,directory/path.name)
        print("PASS "+path.name,flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
