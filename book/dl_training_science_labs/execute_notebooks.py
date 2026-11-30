#!/usr/bin/env python3
"""Execute notebooks in fresh IPython processes, with no network/kernel sockets.

This verifies sequential Python cells and records real MIME outputs. It is not
evidence of execution on Google's hosted Colab service or of GPU compatibility.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import nbformat

ROOT = Path(__file__).resolve().parent


def execute_one(path):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    path=Path(path).resolve()
    nb=nbformat.read(path,as_version=4)
    nbformat.validate(nb)
    work=ROOT/"_notebook_runs"/path.stem
    work.mkdir(parents=True,exist_ok=True)
    os.chdir(work)
    shell=InteractiveShell.instance()
    count=0;started=time.perf_counter();warnings=[]
    for i,cell in enumerate(nb.cells):
        if cell.cell_type!="code":continue
        count+=1
        with capture_output(display=True) as captured:
            result=shell.run_cell(cell.source,store_history=True)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f"{path.name} cell {i}: {result.error_before_exec or result.error_in_exec}\n"
                               +captured.stdout+captured.stderr)
        cell.execution_count=count;cell.outputs=[]
        for name,value in [("stdout",captured.stdout),("stderr",captured.stderr)]:
            if value:cell.outputs.append(nbformat.v4.new_output("stream",name=name,text=value))
            if name=="stderr" and value:warnings.append(value)
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data",data=output.data,metadata=output.metadata))
    metadata=nb.metadata.setdefault("training_science",{})
    metadata["verification_engine"]="IPython InteractiveShell in a fresh process; not hosted Colab execution"
    metadata["verified_code_cells"]=count
    metadata["python_runtime"]=platform.python_version()
    nbformat.validate(nb)
    nbformat.write(nb,path)
    code_cells=[c for c in nb.cells if c.cell_type=="code"]
    summary=dict(file=path.name,lab_id=metadata.get("lab_id","index"),code_cells=count,
                 embedded_images=sum("image/png" in o.get("data",{}) for c in code_cells for o in c.outputs),
                 elapsed_seconds=time.perf_counter()-started,warnings=warnings,
                 notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),passed=True)
    runs=list((work/"lab_runs").glob("*/baseline/result.json"))+list((work/"lab_runs").glob("*/intervention/result.json"))
    summary["conditions"]=[]
    for run in runs:
        result=json.loads(run.read_text())
        summary["conditions"].append(dict(condition=run.parent.name,lab_id=result["lab_id"],
            checks=len(result["checks"]),passed_checks=sum(c["passed"] for c in result["checks"]),
            parameters=result["parameters"],seed=result["seed"]))
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--one",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--pattern",default="*.ipynb")
    args=parser.parse_args()
    if args.one:
        print(json.dumps(execute_one(args.one),ensure_ascii=False))
        return
    paths=sorted((ROOT/"notebooks").glob(args.pattern));results=[]
    def task(path):
        process=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--one",str(path)],
            capture_output=True,text=True,timeout=180,env={**os.environ,"MPLBACKEND":"Agg","PYTHONHASHSEED":"0"})
        if process.returncode:
            raise RuntimeError(f"Notebook failed: {path.name}\n{process.stdout}\n{process.stderr}")
        value=json.loads(process.stdout)
        if process.stderr:value["process_stderr"]=process.stderr
        return value
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures={executor.submit(task,p):p for p in paths}
        for future in as_completed(futures):
            value=future.result();results.append(value)
            print(f"PASS {value['file']} {value['code_cells']} cells, {value['embedded_images']} plots",flush=True)
    results.sort(key=lambda x:x["file"])
    report=dict(engine="fresh subprocess + IPython InteractiveShell",hosted_colab_executed=False,
        notebook_count=len(results),code_cells=sum(v["code_cells"] for v in results),
        elapsed_seconds=time.perf_counter()-started,results=results)
    (ROOT/"docs/notebook_validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(f"Verified {len(results)} notebooks, {report['code_cells']} code cells")


if __name__=="__main__":main()
