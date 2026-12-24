"""Freeze a driving candidate on validation sessions and development-only trajectories."""
from pathlib import Path
import shutil
import tempfile
from image_follow_data import OUTPUT
from field_recordings import ROOT,load,save,sha


def selection(root):
    validation=root/"validation_final/perception.json"
    validation_rows=load(validation)
    threshold=float(min(validation_rows,key=lambda k:(validation_rows[k]["false_visible"],validation_rows[k]["miss"])))
    if (root/"model").exists():
        raise FileExistsError(root/"model")
    alternatives=[]
    for name,dev in (("candidate_arc","dev_arc33"),("candidate_follow","dev_mix33")):
        folder=root/dev
        model=load(root/name/"auto_candidate.json")
        if model["track_probability"]!=threshold:
            raise ValueError("Rerun development trials with selected validation threshold")
        cases=[load(f) for f in folder.glob("*.json")]
        laps=[r for r in cases if r["condition"]=="nominal" and r["trial"].startswith("lap")]
        merges=[r for r in cases if r["condition"]=="nominal" and r["trial"].startswith("merge")]
        stress=[r for r in cases if r["condition"]!="nominal"]
        if not(len(laps)==len(merges)==6 and len(stress)==4):
            raise ValueError("Development comparison incomplete")
        clean=lambda r:r["lap"] and not r["visible_stops"] and not r["wrong_branch_entries"]
        settings=laps[0]["image_steering"]
        if not all(r["image_steering"]==settings for r in cases):
            raise ValueError("Inconsistent development settings")
        alternatives.append(dict(name=name,development=dev,settings=settings,clean_laps=sum(map(clean,laps)),
            merges=sum(r["merge_pass"] for r in merges),stress_clean=sum(map(clean,stress)),
            strict_merges=sum(r["strict_merge"] for r in merges),longest_s=max(r["samples"][-1][0] for r in laps)))
    winner=max(alternatives,key=lambda r:(r["clean_laps"],r["merges"],r["stress_clean"],r["strict_merges"],-r["longest_s"]))
    if winner["clean_laps"]!=6 or winner["merges"]!=6:
        raise ValueError("Development laps/merges failed: "+str(alternatives))
    candidate=root/winner["name"]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage=Path(tmp)/"model"
        shutil.copytree(candidate,stage)
        meta=load(stage/"auto_candidate.json")
        meta.update(image_steering=winner["settings"],threshold_validation_sha256=sha(validation),
                    controller_sha256=sha(ROOT/"team_tools/jetson_upload/image_follow.py"))
        pigment_file=root/"pigment_fit.json"
        if pigment_file.is_file():
            pigment=load(pigment_file)
            meta["image_steering"]=dict(meta["image_steering"],pigment_model={k:pigment[k] for k in ("weights","bias","cutoff")})
            meta["pigment_fit_sha256"]=sha(pigment_file)
        save(stage/"auto_candidate.json",meta)
        save(stage/"selection.json",dict(alternatives=alternatives,selected=winner["name"],threshold=threshold,
                                        used_fixed_test=False,used_historical_incident=False))
        stage.rename(root/"model")
    print(winner,flush=True)


if __name__=="__main__":
    selection(OUTPUT)
