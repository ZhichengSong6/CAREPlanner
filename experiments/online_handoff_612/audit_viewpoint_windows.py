"""Reconstruct each E4 goal from the original map write, certificate, tracker and sensor packets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from attribute_envelope_evidence import ros_fields
from audit_mount_envelope import open_bag
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src/care_visibility_cdf/scripts"))
from local_chain_rays import raw_cloud
from viewpoint_goal import match_update

PERCEPTION="/care_planner/perception/"
RAW=PERCEPTION+"task_tof_ray_observations"
FILTERED=PERCEPTION+"valid_interval_tof_rays"
PROVENANCE=PERCEPTION+"tof_ray_observations/source_provenance"
UPDATE="/care_planner/viewpoint/map_update"


def words(text):
    return dict(v.split("=",1) for v in text.split() if "=" in v)


def frozen_proof(z,session,record,adapter_path):
    evidence=record["evidence"]; fused=evidence["fused_ns"];ident=session["id"]
    pairs={}
    provenance=set()
    native=[]
    with open_bag(z.read("run/geometry_observations.bag")) as bag:
        for topic,msg,_ in bag.read_messages(topics=[RAW,FILTERED,PROVENANCE,UPDATE]):
            if topic==PROVENANCE:
                p=json.loads(msg.data)
                if int(p["fused_stamp_sec"])*10**9+int(p["fused_stamp_nsec"])!=fused:continue
                for s in p["sources"]:
                    if (int(s["sensor_id"])==evidence["sensor"] and
                        int(s["source_stamp_sec"])*10**9+int(s["source_stamp_nsec"])==evidence["source_ns"] and
                        (s["source_stamp_sec"],s["source_stamp_nsec"])==(s["tf_request_stamp_sec"],s["tf_request_stamp_nsec"])):
                        provenance.add(p["ray_data_sha256"])
            elif topic==UPDATE:
                item=words(msg.data)
                if int(item["id"])==ident and int(item["fused_ns"])==fused:native.append(item)
            elif msg.header.frame_id=="base_link" and msg.header.stamp.to_nsec()==fused:
                pairs[topic]=(hashlib.sha256(msg.data).hexdigest(),raw_cloud(msg))
    member="run/valid_interval_rays.jsonl"
    adapter_sha=None
    if member in z.namelist():
        adapter_bytes=z.read(member)
    elif adapter_path.is_file():
        adapter_bytes=adapter_path.read_bytes()
    else:
        adapter_bytes=b""
    if adapter_bytes:adapter_sha=hashlib.sha256(adapter_bytes).hexdigest()
    adapter=any(a.get("status")=="published" and a["input_stamp_ns"]==fused and
                a["input_sha256"]==evidence["raw_sha"] and a["output_sha256"]==evidence["filtered_sha"]
                for a in (json.loads(l) for l in adapter_bytes.splitlines() if l))
    checks=[match_update(m,pairs[RAW],pairs[FILTERED],provenance,tuple(session["cell"]))
            for m in native] if RAW in pairs and FILTERED in pairs else []
    acceptance=[int(v["ros_ns"]) for v in session["native"] if v["event"] in ("request_normal","started")]
    end=[int(v["ros_ns"]) for v in session["native"] if v["event"] not in ("request_normal","started","at_view")]
    current=bool(acceptance and record["token"]==session["token"] and
                 min(acceptance)<=evidence["source_ns"]<=evidence["fused_ns"]<=evidence["map_ns"]
                 and (not end or evidence["map_ns"]<=min(end)))
    return dict(adapter_trace_sha256=adapter_sha,original_source_and_tf=evidence["raw_sha"] in provenance,adapter_input_output_sha=adapter,
                native_write_matches_any_raw=any(v==evidence for v in checks),within_native_token=current,
                qualified=bool(adapter and current and any(v==evidence for v in checks)))


def audit(workspace,tag):
    folder=workspace/".runtime_tmp"/tag
    receipt=json.loads((folder/"baseline/runs"/(tag+".json")).read_bytes())
    if receipt["status"]!="COMPLETE":raise ValueError("Unfinished trial "+tag)
    archive=next((folder/"baseline/fixed/runtime").glob("*live_"+tag+".zip"))
    with archive.open("rb") as f:
        digest=hashlib.sha256()
        for data in iter(lambda:f.read(4*1024*1024),b""):digest.update(data)
    if digest.hexdigest()!=receipt["result"]["archive_sha256"]:raise ValueError("Archive mismatch "+tag)
    lo,hi=[receipt["result"]["benchmark_window"][k] for k in ("start_ros_ns","end_ros_ns")]
    adapter=folder/"baseline/fixed/runtime/logs/c5_5_vbc_gcdf_regime"/("phase_e_goal_"+receipt["case"]+"_"+receipt["batch"])/"run/valid_interval_rays.jsonl"
    with ZipFile(archive) as z:
        trace=[json.loads(l) for l in z.read("run/projector_traces/viewpoint_goal.jsonl").splitlines() if l]
        marker=[v for v in trace if v["event"]=="configured"]
        if not marker:raise ValueError("Missing E4 startup receipt in "+tag)
        selected=[v for v in trace if lo<=v["ros_ns"]<=hi]
        searches=[v for v in selected if v["event"]=="search"]
        offers={v["id"]:{**v,"native":[],"raw_segments":[],"issued":[],"observations":[],"search":None}
                for v in selected if v["event"]=="offered"}
        for o in offers.values():
            relevant=[v for v in searches if v["token"]==o["token"] and v["cell"]==o["cell"] and v["ros_ns"]<=o["ros_ns"]]
            if relevant:o["search"]=relevant[-1]["result"]
        for v in selected:
            if v.get("id") not in offers:continue
            if v["event"]=="native":offers[v["id"]]["native"].append(v["receipt"])
            if v["event"]=="observed":offers[v["id"]]["observations"].append(v)
        if offers:
            logs=folder/"baseline/fixed/runtime/outputs/cdf_model_ab"/(tag+"_ros_logs")
            source=[p for p in logs.glob("*/rosout.log*") if p.is_file()]
            def accept_segment(line):
                if "[VIEWPOINT_SEGMENT]" not in line:return
                fields=words(line.split("[VIEWPOINT_SEGMENT]",1)[1])
                ident=int(fields["id"]);stamp=int(fields["raw_stamp_ns"])
                if ident in offers and stamp not in offers[ident]["raw_segments"]:
                    offers[ident]["raw_segments"].append(stamp)
            for path in source:
                with path.open(errors="replace") as stream:
                    for line in stream:accept_segment(line)
            for line in z.read("logs/controlled.log").decode(errors="replace").splitlines():accept_segment(line)
        verdicts=list(ros_fields(z,"verification_outcome"))
        acceptance={int(d["execution_stamp_ns"]) for _,d in ros_fields(z,"tracker_summary") if d.get("execution_stamp_ns","").isdigit()}
        for v in offers.values():
            raw=set(v["raw_segments"])
            for at,d in verdicts:
                r=int(d.get("raw_candidate_stamp_ns",0))
                if r in raw and d.get("committed")=="1":
                    execution=int(d["execution_stamp_ns"])
                    v["issued"].append(dict(raw_ns=r,audit_ns=int(d["audited_trajectory_stamp_ns"]),
                          execution_ns=execution,verification_ns=at,tracker_received=execution in acceptance))
            for proof in v["observations"]:proof["replay"]=frozen_proof(z,v,proof,adapter)
        costs=[v["result"]["elapsed_ms"] for v in searches]
        target=marker[0].get("directed_cell")
        scans=[v for v in selected if v["event"]=="frontier_scan"]
        source_scans=[v for v in scans if target is not None and target in v.get("recent_cells",[])]
        return dict(tag=tag,scene=receipt["configuration"],seed=json.loads((folder/"comparison.json").read_bytes())["seed"],
                    archive_sha256=digest.hexdigest(),window_ros_ns=[lo,hi],
                    directed_cell=target,frontier_scans=len(scans),target_in_frontier_scans=len(source_scans),
                    no_viewpoint=sum(v["result"]["status"] in ("no_candidate","timeout") for v in searches),
                    frontier_selected=sum(v["event"]=="frontier_scan" and v.get("selected") is not None for v in selected),
                    searches=len(searches),p90_ms=float(np.percentile(costs,90)) if costs else None,
                    offers=len(offers),issued=sum(len(v["issued"]) for v in offers.values()),
                    observed=sum(p["replay"]["qualified"] for v in offers.values() for p in v["observations"]),
                    search_results=searches,sessions=list(offers.values()),
                    outcomes={k:sum(v["result"]["status"]==k for v in searches)
                              for k in sorted({v["result"]["status"] for v in searches})})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("tags",nargs="+");a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    records=[]
    for tag in a.tags:
        rec=audit(a.workspace,tag);records.append(rec)
        (a.output/(tag+"_viewpoint.json")).write_text(json.dumps(rec,indent=2)+"\n")
    fields=["tag","scene","seed","directed_cell","frontier_scans","target_in_frontier_scans","frontier_selected","searches","no_viewpoint",
            "offers","issued","observed","p90_ms","outcomes"]
    with (a.output/"directed_results.csv").open("w") as f:
        writer=csv.DictWriter(f,fields,extrasaction="ignore");writer.writeheader();writer.writerows(records)
    return records


if __name__=="__main__":main()
