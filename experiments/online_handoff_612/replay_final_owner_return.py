"""Reproduce the two real target owners and final receipts from the F2 empty repeat using a private planner."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

from run_disposition_component import build, digest, exercise
from score_tracking_stops import joint_stream
from slow_motion_attribution import messages


def extract(case,destination):
    tag=case.name
    archive=next(case.glob("baseline/fixed/runtime/*live_"+tag+".zip"))
    observation=next(case.rglob(tag+"_observation.jsonl"))
    events=[]
    targets=[json.loads(l) for l in observation.read_bytes().splitlines()]
    for e in targets:
        if e["stage"]!="scheduled" or not 36.<e["ros_s"]<47.1:continue
        f=e["fields"];point,=f["points"]
        labels=(f["observation_token"],f["region_token"],f["sensor"],f["local_direction"],
                "".join(str(int(v)) for v in f["q_vis_joint_mask"]),f["obligation_id"])
        events.append((round(e["ros_s"]*1e9),"target"," ".join(map(str,[*labels,*point,*f["q_vis"]]))))
    with ZipFile(archive) as z:
        triggers={int(r["raw_candidate_stamp_ns"]):int(r["query_stamp_ns"]) for _,r in messages(z,"candidate_replacement_trigger")}
        received={str(r["request_id"]):r for r in map(json.loads,z.read("run/projector_traces/candidate_replacement.jsonl").splitlines())
                  if r["event"]=="grant_received" and r["grant"]["granted"]=="1"}
        relevant={49,51,52,53,54,55,56}
        for stamp,r in messages(z,"verification_outcome"):
            if int(r["seq"]) not in relevant:continue
            raw=int(r["raw_candidate_stamp_ns"])
            query=triggers.get(raw,raw)
            events.append((stamp,"final",f"{raw} {query} "+" ".join(k+"="+v for k,v in r.items())))
        for stamp,r in messages(z,"candidate_replacement_request"):
            if 36e9<stamp<47.2e9:
                if r["action"].startswith("reserve"):
                    ack=received[r["request_id"]]
                    if r["query_stamp_ns"]!=ack["grant"]["query_stamp_ns"]:
                        raise ValueError("The native grant belongs to a different query")
                    # The recorder can trail the actual grant by more than the
                    # original freshness gate's remaining time (request 2).
                    stamp=round(ack["ros_s"]*1e9)
                events.append((stamp,"lease"," ".join(k+"="+v for k,v in r.items())))
        stamp,feedback=next((s,r) for s,r in messages(z,"visibility_acquisition_summary")
             if 47.07e9<s<48e9 and r.get("active_feedback_token")==events[0][2].split()[0] and r["active_query_status"]=="ok")
        events.append((stamp,"feedback"," ".join(k+"="+v for k,v in feedback.items())))
        follow=[(s,r) for s,r in messages(z,"tracker_summary") if stamp-60_000_000 < s < stamp+80_000_000
                and r["execution_state"]=="STOPPED_HOLD"]
        previous=max((x for x in follow if x[0]<stamp),key=lambda a:a[0])
        future=next(x for x in follow if int(x[1]["sample_ros_ns"])>stamp and x[0]>stamp)
        joints=joint_stream(z,["joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"])
        for cut in [s for s,kind,_ in events if kind in ("target","final")]:
            header=max(t for t in joints if t<cut);_,q,velocity=joints[header]
            events.append((header,"measured",str(header)+" "+" ".join(map(str,[*q,*velocity]))))
        for s,r in (previous,future):
            header=max(t for t in joints if t<=s);_,q,velocity=joints[header]
            events.append((s,"tracker",str(header)+" "+" ".join(map(str,[*q,*velocity]))+" "+
                           " ".join(k+"="+v for k,v in r.items())))
    if sum(e[1]=="target" for e in events)!=3 or sum(e[1]=="final" for e in events)!=7:
        raise ValueError("Incomplete original owner or rejection sequence")
    destination.write_text("".join(f"{stamp} {event} {fields}\n" for stamp,event,fields in sorted(events)))
    return dict(archive_sha256=digest(archive),observation_trace_sha256=digest(observation),
                input_sha256=digest(destination),events=len(events),case=tag)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("runtime","native-build","case","output","receipt"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--build-only",action="store_true");parser.add_argument("--run-only",action="store_true")
    a=parser.parse_args();work=Path(__file__).resolve().parents[2];folder=a.output.resolve()
    folder.mkdir(parents=True,exist_ok=True);native=a.native_build.resolve()
    fixture=work/"scripts/test_phase_e_final_owner_return_component.cpp"
    if not a.run_only:build(work,native,a.runtime.resolve(),folder,fixture)
    if not a.build_only:
        source=folder/"source_events.txt";hashes=extract(a.case,source)
        os.environ["CARE_OWNER_RETURN_SOURCE"]=str(source)
        exercise(folder/"disposition_fixture",native,fixture,a.receipt.resolve(),
                 ["actual owner 7 to 9 to 7 waypoint and all exact final payloads",
                  "real reserve, finish, full observation feedback and production tracker-hold disposition",
                  "different point, stale feedback, running work and missing bit cannot terminate"])
        d=json.loads(a.receipt.read_bytes());d.update(hashes)
        d["scope"]="Archived target, lease, final, measured joint, tracker and observation callback payloads replayed on an independent private ROS master. Candidate bookkeeping is fixture-controlled. Separate from the live task release denominator."
        a.receipt.write_text(json.dumps(d,indent=2)+"\n")
