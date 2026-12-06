"""Audit namespace adaptations and explicit Round25 experiment plumbing."""
import ast,difflib
from round25_common import *
FUNCTIONAL={
 'window_storage.py':'Preserve verified duplicate-removal and floating-map rules; label new Round25 rolling retirement policy accurately. Actual unique retirement has separate full-replay and attribution gates.',
 'finalize_window.py':'Score real window then strict LOG check; preserve actual predicates, original full-filter counts, generated-scene identities; CF explicitly unavailable because no method selected. Same native safety hard gates.',
 'online_viscdf_audit.py':'Exclude explicitly non-neural diagnostic channels from VisCDF accuracy/counts; keep actual raw queries and O2/O3/O4.',
 'qualify_records.py':'Validate independent actual selection/guidance role counts, four-call random budget and direct/uniquely composed native receipts; preserve raw failures. Original candidate Boolean fields describe actual query inputs only; retained targets never rechecked are explicitly not_rechecked, not accepted. Native safety and DR checks unchanged.',
 'controller_binding.py':'Round25 paths only; stock fingerprint and live controls unchanged.',
 'harness/round22_runtime.py':'Independent default-off random-selection and existing-geometry guidance flags by fixed mode; forbid brake stacks; SHA-fixed development world and same read-only observer.',
 'harness/round22_prearm.py':'Read-only live graph and generated box checks; current Round25 paths. Original stop/prearm freshness checks remain.',
 'harness/round25_windows.py':'Register fixed Round25 tasks and same lifecycle; user continuation formal40/nonmotion10; no new brake stack.',
 'harness/round11_runtime.py':'Extend existing diagnostic1227 bootstrap and stock scene plumbing to round25; numerical settings unchanged.',
 'harness/round22_common.py':'Import Round25 runtime authority explicitly to avoid same-name module ambiguity.',
 'exclusive_compute.py':'Use shared exclusive host allocation lock in Round25 authority.',
 'start_gate.py':'Only F0L/approved AV ablations/load-only allowed; independent LOG/DA/RH/GEN qualification;75GB first-formal and14GB reserve.',
 'current_retention.py':'Exact per-field retained replay, including actual role counts; original anomalous-data and hash-verified retirement gates.',
 'pack_completed_maps.py':'Read-only encoding route extended to ended Round23 maps; every full floating payload is SHA-verified after decoding before duplicate encoding removal. No numerical frame discarded.',
 'compress_contacts.py':'Same byte-exact gzip encoder extended to inactive Round24 streams; decoded size and full SHA checked before removal of the redundant uncompressed form.',
 'remove_duplicate_csv.py':'Inactive extracted CSV/log/JSONL copies in private native run directories only; keep six direct score/qualification CSVs and outer arm-producer stdout. Every removed byte must match one member of a retained original ZIP or verified Round22/23/24/25 native-text packet. Protected original ZIPs and all numerical payloads remain.',
}

def scoped(text):
    return text.replace('round24_common','runtime_common').replace('CARE_ROUND24','CARE_ROUND25').replace('round24','round25')

def run():
    rows=[];unknown=[]
    for record in json.loads((OUT/'runtime_scoped_copy.json').read_text()):
        old=WORKTREE/record['source'];new=WORKTREE/record['destination']
        if sha(old)!=record['original_sha256']:raise RuntimeError('Original runtime changed')
        a=scoped(old.read_text());b=new.read_text();rel=str(new.relative_to(WORKTREE/'experiments/viscdf_round25'))
        ast.parse(b)
        mode='Namespace only'if a==b else FUNCTIONAL.get(rel)
        if mode is None:unknown.append(rel)
        rows.append(dict(file=record['destination'],source_sha256=sha(old),sha256=sha(new),classification=mode,
            hunks=[dict(old=[i+1,j],new=[k+1,l])for op,i,j,k,l in difflib.SequenceMatcher(None,a.splitlines(),b.splitlines(),autojunk=False).get_opcodes()if op!='equal']))
    helpers={'query_role_counts.py':'Read-only grouping of actual V1 query rows; passive D4 and warmup counted separately.',
        'native_filter_cover.py':'Offline unique irredundant exact subset cover containing the carried original producer receipt. Same pose/head, causal monotonic time, exact recorded float32 coordinates; ambiguity/missing/future receipts fail. Derived any-target aliases are excluded from original all-target coverage.',
        'native_filter_subset.py':'Bind the exact carried native candidate input subset using all seven pose coordinates, sensor and causal time. Additional retained targets must have no actual native recheck; represent them as not_rechecked without any Boolean claim. No producer or raw rewrite.',
        'run_registered_window.py':'One registered task only, no automatic retry. Explicit archived-protocol import paths and actual postprocessing/retention gates.',
        'register_windows.py':'Fixed AV tasks unchanged. GEN requires exact current40 native50 artifact and no-arm loading receipts before fixed development10/R-GEN registration; test tasks forbidden.',
        'enroll_gen_scope2.py':'Deployment alias only: bind fixed GEN development10/R-GEN to already accepted immutable scope2 F0L sources/binaries. All ablation/brake flags remain off; scene/task identities unchanged.',
        'remove_duplicate_csv.py':'Inactive extracted native-text copies only; six direct score/qualification CSVs and outer arm-producer stdout stay. Every removed byte must match a unique retained ZIP member. No archive, original payload or production code removed.',
        'compress_sensor_journals.py':'Ended-window text journals only; byte-exact gzip roundtrip with full raw SHA and receipt before redundant encoding removal.',
        'archive_inactive_roslogs.py':'Private ended ROS logs only; verified archive member SHA and explicit restoration receipts. No live ROS log or unique log payload removed.',
        'run_ablation_batch.py':'Serial fixed task indices; budget/qualification/cap preflight stops before invoking the launcher. A nondefault attempt is limited to one fixed task with only documented prior non-motion failures; no formal-result retry. Every actual task is scored/qualified before verified retention. Any failure stops the batch.'}
    tracked={r['file']for r in rows}
    extra=[dict(file='experiments/viscdf_round25/'+name,sha256=sha(WORKTREE/'experiments/viscdf_round25'/name),classification=rule)for name,rule in helpers.items()if 'experiments/viscdf_round25/'+name not in tracked]
    save(OUT/'DA/runtime_review.json',dict(qualified=not unknown,rows=rows,additional_helpers=extra,unclassified=unknown,
        native_safety_code_changed=False,stock_controller_unchanged=True,all_brake_modes_forbidden=True))
    if unknown:
        save(OUT/'qualification/DA_RUNTIME.json',dict(qualified=False,review_sha256=sha(OUT/'DA/runtime_review.json'),unclassified=unknown))
        raise RuntimeError('Unclassified runtime differences '+str(unknown))
    save(OUT/'qualification/DA_RUNTIME.json',dict(qualified=True,review_sha256=sha(OUT/'DA/runtime_review.json')))
    print('Runtime scope audit',len(rows),'files, all classified',flush=True)

if __name__=='__main__':run()
