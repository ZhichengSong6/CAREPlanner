"""Approved R1 default, explicit legacy diagnostic, dense-bin/domain parity."""
import os
from pathlib import Path
import numpy as np
from unified_margin import UnifiedMargin, JOINTS, LINKS, runtime_table, R1_SHA

def run(root):
    source=Path(__file__).resolve().parents[2]
    urdf=source/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
    for k in ('CARE_BRAKE_START_ENVELOPE_FILE','CARE_DIAGNOSTIC_RUN','CARE_DIAG_OLD_BRAKE_TABLE'):
        os.environ.pop(k,None)
    default=runtime_table(); m=UnifiedMargin.load(default,urdf,JOINTS)
    assert m.sha256==R1_SHA and len(m.edges)==17
    for l in LINKS:
        _,cap,bins=m.rows[l]
        for i,edge in enumerate(m.edges):
            if edge>cap: continue
            assert m.at_speed(l,edge)==bins[i]
            if i and edge>0:
                assert m.at_speed(l,float(np.nextafter(m.edges[i-1],edge)))==bins[i]
        try:m.at_speed(l,float(np.nextafter(cap,float('inf'))));raise AssertionError('unsupported speed accepted')
        except ValueError:pass
    old=root/".runtime_tmp/c627gf014e1/baseline/fixed/runtime/brake_start_envelope.json"
    for diag,legacy in [('false','false'),('true','false'),('false','true')]:
        os.environ.update(CARE_DIAGNOSTIC_RUN=diag,CARE_DIAG_OLD_BRAKE_TABLE=legacy)
        try:runtime_table(old);raise AssertionError('implicit old table accepted')
        except ValueError:pass
    os.environ.update(CARE_DIAGNOSTIC_RUN='true',CARE_DIAG_OLD_BRAKE_TABLE='true')
    assert runtime_table(old)==old
    assert len(UnifiedMargin.load(old,urdf,JOINTS).edges)==11
    print('R20 R1 default/hash, closed-upper bins, domain refusal, explicit diagnostic old table: PASS')

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
