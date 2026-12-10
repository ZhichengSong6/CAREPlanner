"""Pure prearm dependency fixtures; no launcher, ROS or stop mutation."""
import shutil
from round26_common import *

def run():
    import start_gate as gate
    original=gate.OUT;fixture=TMP/'checks'/('prearm_'+str(time.time_ns()));fixture.mkdir(parents=True)
    try:
        gate.OUT=fixture
        missing=gate.check('F0L',rehearsal=True)
        assert not missing['allowed']and 'stock controller baseline missing before launch'in missing['reasons']
        (fixture/'controller').mkdir();shutil.copyfile(original/'controller/baseline.json',fixture/'controller/baseline.json')
        partial=gate.check('F0L',rehearsal=True)
        assert 'passive stock output audit receipt missing before launch'in partial['reasons']
        (fixture/'build').mkdir();shutil.copyfile(original/'build/stock_output_gate.json',fixture/'build/stock_output_gate.json')
        save(fixture/'checks/prearm_fixed_dependencies.json',dict(passed=True,start_gate_source_sha256=sha(gate.__file__)))
        complete=gate.check('F0L',rehearsal=True)
        dependency_errors=[r for r in complete['reasons']if any(s in r for s in('stock controller baseline','passive stock output','prearm dependency'))]
        assert not dependency_errors
        save(fixture/'checks/prearm_fixed_dependencies.json',dict(passed=False,start_gate_source_sha256=sha(gate.__file__)))
        assert 'prearm dependency fixture missing or stale'in gate.check('F0L',rehearsal=True)['reasons']
        save(fixture/'P0/line_stop.json',dict(stopped=True,fixture_only=True))
        blocked=gate.check('EtP',rehearsal=False)
        assert not blocked['allowed']and 'Round28 deployment line stopped after repeated freshness failures'in blocked['reasons']
        assert not any('not authorized in Round26'in r for r in blocked['reasons'])
        save(fixture/'contact_stop.json',dict(fixture_only=True))
        assert 'Contact: every further launch forbidden'in gate.check('F0L',rehearsal=True)['reasons']
    finally:gate.OUT=original
    lib=json.loads((OUT/'build/stock_output_gate.json').read_text())
    save(OUT/'checks/prearm_fixed_dependencies.json',dict(passed=True,start_gate_source_sha256=sha(gate.__file__),
        missing_receipt_rejected_before_Gazebo=True,missing_passive_audit_rejected_before_Gazebo=True,
        complete_original_receipts_accepted=True,scope='Dependency predicates only; full current gate must separately pass DA/CB/RH/disk and retained stop checks.',
        failed_fixture_rejected=True,EtP_formal_authorized_but_gated=True,deployment_line_stop_blocks=True,contact_blocks_all=True,
        baseline_SHA256=sha(OUT/'controller/baseline.json'),
        passive_output_gate_SHA256=sha(OUT/'build/stock_output_gate.json'),passive_library_SHA256=sha(lib['file']),fixture_directory=str(fixture)))
    print('Prearm dependency and EtP scope fixtures PASS',flush=True)

if __name__=='__main__':run()
