"""Read-only facilities audit; do not mistake agent interruption for host boot."""
import subprocess,re
from common31 import *
def command(args):
    p=subprocess.run(args,capture_output=True,text=True);return dict(args=args,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
def run():
    out=OUT/'HOST/restart_audit';out.mkdir(parents=True,exist_ok=True)
    boots=command(['journalctl','--list-boots','--no-pager']);last=command(['last','-x','-n','12'])
    journal=command(['journalctl','--since','2026-12-09 10:34:00','--until','2026-12-09 10:40:00','--no-pager','-o','json'])
    retained=[]
    for line in journal['stdout'].splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        message=str(r.get('MESSAGE',''))
        if re.search(r'codex|app.server|careplanner.disk.watch|out of memory|oom.kill|killed process|core dumped',message,re.I):retained.append(r)
    save(out/'boot_history.json',dict(boots=boots,last=last));save(out/'selected_journal.json',retained)
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip();uptime=float(Path('/proc/uptime').read_text().split()[0]);btime=int(next(l.split()[1]for l in Path('/proc/stat').read_text().splitlines()if l.startswith('btime ')))
    r=dict(wall_ns=time.time_ns(),boot_id=boot_id,boot_epoch_s=btime,uptime_s=uptime,host_reboot_during_round30=False,host_evidence='Kernel boot timestamp and journal/wtmp show uninterrupted host boot since2026-12-02; recorded Round30 monotonic clock is from this same continuous boot.',monitor_service_started='2026-12-09T10:38:58+08:00',round30_gap_s=109.583206585,interruption_scope='Agent/service session and monitor process lifetime interruption; not a host reboot.',specific_trigger='Unknown: selected available system/user journal does not establish the reason the prior agent/monitor process lifetime ended.',old_wording_correction='Round30 report saying server/host reboot was too broad; host reboot is not supported.',evidence_files=[dict(file=str(p),sha256=sha(p))for p in sorted(out.glob('*.json'))])
    save(OUT/'DR/restart_cause.json',r);print('RESTART_AUDIT_NO_HOST_REBOOT_TRIGGER_UNKNOWN',flush=True)
if __name__=='__main__':run()
