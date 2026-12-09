"""FD-resolved relative paths and resumed/openat2 calls must stay auditable."""
from round26_common import *
from open_dependencies import collect

def run():
    d=TMP/'checks'/('open_files_'+str(time.time_ns()));d.mkdir(parents=True)
    source=d/'input.bin';source.write_bytes(b'preserved input')
    f=d/'folder';t=f/'file_opens';t.mkdir(parents=True);save(f/'prepared.json',dict(folder=str(d/'private')))
    (t/'trace.101').write_text(
        '1.0 openat(AT_FDCWD<'+str(d)+'>, "input.bin", O_RDONLY) = 3<'+str(source)+'>\n'
        '1.1 openat2(AT_FDCWD<'+str(d)+'>, "input.bin", {flags=O_RDONLY, resolve=0}, 24) = 4<'+str(source)+'>\n'
        '1.2 openat(AT_FDCWD<'+str(d)+'>, "input.bin", O_RDONLY <unfinished ...>\n'
        '1.3 <... openat resumed>) = 5<'+str(source)+'>\n'
        '1.4 openat(AT_FDCWD<'+str(d)+'>, "absent", O_RDONLY) = -1 ENOENT (No such file or directory)\n'
        '1.5 openat(AT_FDCWD<'+str(d)+'>, "/proc/self/mem", O_RDONLY) = 6</proc/self/mem>\n'
        '1.6 syscall_0x1b5(0xffffff9c, 0x1234, 0x2345, 0x18) = 7<'+str(source)+'>\n'
        '1.7 execve("'+str(source)+'", ["input.bin"], 0x1234) = 0\n')
    r=collect(f);assert not r['unresolved_successes']and not r['missing_static_inputs']
    opened=json.loads((f/'opened_files.json').read_text());assert len(opened['rows'])==2 and opened['failed_search_opens']==1
    assert next(r for r in opened['rows']if r['file']==str(source))['sha256']==sha(source)
    assert next(r for r in opened['rows']if r['file']==str(source))['executed']
    assert next(r for r in opened['rows']if r['role']=='virtual_or_device')['sha256']is None
    save(OUT/'checks/open_dependencies.json',dict(passed=True,source_sha256=sha(Path(__file__)),parser_sha256=sha(Path(__file__).with_name('open_dependencies.py')),fixture=str(d)))
    print('Actual-open dependency parser fixtures PASS',flush=True)

if __name__=='__main__':run()
