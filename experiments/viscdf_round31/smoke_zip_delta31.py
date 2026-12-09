"""Lossless delta of duplicate new-round no-arm upload ZIPs against their cores.

References reuse identical compressed byte ranges, never merely equal decoded
messages. Every original ZIP is reconstructed and SHA-verified before retiring
its loose duplicate. Code, deployments, protected inputs and core ZIPs stay put.
"""
import argparse,random,struct,tempfile,zipfile
from common31 import *

def span(path,info):
    with Path(path).open('rb')as f:
        f.seek(info.header_offset);header=f.read(30)
        assert header[:4]==b'PK\x03\x04'
        n,x=struct.unpack_from('<HH',header,26)
        offset=info.header_offset+30+n+x;f.seek(offset)
        return offset,f.read(info.compress_size)

def restore(delta,destination=None):
    digest=hashlib.sha256();total=0
    with zipfile.ZipFile(delta)as z:
        meta=json.loads(z.read('manifest.json'));core=Path(meta['core'])
        assert sha(core)==meta['core_sha256']
        with core.open('rb')as base:
            for part in meta['segments']:
                if part['kind']=='core_range':
                    base.seek(part['offset']);data=base.read(part['bytes'])
                else:data=z.read(part['member'])
                assert len(data)==part['bytes']and hashlib.sha256(data).hexdigest()==part['sha256']
                digest.update(data);total+=len(data)
                if destination is not None:destination.write(data)
    assert total==meta['original_bytes']and digest.hexdigest()==meta['original_sha256']
    return meta

def candidates():
    from smoke_retention31 import protected
    keep=protected()
    for p in sorted((OUT/'smoke_retention').glob('c641*/completed.json')):
        tag=p.parent.name;core=p.parent/'core.zip'
        receipt=OUT/'windows'/tag/'smoke_result.json'
        r=json.loads(receipt.read_text())
        assert r['qualified']and r['benchmark_arm_count']==0 and r['planner_motion_commands']==0
        assert sha(core)==json.loads(p.read_text())['core_sha256']
        private=ROOT/'.runtime_tmp'/tag
        for original in(private/'baseline/fixed/runtime').glob('CAREPlanner_C5_RESULT_*.zip'):
            if original.absolute()in keep or original.is_symlink()or original.stat().st_nlink!=1:continue
            assert under(original,private)
            yield original,core,p.parent/'native_upload_delta.zip'

def pack(original,core,delta,apply=False,journal=True):
    assert not delta.exists();raw=original.read_bytes();matches=[]
    with zipfile.ZipFile(original)as source,zipfile.ZipFile(core)as target:
        for row in source.infolist():
            if row.compress_size<65536:continue
            offset,data=span(original,row)
            for other in target.infolist():
                if(row.CRC,row.file_size,row.compress_size,row.compress_type)!=(other.CRC,other.file_size,other.compress_size,other.compress_type):continue
                base_offset,base_data=span(core,other)
                if data==base_data:
                    matches.append(dict(start=offset,end=offset+len(data),core_offset=base_offset));break
    if not matches:return None
    meta=dict(original=str(original),original_sha256=hashlib.sha256(raw).hexdigest(),original_bytes=len(raw),core=str(core),core_sha256=sha(core),source_sha256=sha(__file__),segments=[],scope='Exact compressed-byte reuse only; complete original ZIP header/directory/data bytes reconstructable')
    literals={};cursor=0
    def literal(data):
        if not data:return
        name='literal_%06d.bin'%len(literals);literals[name]=data
        meta['segments'].append(dict(kind='literal',member=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    for item in sorted(matches,key=lambda r:r['start']):
        assert cursor<=item['start'];literal(raw[cursor:item['start']]);data=raw[item['start']:item['end']]
        meta['segments'].append(dict(kind='core_range',offset=item['core_offset'],bytes=len(data),sha256=hashlib.sha256(data).hexdigest()));cursor=item['end']
    literal(raw[cursor:])
    if not apply:return dict(original=str(original),original_bytes=len(raw),referenced_bytes=sum(r['end']-r['start']for r in matches))
    with zipfile.ZipFile(delta,'x',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        z.writestr('manifest.json',json.dumps(meta,sort_keys=True))
        for name,data in literals.items():z.writestr(name,data)
    # Test the real reconstruction writer, not just the metadata or CRC.
    with tempfile.TemporaryFile(dir=TMP)as target:
        restore(delta,target);target.seek(0)
        h=hashlib.sha256()
        while chunk:=target.read(4<<20):h.update(chunk)
        assert h.hexdigest()==meta['original_sha256']
    assert delta.stat().st_size<original.stat().st_size
    proof=dict(qualified=True,wall_ns=time.time_ns(),original=str(original),original_sha256=meta['original_sha256'],original_bytes=len(raw),delta=str(delta),delta_sha256=sha(delta),delta_bytes=delta.stat().st_size,core=str(core),core_sha256=sha(core),complete_original_reconstruction_SHA_verified=True,source_sha256=sha(__file__))
    save(delta.with_suffix('.verified.json'),proof)
    assert sha(original)==meta['original_sha256'];original.unlink()
    if journal:append(OUT/'DK/smoke_native_zip_retirement.jsonl',proof)
    return proof

def fixture():
    root=TMP/('zip_delta_fixture_'+str(time.time_ns()));root.mkdir(parents=True)
    core=root/'core.zip';original=root/'original.zip';delta=root/'delta.zip'
    payload=random.Random(31).getrandbits(131072*8).to_bytes(131072,'little')
    with zipfile.ZipFile(core,'x',zipfile.ZIP_DEFLATED,compresslevel=6)as z:z.writestr('retained/geometry.bag',payload)
    with zipfile.ZipFile(original,'x',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        z.writestr('run/geometry.bag',payload);z.writestr('unique.json',b'actual exact ZIP metadata')
    before=original.read_bytes();pack(original,core,delta,True,False);assert not original.exists()
    with tempfile.TemporaryFile(dir=root)as f:restore(delta,f);f.seek(0);assert f.read()==before
    core_bytes=core.read_bytes();core.write_bytes(core_bytes+b'changed')
    try:restore(delta)
    except AssertionError:pass
    else:raise AssertionError('Changed reference core accepted')
    core.write_bytes(core_bytes)
    second=root/'second.zip';second.write_bytes(before);old_sha=globals()['sha']
    try:
        globals()['sha']=lambda p:'0'*64 if Path(p)==second else old_sha(p)
        try:pack(second,core,root/'second_delta.zip',True,False)
        except AssertionError:pass
        else:raise AssertionError('Original changed before retirement accepted')
        assert second.read_bytes()==before
    finally:globals()['sha']=old_sha
    # Test only the rolling archival order, with launchers mocked and a private
    # output namespace. This does not generate any real deployment receipt.
    import p0_driver31 as driver
    previous={k:getattr(driver,k)for k in('OUT','command','prelaunch_dependencies','sha','close_rehearsal')};real_run=driver.subprocess.run;calls=[];dry=[]
    try:
        driver.OUT=root/'mock_driver';driver.command=lambda *a:calls.append(a)
        driver.prelaunch_dependencies=lambda:None;driver.sha=lambda p:'0'*64;driver.close_rehearsal=lambda a:None
        driver.subprocess.run=lambda *a,**kw:dry.append((a,kw))
        driver.validation(1234)
        expected=[]
        for i in range(16):expected.extend([('smoke29.py',i,'--attempt',1234),('smoke_retention31.py','--apply'),('smoke_zip_delta31.py','--apply'),('static29.py',)])
        assert calls[:64]==expected and len(dry)==2
        assert{str(r[1]['cwd'])for r in dry}=={str(ROOT),str(WORKTREE)}
    finally:
        for k,v in previous.items():setattr(driver,k,v)
        driver.subprocess.run=real_run
    return dict(exact_ZIP_reconstruction_tested=True,modified_core_rejected=True,original_changed_before_retirement_preserved=True,rolling16_archival_order_tested_with_mock_launchers=True,no_real_qualification_written=True)

def run(apply=False):
    scratch();rows=[]
    tested=fixture()if not apply else None
    for original,core,delta in candidates():
        if delta.exists():raise RuntimeError('Original and completed delta both exist; inspect before repeating retirement')
        r=pack(original,core,delta,apply)
        if r:rows.append(r)
    label='project'if os.getcwd()==str(ROOT)else'worktree'
    assert os.getcwd()in(str(ROOT),str(WORKTREE))
    save(OUT/'DK/smoke_zip_delta'/('apply_'+str(time.time_ns())+'.json'if apply else'check_'+label+'.json'),dict(qualified=True,cwd=os.getcwd(),source_sha256=sha(__file__),apply=apply,rows=rows,fixture=tested,wall_ns=time.time_ns()))
    print('SMOKE_NATIVE_ZIP_DELTA',len(rows),'apply',apply,'referenced_or_released_GB',sum(r.get('original_bytes',0)-r.get('delta_bytes',0)for r in rows)/1e9,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');p.add_argument('--restore');p.add_argument('--output');a=p.parse_args()
    if a.restore:
        assert a.output
        with Path(a.output).open('xb')as f:restore(Path(a.restore),f)
    else:run(a.apply)
