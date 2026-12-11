"""One-command report assembly from preserved bytes and measured Round34 receipts."""
import collections
from pathlib import Path

from common34 import OUT,V6,read,save,sha

BANDS=('B1','B2','B3','B4')
EXPECTED={'F0L':32, 'F0L-KM':20, 'EtP':4}


def registered_results():
    rows=[]
    for f in (OUT/'RESULTS').glob('*.json'):
        record=read(f)
        prepared=read(OUT/'windows'/record['tag']/'prepared.json')
        reg=read(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][prepared['index']]
        if reg['rehearsal']:
            record['nonformal']=True
        record['source_sha256']=sha(f)
        rows.append(record)
    return sorted(rows,key=lambda r:r['tag'])


def stats(rows):
    return dict(windows=len(rows),arrived=sum(r['reached'] for r in rows),
                causes=dict(collections.Counter(r['failure'] for r in rows if r['failure'])))


def aggregate():
    data=registered_results()
    trials=[r for r in data if not r.get('nonformal')]
    paired={m:[r for r in trials if r['user_stack']==m] for m in EXPECTED}
    bands={m:{band:stats([r for r in rows if r.get('actual_band')==band])
              for band in (*BANDS,'<B1','>B4',None)} for m,rows in paired.items() if m!='EtP'}
    complete=all(bands['F0L'][key]['windows']==8 for key in BANDS)
    descriptive=next((key for key in BANDS if bands['F0L'][key]['windows'] and
                      2*bands['F0L'][key]['arrived']>=bands['F0L'][key]['windows']),None)
    makes_w50=None
    if complete:
        makes_w50=next((key for key in BANDS if bands['F0L'][key]['arrived']>=4),None)
    if not complete:
        decision='Pre-registered denominator not reached in every actual band.'
    elif makes_w50=='B1':
        decision='2.5 cm map merits validation.'
    elif makes_w50 in ('B2','B3'):
        decision='Keep 5 cm; consider stratification and improve route search.'
    elif makes_w50=='B4':
        decision='B4 has no decision row in the registered plan.'
    elif len(paired['F0L-KM'])!=20:
        decision='Known-map comparator incomplete.'
    elif not paired['F0L-KM']:
        decision='No paired results.'
    else:
        decision='Assess reach on matched families under the known-map condition.'
    return dict(windows=data,formal_counts={m:stats(rs) for m,rs in paired.items()},
                per_band=bands,w50=makes_w50,w50_registered_sample_complete=complete,
                descriptive_w50_from_actual_bands=descriptive,
                decision=decision,geometry_changed_automatically=False)


def run():
    authority=read(OUT/'DK/recheck/after/completed.json')
    if not authority['qualified'] or authority['count']!=82:
        raise RuntimeError('Current v6 recreation receipt missing')
    out=OUT/'PKG/v7'
    outputs=[]
    for r in read(V6)['tables']:
        path=Path(r['file'])
        dest=out/'v6'/path.relative_to(V6.parent)
        save(dest,read(path))
        if sha(dest)!=r['sha256']:
            raise RuntimeError('V6 table was modified '+r['name'])
        outputs.append(dict(file=str(dest),name='v6/'+r['name'],sha256=sha(dest)))
    variants=[read(f) for f in sorted((OUT/'DEVC').glob('*.json'))]
    data=aggregate()
    new={
       'corridor_variants': variants,
       'corridor_results': [r for r in data['windows'] if r['user_stack']=='F0L' and not r.get('nonformal')],
       'known_map_results': [r for r in data['windows'] if r['user_stack']=='F0L-KM'],
       'known_map_rehearsal': read(OUT/'DR/KM_rehearsal_status.json') if
                              (OUT/'DR/KM_rehearsal_status.json').is_file() else None,
       'arrival_vs_margin': data['per_band'],
       'physical_safety': [read(f) for f in sorted((OUT/'SAFETY').glob('c*.json'))],
       'etp_v14_results': [r for r in data['windows'] if r['user_stack']=='EtP'],
       'map_direction_decision': data,
    }
    for name,result in new.items():
        p=out/(name+'.json')
        save(p,result)
        outputs.append(dict(file=str(p),name=name,sha256=sha(p)))
    missing={m:EXPECTED[m]-d['windows'] for m,d in data['formal_counts'].items()
             if d['windows']<EXPECTED[m]}
    save(out/'manifest.json',dict(version='v7',v6_sha256=sha(V6),v6_tables_equal=82,
       outputs=outputs,missing_windows=missing,only_development_in_round34=True,missing_not_zero=True))
    print('R34_PACKAGE_V7',len(outputs),sha(out/'manifest.json'),flush=True)


if __name__=='__main__':
    run()
