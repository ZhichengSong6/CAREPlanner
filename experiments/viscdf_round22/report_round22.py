"""Export the complete14-section experiment report and all scientific tables."""
import csv
import hashlib
import html
import json
from pathlib import Path
import subprocess
from common import ROOT,WORKTREE,OUT,STUDY,SWITCHES,sha,save


def read(path):return json.loads(Path(path).read_text())
def csvrows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def digest_object(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def esc(v):
    if v is None:return '未测 / 不适用'
    if isinstance(v,float):return format(v,'.8g')
    return html.escape(str(v))
def table(rows,columns=None):
    if not rows:return '<p>无有效测量记录。</p>'
    columns=columns or list(rows[0])
    return '<div class="wide"><table><thead><tr>'+''.join('<th>'+esc(c)+'</th>' for c in columns)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+esc(r.get(c))+'</td>' for c in columns)+'</tr>' for r in rows)+'</tbody></table></div>'
def text(value):return '<p>'+esc(value)+'</p>'
def details(name,body):return '<details><summary>'+esc(name)+'</summary>'+body+'</details>'


def run():
    tags=['c632f0002e1retry2','c632f0005e1retry1','c632f0006e1','c632f0010e1','c632f0007d1retry1','c632f0015n1']
    windows=[read(OUT/'windows'/t/'result.json') for t in tags]
    raw=[read(OUT/'windows'/t/'minimum_raw_manifest.json') for t in tags]
    fresh=[read(OUT/'windows'/t/'fresh_F0_tracking_error.json') for t in tags]
    native={stack:read(OUT/'c'/('native_'+stack+'.json')) for stack in ('F0','Fplus')}
    fingerprints={stack:dict(manifest_sha256=sha(OUT/'c'/('native_'+stack+'.json')),
        build_fingerprint=digest_object(dict(binaries={k:v['sha256'] for k,v in manifest['binaries'].items()},sources=manifest['changed_sources']))) for stack,manifest in native.items()}
    actual=[read(OUT/'windows'/t/'live_attestation.json') for t in tags]
    canonical=lambda d:{k:v['sha256'] for k,v in d['nodes'].items()}
    bf=all(canonical(d)==canonical(actual[0]) and d['scientific_flags']==actual[0]['scientific_flags'] for d in actual)
    fingerprints['F0']['attested_active_nodes_fingerprint']=digest_object(dict(nodes=canonical(actual[0]),switches=actual[0]['scientific_flags']))
    starts=[json.loads(l) for l in (OUT/'windows/starts.jsonl').read_text().splitlines()]
    exposures=[dict(tag=e['tag'],index=e['index'],armed=(OUT/'windows'/e['tag']/'prearm_complete.json').exists(),
        gazebo_started=(OUT/'windows'/e['tag']/'physics.bin').exists(),valid=(OUT/'windows'/e['tag']/'result.json').exists(),
        attempted_wall_ns=e['wall_ns'],start_project_upper_bytes=e['disk']['project_upper_bytes']) for e in starts]
    diskrows=[json.loads(l) for l in (OUT/'disk/every_2s.jsonl').read_text().splitlines()]
    gaps=[dict(start_wall_ns=a['wall_ns'],end_wall_ns=b['wall_ns'],seconds=(b['wall_ns']-a['wall_ns'])/1e9) for a,b in zip(diskrows[:-1],diskrows[1:]) if b['wall_ns']-a['wall_ns']>10e9]
    clean=read(OUT/'disk/deletion_result.json');disk=dict(before_cleanup_GB=clean['project_bytes_before']/1e9,
        before_first_Gazebo_GB=read(OUT/'disk/first_gazebo_gate.json')['project_bytes']/1e9,
        peak_observed_upper_GB=read(OUT/'disk/peak.json')['peak_upper_bytes']/1e9,
        end_GB=diskrows[-1]['project_upper_bytes']/1e9,sampling_gaps_over10s=gaps,
        sampling_continuity_passed=False,first_Gazebo_scope='B3 calibration; first task exposure is separately retained in the starts ledger',
        all_observed_samples_below100GB=all(r['project_upper_bytes']<=100e9 for r in diskrows))
    b3=read(OUT/'B3/qualification.json');s3=read(OUT/'S3/actual_frozen_flags/assessment.json');s4=read(OUT/'S4/selftest_final/assessment.json')
    tableB3=read(OUT/'B3/brake_table_B3.json');comparison=read(OUT/'B3/r_comparison.json')
    a1={name:dict(dataset=read(OUT/'A1'/name/'dataset.json'),metrics=csvrows(OUT/'A1'/name/'metrics.csv'),
        value_bins=csvrows(OUT/'A1'/name/'value_bins.csv'),error_sources=csvrows(OUT/'A1'/name/'error_sources.csv')) for name in ('D1','D2')}
    acceptance=[
      dict(编号='A1',状态='未通过',关键数字='D1 22,800；D2 250,000；D2联合头漏判other34.1606%',备注='离线全表完成；正式D3/D4未测'),
      dict(编号='B3',状态='未通过',关键数字='数值独立308/308、近零56/56、回溯2070/2070',备注='实际F0使用stock控制器；台架为expiring，绑定资格撤销'),
      dict(编号='S1',状态='台架通过/装配未验',关键数字='内部穿越、上沿速度档、刹车保持尾段均检出',备注='代码brake_safety_b3.hpp audit；F+未发任务'),
      dict(编号='S2',状态='数值台架通过',关键数字='728停止预测覆盖；危险注入728/728；边界0/1000误触发',备注='依赖未合格B3；不等于实际F0资格'),
      dict(编号='S3',状态='台架通过/装配未验',关键数字='1000注入；原轨迹0；边界1000、平滑334、排队333',备注='真实生产输出方法+fake硬件；首次F+发车前发现控制器未加载'),
      dict(编号='S4',状态='自检通过/计时有限制',关键数字='故障自检7ms；每窗物理检查滞后最大见逐窗表',备注='F0原生负面无发出时间戳；不能证明发布到接收期间为零'),
      dict(编号='开关重放',状态='部分完成',关键数字='限速器22862、提交241、签发identity536、模型22800；差异0',备注='248817额外core比较是未加载的expiring核心；完整F0决策重放未完成'),
      dict(编号='窗口安全',状态='实测通过/续行证明有限',关键数字='F0 6窗d_min>=5mm，接触0；原生负面0、观察到续行0',备注='F0缺原生全级发出时间；不将接收日志当作全链路证明'),
      dict(编号='窗口目标',状态='未测',关键数字='F0 6/6；F+无有效窗口',备注='无F+/F0用时比'),
      dict(编号='未到达归因',状态='不适用',关键数字='有效F0未到达0窗',备注='发车前失败单列；不填成其他类'),
      dict(编号='PGb',状态='未通过',关键数字='各alpha的B3r0均无路径；PG_star=null',备注='B3资格不足，仅保留有限PRM诊断；未做逐连杆缩减'),
      dict(编号='S6',状态='通过',关键数字='6/6窗，22格；每窗120001个前后姿态',备注='9例外格+13包络格复核'),
      dict(编号='DK',状态='未通过',关键数字='初次Gazebo<=76GB；观察峰值<100GB',备注='1576.305s监测缺口，另有>10s采样间隔；不能声称连续2s合格'),
      dict(编号='DR / BF',状态='DR未通过；F0已核对BF项一致',关键数字='完整浮点地图保留；6窗已核对活动节点一致='+str(bf),备注='BF限活动节点和源清单，F+无有效组；冻结VBC/GCDF缺逐签发来源身份，不作最近时刻替代')]
    windowtable=[]
    for w in windows:
        windowtable.append({'窗口':w['tag'],'任务':w['case']+'/'+w['scene'],'栈':w['stack'],
          '是否到达 / 到达时间':'是 / '+format(w['arrival_sim_s'],'.2f')+'s','最终距离(cm)':w['final_distance_cm'],
          '近静止(s)':w['near_static_s'],'最长停滞(s)':w['longest_stagnation_before_success_s'],'限速秒数':w['braking_layer_limited_s'],
          '制动第1–7类':'/'.join(str(w['brake_categories'][str(i)]) for i in range(1,8)),
          'd_min(mm) / 穿入上界(mm)':format(w['d_min_m']*1000,'.6f')+' / '+format(w['penetration_upper_mm'],'.6f'),
          '接触':w['moving_contact_frames'],'续行(已记录)':w['original_continuations'],'观察次数':w['observation_count'],
          '命中次数':w['observation_hits'],'先验依赖格数':w['prior_dependency_cells']})
    with (OUT/'window_results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(windowtable[0]));writer.writeheader();writer.writerows(windowtable)
    with (OUT/'B3/r_comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparison['rows'][0]));writer.writeheader();writer.writerows(comparison['rows'])
    sections=[]
    def section(title,body):sections.append('<section><h2>'+esc(title)+'</h2>'+body+'</section>')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip()
    section('0. 版本、配置、磁盘',text('结论：B3实际控制器绑定未通过，按计划2.5只跑F0组。F0六任务均到达；F+没有有效任务窗口；本轮不放行任何组件。')+
        text('F+分支 research/viscdf-fplus-round22；F0源码导入提交9331b24；安全层提交a8d2ab2；最终开发提交'+head)+
        table([dict(栈=k,**v) for k,v in fingerprints.items()])+text('F0六个新科学开关全关；外部全局停止监督启用，S2关闭。F+六开关设计默认全关；1次发车前失败曝光曾启用，但未获得任务权限。')+
        table([dict(开关=n,默认=False,F0实际=False) for n in SWITCHES])+text('B3 SHA256 '+sha(OUT/'B3/brake_table_B3.json'))+
        text('共同配置：G1近裁剪0.02m/守卫开、gazebo_square无回波、25mm采样、地面先验关、22格掩码、诊断开、60s仿真时钟、种子2026112620、冻结加速度[3,3,4,4,6,6,6]。各起点实测为零姿态，原生先验均1227格。')+
        table([dict(清理前GB=disk['before_cleanup_GB'],初次Gazebo前GB=disk['before_first_Gazebo_GB'],观察峰值GB=disk['peak_observed_upper_GB'],结束GB=disk['end_GB'])])+
        text('初次Gazebo指本轮标定；首次任务曝光的占用另见启动清单。DK采样连续性不合格。')+table([dict(窗口=r['tag'],最小原始集GB=r['logical_bytes']/1e9) for r in raw]))
    section('1. 验收总表',table(acceptance))
    body=text('R1及旧模型权重均未改变、未重训。O1=50°/66°、0.2–0.7m无遮挡；O2=实际55°/72.00617°、0.02–0.75m+33精确视觉网格；O3再计地面。D2点来自声明VisCDF范围39×39×24格心，区别于原生在线38×38×23地图。')
    body+=text('部署CPU核对：ncdf_l4c Python3.10.20/PyTorch2.11.0+cpu，MKL、2线程。272800对模型输出、6000次完整梯度搜索路径/最终候选均与原记录逐位一致。早先CUDA构建CPU路径基准保留在pre_deployment_cpu；下列耗时为部署构建重测。')
    for name,d in a1.items():
        overall=[r for r in d['metrics'] if r['group']=='all']
        body+=details(name+'：规模与全部9头/旧模型总头指标',text(str(d['dataset']))+table(overall))
        body+=details(name+'：全部分组统计（总头与8个传感器头，O1/O2/O3）',table(d['metrics']))
        body+=details(name+'：输出值分箱与实际可见比例',table(d['value_bins']))
        body+=details(name+'：全部错误来源排名',table(d['error_sources']))
    body+=details('梯度测试：K=30，最多18次实际移动；2000联合头+每头250，另旧模型2000',table(read(OUT/'A1/gradient_summary.json')['rows'])+table(read(OUT/'A1/old_gradient_summary.json')['rows']))
    latency=read(OUT/'A1/latency.json');speed=[dict(model=m,batch=b,**v) for m,cohorts in latency['measurements'].items() for b,v in cohorts.items()]
    local=read(OUT/'A1/local_r1_direction_latency.json')
    body+=details('CPU2线程/MKL单次及64/256/1024批量：p50/p99，所有头',table(speed))
    body+=details('local_r1_direction及分段耗时',table([{k:v for k,v in r.items() if k!='stages'} for r in local['measurements']])+''.join(text('点数'+str(r['active_points']))+table([dict(stage=k,**v) for k,v in r['stages'].items()]) for r in local['measurements']))
    body+=text('local_r1_direction为原归档方法离线计时，不是F+在线总开销，不能与611在线346ms直接作加速比。D2联合头O3漏判中：FOV口径other34.1606%、学习31.1073%、远距22.7114%；other超过10%，A1验收失败。D3/D4正式数据未测。')
    section('2. VisCDF 考试',body)
    erows=[dict(link=l,e_m=t['e_m'][0],B3_r0_m=t['r_m'][0],fresh_F0_issued_upper_max_m=max(x['rows'][l]['upper_max_m'] for x in fresh)) for l,t in tableB3['links'].items()]
    section('3. B3',text('数值台架：标定308；第一批验证308；修正一次后全新独立308（最高20%98）；近零新56；回溯2070均数值覆盖。随后实机进程映射发现：冻结XG/F0实际stock velocity_controllers，台架选用expiring，故撤销B3资格。原始数据、旧资格和撤销依据均保留；资格脚本现要求实际F0绑定证据，不能仅凭数值重新放行。')+
        text('e=新台架全部同材料跟踪误差上界×1.2，按档单调包络，缺档用全局上界；r=h+e+s，e只计一次，s不含2e。k=1，I1年龄/反应守卫0.078s，完整关节盒上界；唯一修正扩大实测速度盒以包住小幅ODE超调。六个实际F0窗又补测了最新已发参考这一来源的e，均被现有e包住，但它不覆盖全部来源/独立停止验证，不能恢复资格。')+
        table(erows)+details('7连杆×6速度，与B0、B2并列（mm）',table(comparison['rows'])))
    replay=read(OUT/'switch_off/output_boundaries.json')
    section('4. F+',text('S1：brake_safety_b3.hpp::audit遍历全部节点和区间，包含输入的刹车/保持尾；trajectoryCurvatures复用F0曲线，区间导数上界选档，连续材料证明；trajectory_vbc_selector_temporal_cluster_node.cpp保留原观察义务反馈，避免上游拒绝导致VisCDF无目标。GCDF原逻辑未改。')+
        text('S2：与B3共用brake_bound_b3.hpp上界；缺失/陈旧状态锁存并刹车。S3：shared_stop_latch.hpp/.py互斥保护“检查+输出”；MPC、tracker、limiter、原生控制器、continuity输出链有门控。发车前发现仅复制控制器库没有选择其插件，已在独立S3开关下补齐选择；该修复没有获得新在线资格。')+
        text('用户指定的 CARE_VISCDF_ONLY_VIEW_SEARCH 独立取消解析视场/LOS过滤；32次tripwire测试光学调用0。CARE_VISCDF_AUDIT_LOG只记查询/选定姿态；offline online_viscdf_audit.py负责O2/O3/O4和1.8s真实传感器FREE写入复核，bootstrap不算命中，截断观察记未知。')+
        table([dict(项目='S2实停/危险注入',结果='728/728；预测下界<=实际；危险全部触发'),dict(项目='S2边界',结果='0/1000误触发'),dict(项目='S3',结果='1000次真实生产输出方法注入，原轨迹0'),dict(项目='S4',结果='故意多发一条原指令，7ms仿真内全局拦下，拒绝下一启动，错误构建已删除')])+
        details('S3判定→锁存、锁存→首条刹车时间（微秒）',table([dict(阶段='判定到锁存',**s3['decision_to_latch'])]+[dict(阶段=k,**v) for k,v in s3['latch_to_first_brake'].items()]))+
        text('关闭重放是组成边界复核：原规划器复用冻结二进制，VBC原始判断体token一致；限速器22862、提交241、签发identity536、模型22800差异0。248817个expiring核心比较不是实际F0的stock控制器，完整端到端决策级重放未完成，不能按3.5验收。'))
    section('5. 逐窗结果表',table(windowtable)+text('近静止按全60s、max|dq|<=0.01rad/s积分，包含到达后的保持；最长停滞只计到达前。限速秒数只指B3层，F0未启用故为0。观察次数是实际原生guidance在到达前drive_enabled=1的去重目标token；F0缺完整选定预测/刷新点集记录，命中次数不推断。先验依赖按实测20mm材料邻域、原生浮点传感器confidence<=.5且bootstrap-FREE统计，非猜测签发请求。')+details('每窗完整结果与额外定义',text(json.dumps(windows,ensure_ascii=False,indent=2))))
    section('6. F+ 与 F0 逐任务对比',table([dict(任务=w['case'],F0到达=True,F0时间_s=w['arrival_sim_s'],Fplus到达='未执行',Fplus时间_s=None,用时比=None) for w in windows])+text('case014 F0沿用XG1–3的3/3、13.3–15.3s，不重跑。F+目标均未测，不报告2倍用时结论。'))
    online=read(OUT/'A1/online_status.json')
    section('7. VisCDF 在线',text('正式F+ D3、D4均未测。发车前失败曝光的模型预热查询单独离线复核，不计成任务数据；没有选定观察姿态或到达记录。')+text(json.dumps(online,ensure_ascii=False))+details('F0原生生成耗时与观察记录局限',table([dict(任务=w['case'],已服务目标数=w['observation_count'],原生生成记录=w['VisCDF_native_generation_calls'],生成p50_ms=w['VisCDF_generation_p50_ms'],生成p99_ms=w['VisCDF_generation_p99_ms'],完整查询数='缺失',O4命中='未测') for w in windows])))
    section('8. 未到达归因',text('有效F0六窗全部到达，无未到达主因表。2次Gazebo发车前失败曝光、其他未启动准备失败单列，不填成“其他”失败窗。F+未执行源于B3资格门槛，不能归因为VisCDF失准、观察点走不到或限速。')+table(exposures))
    pgb=read(OUT/'PGb/result.json');radii=read(OUT/'PGb/radii_comparison.json') if (OUT/'PGb/radii_comparison.json').exists() else {}
    trials=read(OUT/'PGb/trials.json');attrib=read(OUT/'PGb/failure_link_attribution.json')
    section('9. PGb',text('B3资格失效后，此前PGb仅保留为诊断。有限修正反向边PRM在所有alpha的B3r0下均未找到路径；PG_star=null，不是不可达证明。没有同时通过h与r0的起点，未进行逐连杆缩减；无F+014可做依赖覆盖。')+
        table([dict(alpha=r['name'],格数=r['cells'],h到达=r['modes']['h']['arrived'],r0到达=r['modes']['r0']['arrived']) for r in trials])+
        details('逐连杆半径：291、1227、alpha、旧765/798对照',text(json.dumps(radii,ensure_ascii=False,indent=2)))+
        table([dict(连杆=r['link'],目标位姿阻挡格=r['blocking_cells'],低于h格=r['below_h_cells']) for r in attrib['rows'][0]['links']])+
        text('目标位姿的这些格均非已占据格，主要为wrist3的65、wrist1的41、wrist2的39格。最近已连接节点和最后串行观察点本身均满足局部r0；失败在连接到目标，不能宣称单一连杆全局不可行。'))
    section('10. 制动与执行负面（简），老化（简）',text('F0没有启用B3预测制动器，七类计数均0；另核验每窗归档tracker日志，跟踪安全制动事件0；执行审核负面均0。完整原生记录保留。老化参数沿用冻结版，没有重设、关闭或延长；到达后因老化产生的观察目标不计到达前去观察次数。'))
    s6=[read(OUT/'windows'/t/'S6.json') for t in tags]
    section('11. S6',table([dict(窗口=t,通过=d['passed'],检查姿态=d['samples'],例外格=d['exceptions'],其他13格最小间隙_mm=1000*d['other_13_min_gap_m'],违规数=len(d['violations'])) for t,d in zip(tags,s6)]))
    deleted=[read(OUT/'disk/deletion_result.json'),read(OUT/'disk/deletion_result_1796317879748729875.json')]
    section('12. 数据保留与删除清单',text('按用户第7节授权删除612旧窗口原始集56个物理文件（两批48+8，逻辑12.775GB，硬链接导致实际释放不同）；逐文件路径、SHA、大小均在disk/deletion_result*.json。D1的3800姿态库及标签、旧停止标记、XG原ZIP全部保留。')+
        text('XG关闭重放提取的3个重复bag已删除，源ZIP及逐决定结果保留。新F0窗只删除与native_original.zip逐字节一致的未压缩bag副本；浮点地图换为逐帧SHA验证的无损XOR/zlib容器，所有原始数值帧保留。标定原始数据仍保留，便于追查绑定错误。')+
        table([dict(窗口=r['tag'],最小原始集字节=r['logical_bytes'],保留='native ZIP、1ms物理、完整浮点地图、时钟/身份/锁存记录') for r in raw])+
        details('全部删除项目（原612窗口）',table([dict(清单=str(OUT/'disk'/('deletion_result.json' if n==0 else 'deletion_result_1796317879748729875.json')),逻辑字节=d['total_logical_bytes'],删除数=len(d['deleted']),保护哈希未变=d['protected_hashes_unchanged']) for n,d in enumerate(deleted)])))
    section('13. 判定、偏离、未做项，命中第8节哪一条',text('命中“B3没通过：先修B3，F+不上线”。未放行组件。我的控制器绑定错误导致此前数值合格不能满足实际F0资格，已撤销并加固资格脚本；真实F0补测e仅是一个来源，不能替代独立停止试验。')+
        text('未做/未通过：有效F+9窗、正式D3/D4、完整F0关闭重放、完整签发来源快照一一对应、合格PG_star和覆盖；A1 other<=10%失败；DK连续2s失败。S3执行链选择修复仍缺实际F+装配验收。6个F0有效窗+2个发车前Gazebo失败，共8次启动；另2次前置/捕获准备无Gazebo，不算任务窗。')+
        text('所有基准科学代码、模型和加速度未为追求到达率调参；不恢复0.5或B1/B2，不把旧765/798格方案作主线结论。'))
    section('14. 你的解读',text('冻结版在诊断1227格先验下能完成六个开发任务，为下一轮提供了对照；这不证明更小的正式开机先验足够，也不证明F+有效。VisCDF联合头掩盖了部分传感器头的低精确率，范围/FOV口径差异和自身遮挡均有实测依据，应按头、按误差原因准备改进建议，本轮不重训。')+
        text('下一步首先闭合实际运行控制器、e来源、B3数值台架和停止锁存的身份链，再重新做允许的新轮次独立验证。当前B3r0较大，PGb诊断提示活性风险，但没有F+在线数据，不能先把失败归罪于模型或刹车层；也不能为得到路径直接缩小安全表。'))
    payload=dict(final_commit=head,branch='research/viscdf-fplus-round22',builds=fingerprints,disk=disk,acceptance=acceptance,
        windows=windows,window_table=windowtable,raw_manifests=raw,exposures=exposures,A1=a1,
        B3=b3,B3_r_comparison=comparison,S3=s3,S4=s4,formal_D3_D4=online,PGb=pgb,PGb_trials=trials,
        fresh_F0_tracking_errors=fresh,F0_build_fingerprints_equal=bf,no_component_release=True,next_direction='B3_not_qualified')
    save(OUT/'report_round22.json',payload)
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>第二十二轮完整回报</title><style>body{font:15px/1.6 system-ui;margin:24px;color:#18202a;max-width:1500px}h2{margin-top:36px}table{border-collapse:collapse;font-size:13px}td,th{padding:6px;border:1px solid #ccd3db;vertical-align:top}th{background:#eef2f6;position:sticky;top:0}.wide{overflow:auto;max-height:650px}details{margin:14px 0}summary{cursor:pointer;font-weight:bold}p{white-space:pre-wrap;overflow-wrap:anywhere}section{border-bottom:1px solid #ddd;padding-bottom:16px}</style><h1>第二十二轮完整回报</h1>'+''.join(sections)+'</html>'
    (OUT/'report_round22.html').write_text(document)
    save(OUT/'acceptance.json',dict(rows=acceptance,complete_experiment_protocol_passed=False,no_component_release=True))
    print('Report exported',OUT/'report_round22.html','valid F0',len(windows),'Gazebo starts',sum(e['gazebo_started'] for e in exposures),flush=True)


if __name__=='__main__':run()
