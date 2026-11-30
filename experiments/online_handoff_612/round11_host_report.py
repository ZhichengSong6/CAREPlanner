"""Write the matched 5×2 plant-load matrix, RGB evidence, exclusions, and round-eleven A handoff."""
import csv
import json
from pathlib import Path

from round11_host import sha
from round11_layer_probe import NAMES, REL, ROOT
from round11_timing_gate import gate


def read(p):
    return json.loads(p.read_bytes())


def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def build(root):
    g=gate(root,'c621a1hwi')
    out=root/REL
    loads=read(out/'load_layers.json')['rows']
    byname={Path(v['source']).name:v for v in loads}
    sequence=[]
    stages=('Gazebo与控制器','加八头ToF','加六个RGB','加真实射线转换和原生地图','加完整任务规划器')
    for i,name in enumerate(stages):
        for mode in ('hardware','software'):
            key='layer%d_%s'%(i,mode) if i<4 else ('layer4_hardware_isolated_c621a1hirgb' if mode=='hardware'
                                                       else 'layer4_software_isolated_c621a1sirgb')
            v=byname[key]
            sequence.append(dict(stage=i,label=name,renderer=v['renderer'],backend=mode,ros_s=v['sim_s'],
                 monotonic_wall_s=v['wall_s'],rtf=v['rtf'],before_rgb_subscribers=v['rgb_clients_before'],
                 after_rgb_subscribers=v['rgb_clients_after'],folder=v['source']))
    table(out/'matched_layers.csv',sequence)
    rgb=[]
    for label in ('layer4_hardware_isolated_c621a1hirgb','layer4_software_isolated_c621a1sirgb','layer4_hardware_isolated_c621a1hwi'):
        directory=out/'layers'/label
        for position in ('before','after'):
            s=read(directory/('ros_topics_'+position+'.json'))
            for head in NAMES[:6]:
                prefix='/'+head+'/rgb/'
                for topic in ('image_raw','camera_info'):
                    name=prefix+topic
                    active={k:v for k,v in s['subscribers'].items() if (k==name or k.startswith(name+'/')) and v}
                    rgb.append(dict(run=label,timing=position,ros_ns=s['ros_ns'],wall_ns=s['wall_ns'],
                               topic=name,publishers=','.join(s['publishers'].get(name,[])),
                               subscribers_and_transports=json.dumps(active,sort_keys=True),subscribers=sum(map(len,active.values()))))
    table(out/'rgb_subscribers.csv',rgb)
    if any(r['subscribers'] for r in rgb):
        raise ValueError('A production RGB topic or transport had a subscriber')
    excluded=[
       ('layer0_hardware_preflight_relative_path','进程启动前','早期私有路径未解析；没有物理窗口','layers/layer0_hardware_preflight_relative_path'),
       ('layer0_software first preflight','进程启动前','前一独占窗口遗留进程触发主机保护；清场后重采','layers/layer0_software'),
       ('hardware_rgb bootstrap','光学采集前','读到初始未就绪状态；随后改为等待原生 prior_ready=true','equivalence/preflight_hardware_rgb_bootstrap_not_yet_ready'),
       ('hardware_rgb first source join','光学采集前','证据捕获节点在原生仿真时钟参数建立前初始化','equivalence/preflight_hardware_rgb_no_exact_depth_join'),
       ('hardware_rgb clock diagnostic','光学采集前','发现捕获端错误使用墙时；其余八路实际消息均存在','equivalence/preflight_hardware_rgb_clock_source'),
       ('software_rgb duplicate-stamp diagnostic','光学主结果前','一份融合戳可对应多个不同SHA；原始记录保留，正确运行同时匹配原始及输出SHA','equivalence/diagnostic_software_rgb_same_stamp_multiple_raw'),
       ('c621a1fullsw','任务武装前','接收/实际舵机证据的联合准备检查超时；任务轨迹未发出','.runtime_tmp/c621a1fullsw'),
       ('c621a1fullsw2','任务武装前','延长准备时段后，原生零速接收计数仍未在同一检查轮满足；未发目标','.runtime_tmp/c621a1fullsw2'),
       ('c621a1hwo','Gazebo启动前','私有部署清单未包括新记录器启动脚本SHA，源码验签拒绝','.runtime_tmp/c621a1hwo'),
       ('c621a1hwo2','任务武装前','Gazebo和八头已就绪，原模型启动器拒绝继承部分CPU掩码','.runtime_tmp/c621a1hwo2')]
    table(out/'excluded_attempts.csv',[dict(tag=k,stage=s,reason=r,source=str((root if p.startswith('.runtime_tmp') else out)/p)) for k,s,r,p in excluded])
    execution=read(out/'native_audits.json')
    lines=['# 第十一轮 Gazebo 主机与时间计量','',
       '正式 NVIDIA 配置在 case014/height_clutter 达到实时因子 **%.4f**。原执行审核和任务成绩单独保留。'%g['measured_rtf'],'',
       '| 层 | NVIDIA 仿真秒 / 墙秒 / RTF | 软件仿真秒 / 墙秒 / RTF |','|---|---:|---:|']
    for i,stage in enumerate(stages):
        pair=sequence[2*i:2*i+2]
        lines.append('| %s | %s | %s |'%(stage,*['%.3f / %.3f / %.4f'%(r['ros_s'],r['monotonic_wall_s'],r['rtf']) for r in pair]))
    lines.extend(['','同一障碍世界、同一种子。每个组合各一窗。前四层逐次增加真实组件，第五层两端使用相同CPU分区、归档和六RGB配置。实际渲染器为 NVIDIA RTX 4080 和 Mesa llvmpipe。完整运行包含真实源时钟、变长轨迹、全部审核和真实目标。','',
       '## 速度与记录','',
       '原始RTX整栈与六RGB时为0.6728。该窗程序合计中位14.41核，主机合计17.19/20个逻辑核。独立 rostopic 记录器合计4.33核，压缩归档1.09核，GPU利用率中位8%。经过四个真实ROS订阅节点完整采集原61路CSV、取消在线压缩、增大无损归档缓冲后，关闭RGB的RTF为0.8703。分配单独的Gazebo物理核心并恢复两个原始模型入口完整CPU掩码后，关闭RGB达到0.9446，打开RGB为0.9399。每组只有一窗，RGB开关的约0.005差值只描述本次实测。','',
       'Gazebo 保留原生 /clock 发布者，实时服务实测 ODE 步长1ms、目标更新1000Hz。八台240×335 ToF均保留30Hz配置。六台800×600 RGB也保留30Hz默认配置，只在关闭开关时从私有URDF删除。目标观察节点接收原生/clock时记录本机 monotonic 与 Unix 时钟，以跨过60s截止的真实前后帧报告区间。c621a1hwi 的精确60s RTF区间为 [%.6f, %.6f]。该窗有开窗前完整CPU/GPU快照；独立高频CPU线程旁录的启动审批晚于窗口结束，同配置开RGB窗口另有运行中旁录。' % tuple(g['exact_60s_rtf_interval']),'',
       '原始负载下Gazebo热点线程有明显运行队列等待。采样的内核 schedstat 区分实际CPU与排队，剩余阻塞包含定时睡眠、锁和I/O。未获得逐物理步的Gazebo内部计时，不能把剩余时间拆到固定睡眠。物理单层本身达到0.999。','',
       '## 八头光学与几何','',
       '预登记20个固定实测姿态，各自8头各取一张同源深度。每张图按原生物理头戳连接到融合包，再以原始与valid转换payload SHA连接到唯一native地图写入。可比有效像素并集1,766,225，其中25个不一致，1mm内为99.9986%，所有有分母的单头姿态均高于99.9%。19,336个写格次和占据分类无差异。去除RGB前后硬件深度及写格完全相同。此20姿态的两个末端头都未看到量程内物体。独立补入G1主组0473的一个真实姿态，两只末端头分别有75,429/80,400个有效像素，全部符合1mm；8头共368,998个有效像素中只1个差异，1,755个写格次完全相同。所有像素和格差保存在每对渲染器目录。','',
       '每份原生地图初始相同291先验格，首次采样前真实传感格数为0。原/关闭RGB的URDF SHA为 '+g['geometry']['original_urdf_sha256']+' / '+g['geometry']['spawned_without_rgb_sha256']+'。碰撞URDF和22格固定安装掩码SHA保持同源；既有全部窗口复核link1至四个完整法兰体素的最小间隙19.5mm。','',
       '## 原执行审核结果','',
       '| 标号 | 安全提交 | 执行审核有标志 / 总数 | 接触 | 原安全 | 严格任务 |','|---|---:|---:|---:|---|---|'])
    for tag,v in sorted(execution.items()):
        lines.append('| %s | %d | %d / %d | %d | %s | %s |'%(tag,v['commits'],v['native_audit']['unsafe'],v['native_audit']['records'],v['contacts'],v['original_overall_safe'],v['strict_success']))
    lines.extend(['','c621a1hwi 的唯一执行标志发生在46.319仿真秒，审核戳46.316秒，实际签发owner为45.673秒。原生统一裕量状态判定为grid_future，原跟踪器同物理时刻为STOPPED_HOLD。状态有效性、实时性、严格到达各自依照原计分。每个标志的源行、原生子原因、原始/审核/提交标识及跟踪器证据见 native_audits.json。','',
       '所有独占窗口的开窗前CPU/GPU快照、实际Ogre日志和原60秒配对时钟位于 layers。初次软件整栈的两次武装前失败、两次安装预检失败及光学诊断都保留在 excluded_attempts.csv，其时钟不作为任务窗。','',
       '可复算文件包括 [负载矩阵](matched_layers.csv)、[所有尝试的计时](load_layers.csv)、[RGB订阅](rgb_subscribers.csv)、[CPU线程证据](process_load.json)、[主机门](gate.json) 和 [原审核事件](native_audits.json)。'])
    (out/'results.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,default=ROOT)
    build(p.parse_args().workspace)
