"""数据质量检查、探索图表及117个因果历史特征。"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
探索_NAMES = {'Aotizhongxin': '奥体中心', 'Changping': '昌平', 'Dingling': '定陵', 'Dongsi': '东四', 'Guanyuan': '官园', 'Gucheng': '古城', 'Huairou': '怀柔', 'Nongzhanguan': '农展馆', 'Shunyi': '顺义', 'Tiantan': '天坛', 'Wanliu': '万柳', 'Wanshouxigong': '万寿西宫'}
探索_POLL = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
探索_METEO = ['TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']
探索_NUM = 探索_POLL + 探索_METEO
探索_OBS = 探索_NUM + ['wd']
探索_EXPECTED = ['No', 'year', 'month', 'day', 'hour'] + 探索_POLL + ['TEMP', 'PRES', 'DEWP', 'RAIN', 'wd', 'WSPM', 'station']
探索_UNITS = {**dict.fromkeys(探索_POLL, 'μg/m³'), 'TEMP': '℃', 'DEWP': '℃', 'PRES': 'hPa', 'RAIN': 'mm', 'WSPM': 'm/s', 'wd': '16方位'}
探索_LABELS = {'No': '站内原始行号', 'year': '年', 'month': '月', 'day': '日', 'hour': '小时', 'PM2.5': '细颗粒物', 'PM10': '可吸入颗粒物', 'SO2': '二氧化硫', 'NO2': '二氧化氮', 'CO': '一氧化碳', 'O3': '臭氧', 'TEMP': '气温', 'PRES': '气压', 'DEWP': '露点温度', 'RAIN': '降水量', 'wd': '风向', 'WSPM': '风速', 'station': '站点英文名', 'timestamp': '观测时间', 'station_cn': '站点中文名', 'source_file': '源文件名'}

def 数据探索(args):
    out = args.output.resolve()
    if out == args.input.resolve():
        raise ValueError('输出目录不能与原始数据目录相同')
    for d in ['统计表', '图表']:
        (out / d).mkdir(parents=True, exist_ok=True)
    font = Path('C:/Windows/Fonts/simhei.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=str(font)).get_name(), 'DejaVu Sans']
    else:
        plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'svg.fonttype': 'path'})
    chunks = []
    manifest = []
    for station in 探索_NAMES:
        p = args.input / f'PRSA_Data_{station}_20130301-20170228.csv'
        d = pd.read_csv(p, na_values=['NA'], keep_default_na=True)
        if list(d.columns) != 探索_EXPECTED:
            raise ValueError(f'字段结构不符：{p.name}')
        if set(d.station.dropna()) != {station}:
            raise ValueError(f'站点列与文件名不符：{p.name}')
        d['timestamp'] = pd.to_datetime(d[['year', 'month', 'day', 'hour']], errors='raise')
        d['station_cn'] = 探索_NAMES[station]
        d['source_file'] = p.name
        chunks.append(d)
        manifest.append({'文件名': p.name, '行数': len(d), '文件字节数': p.stat().st_size, 'SHA256': hashlib.sha256(p.read_bytes()).hexdigest()})
    df = pd.concat(chunks, ignore_index=True).sort_values(['station', 'timestamp']).reset_index(drop=True)
    columns = ['timestamp', 'station', 'station_cn'] + [c for c in 探索_EXPECTED if c != 'station'] + ['source_file']
    df = df[columns]

    def save(table, name):
        names = {'01_字段说明': '字段说明', '02_站点数据概况': '站点数据概况', '03_全局缺失统计': '缺失值统计', '04_站点字段缺失率_百分比': '各站点缺失率', '05_连续缺失汇总': '连续缺失统计', '06_连续缺失不少于24小时明细': '连续缺失至少一天明细', '07_数值字段描述统计': '描述性统计', '08_异常值筛查': '异常值检查', '09_数据结构与有效性检查': '数据质量检查', '11_日均趋势_覆盖率筛查': '日均浓度', '13_各站月度统计': '各站点月度统计', '14_各站季节统计': '各站点季节统计', '15_各站小时统计': '各站点小时统计', '16_Pearson相关系数': '变量相关系数', '18_PM2.5月度缺失率_百分比': '细颗粒物月度缺失率'}
        if name in names:
            table.to_csv(out / '统计表' / f'{names[name]}.csv', index=False, encoding='utf-8-sig', na_rep='NA', float_format='%.6f')
    save(pd.DataFrame(manifest), '00_原始文件清单与校验值')
    dictionary = pd.DataFrame([{'字段': c, '含义': 探索_LABELS[c], '单位': 探索_UNITS.get(c, ''), '类型': str(df[c].dtype), '备注': '新增派生字段' if c in ['timestamp', 'station_cn', 'source_file'] else '原始字段'} for c in columns])
    save(dictionary, '01_字段说明')
    checks = []
    station_stats = []
    longest = []
    long_runs = []

    def check(item, value, rule, passed):
        checks.append({'检查项': item, '检查值': value, '判断规则': rule, '结果': '通过' if passed else '需关注'})
    check('站点数量', df.station.nunique(), '12', df.station.nunique() == 12)
    check('总记录数', len(df), '420768', len(df) == 420768)
    dup = int(df.duplicated(['station', 'timestamp']).sum())
    check('站点时间重复记录', dup, '0', dup == 0)
    wind_values = set('N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split())
    badwind = int((df.wd.notna() & ~df.wd.isin(wind_values)).sum())
    check('非法风向值', badwind, '0', badwind == 0)
    for station, g in df.groupby('station', sort=True):
        times = pd.DatetimeIndex(g.timestamp)
        expected = pd.date_range(times.min(), times.max(), freq='h')
        missing_hours = len(expected.difference(times))
        station_stats.append({'station': station, '站点': 探索_NAMES[station], '记录数': len(g), '开始时间': times.min(), '结束时间': times.max(), '缺失小时': missing_hours, '重复小时': int(g.timestamp.duplicated().sum()), 'PM2.5有效数': int(g['PM2.5'].count()), 'PM2.5缺失数': int(g['PM2.5'].isna().sum()), 'PM2.5缺失率_%': g['PM2.5'].isna().mean() * 100, 'PM2.5均值': g['PM2.5'].mean(), 'PM2.5中位数': g['PM2.5'].median(), 'PM2.5最大值': g['PM2.5'].max()})
        check(f'{探索_NAMES[station]}时间轴', missing_hours, '缺失小时=0', missing_hours == 0)
        for col in 探索_OBS:
            mask = g[col].isna().to_numpy()
            starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
            ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
            lengths = ends - starts + 1
            longest.append({'station': station, '站点': 探索_NAMES[station], '字段': col, '缺失数': int(mask.sum()), '最长连续缺失小时': int(lengths.max()) if len(lengths) else 0, '连续缺失段数': len(starts), '不少于24小时的缺失段数': int((lengths >= 24).sum())})
            for start, end, length in zip(starts, ends, lengths):
                if length >= 24:
                    long_runs.append({'station': station, '站点': 探索_NAMES[station], '字段': col, '开始时间': g.iloc[start].timestamp, '结束时间': g.iloc[end].timestamp, '连续缺失小时': int(length)})
    st = pd.DataFrame(station_stats)
    save(st, '02_站点数据概况')
    missing = pd.DataFrame({'字段': 探索_OBS, '缺失数': [int(df[c].isna().sum()) for c in 探索_OBS], '缺失率_%': [df[c].isna().mean() * 100 for c in 探索_OBS], '有效数': [int(df[c].count()) for c in 探索_OBS]})
    save(missing, '03_全局缺失统计')
    missing_station = df.groupby('station')[探索_OBS].agg(lambda s: s.isna().mean() * 100).reset_index()
    missing_station.insert(1, '站点', missing_station.station.map(探索_NAMES))
    save(missing_station, '04_站点字段缺失率_百分比')
    longest = pd.DataFrame(longest)
    save(longest, '05_连续缺失汇总')
    save(pd.DataFrame(long_runs, columns=['station', '站点', '字段', '开始时间', '结束时间', '连续缺失小时']), '06_连续缺失不少于24小时明细')
    desc = df[探索_NUM].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T.rename_axis('字段').reset_index()
    desc.insert(1, '单位', desc['字段'].map(探索_UNITS))
    save(desc, '07_数值字段描述统计')
    anomaly = []
    for c in 探索_NUM:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        count = int(((s < lower) | (s > upper)).sum())
        physical = int((s < 0).sum()) if c in 探索_POLL + ['RAIN', 'WSPM'] else int((s <= 0).sum()) if c == 'PRES' else 0
        anomaly.append({'字段': c, '单位': 探索_UNITS[c], '负值数': int((s < 0).sum()), '物理规则违规数': physical, '规则': '非负' if c in 探索_POLL + ['RAIN', 'WSPM'] else '正数' if c == 'PRES' else '允许负温度', 'IQR下界': lower, 'IQR上界': upper, 'IQR候选数': count, 'IQR候选比例_%': count / len(s) * 100, '处理说明': '统计候选，不自动删除；极端污染可能为真实事件'})
        check(f'{c}物理规则', physical, '0', physical == 0)
    anomaly = pd.DataFrame(anomaly)
    save(anomaly, '08_异常值筛查')
    save(pd.DataFrame(checks), '09_数据结构与有效性检查')
    save(df.nlargest(100, 'PM2.5')[['timestamp', 'station', 'station_cn'] + 探索_NUM + ['wd']], '10_PM2.5最高100条观测')
    work = df[['timestamp', 'station', 'station_cn', 'PM2.5']].copy()
    work['date'] = work.timestamp.dt.floor('D')
    daily_station = work.groupby(['date', 'station'])['PM2.5'].agg(['mean', 'count']).reset_index()
    daily_station['合格日均值'] = daily_station['mean'].where(daily_station['count'] >= 18)
    daily = daily_station.groupby('date')['合格日均值'].agg(['mean', 'count']).reset_index()
    daily['展示日均值'] = daily['mean'].where(daily['count'] >= 9)
    save(daily.rename(columns={'mean': '站点等权日均值', 'count': '合格站点数'}), '11_日均趋势_覆盖率筛查')
    save(daily_station.rename(columns={'mean': '原始有效小时均值', 'count': '有效小时数'}), '12_各站日均值与覆盖率')
    work['month_period'] = work.timestamp.dt.to_period('M').astype(str)
    monthly = work.groupby(['month_period', 'station'])['PM2.5'].agg(['mean', 'count']).reset_index()
    save(monthly.rename(columns={'month_period': '月份', 'mean': 'PM2.5均值', 'count': '有效观测数'}), '13_各站月度统计')
    work['season'] = work.timestamp.dt.month.map({12: '冬', 1: '冬', 2: '冬', 3: '春', 4: '春', 5: '春', 6: '夏', 7: '夏', 8: '夏', 9: '秋', 10: '秋', 11: '秋'})
    work['hour'] = work.timestamp.dt.hour
    season_order = ['春', '夏', '秋', '冬']
    season_station = work.groupby(['station', 'season'])['PM2.5'].mean().unstack().reindex(columns=season_order)
    season_mean = season_station.mean()
    hour_station = work.groupby(['station', 'hour'])['PM2.5'].mean().unstack()
    hour_mean = hour_station.mean()
    seasonal = work.groupby(['station', 'season'])['PM2.5'].agg(['mean', 'count']).reset_index()
    hourly = work.groupby(['station', 'hour'])['PM2.5'].agg(['mean', 'count']).reset_index()
    save(seasonal.rename(columns={'mean': 'PM2.5均值', 'count': '有效观测数'}), '14_各站季节统计')
    save(hourly.rename(columns={'mean': 'PM2.5均值', 'count': '有效观测数'}), '15_各站小时统计')
    corr = df[探索_NUM].corr()
    pair_n = df[探索_NUM].notna().astype('int64').T.dot(df[探索_NUM].notna().astype('int64'))
    save(corr.rename_axis('字段').reset_index(), '16_Pearson相关系数')
    save(pair_n.rename_axis('字段').reset_index(), '17_相关性配对样本数')

    def figsave(fig, name, title, note):
        fig.savefig(out / '图表' / f'{name}.png', dpi=170, bbox_inches='tight')
        plt.close(fig)
    teal = '#187f86'
    orange = '#d98037'
    fig, ax = plt.subplots(figsize=(10, 5))
    m = missing.sort_values('缺失率_%')
    ax.barh(m['字段'], m['缺失率_%'], color=teal)
    for i, v in enumerate(m['缺失率_%']):
        ax.text(v + 0.025, i, f'{v:.2f}%', va='center', fontsize=9)
    ax.set(xlabel='缺失率（%）', title='各观测字段缺失比例', xlim=(0, m['缺失率_%'].max() * 1.2))
    figsave(fig, '字段缺失率', '观测字段缺失情况', '分母为全部站点小时记录；缺失值保留，尚未插补。')
    pivot = missing_station.set_index('站点')[探索_OBS]
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(pivot, aspect='auto', cmap='YlOrBr', vmin=0)
    ax.set_xticks(range(len(探索_OBS)), 探索_OBS, rotation=45, ha='right')
    ax.set_yticks(range(12), pivot.index)
    for i in range(12):
        for j in range(len(探索_OBS)):
            ax.text(j, i, f'{pivot.iloc[i, j]:.1f}', ha='center', va='center', fontsize=8)
    fig.colorbar(im, ax=ax, label='缺失率（%）')
    ax.set_title('站点 × 观测字段缺失率（%）')
    figsave(fig, '各站点缺失率热图', '缺失是否集中在特定站点', '颜色越深表示缺失比例越高。')
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(daily.date, daily['展示日均值'], lw=0.8, color=teal, label='日均值')
    ax.plot(daily.date, daily['展示日均值'].rolling(30, min_periods=24).mean(), color=orange, lw=1.8, label='向后30日均值')
    ax.set(xlabel='日期', ylabel='PM2.5（μg/m³）', title='12站点等权 PM2.5 日均趋势')
    ax.legend()
    figsave(fig, '细颗粒物日均趋势', '全期日均趋势', '每站每天至少18个有效小时，且每天至少9个合格站点才展示；橙线至少24个有效日。仅为12站描述性汇总，不是官方全市浓度。')
    mp = monthly.pivot(index='station', columns='month_period', values='mean').reindex(index=list(探索_NAMES))
    fig, ax = plt.subplots(figsize=(13, 5.5))
    im = ax.imshow(mp, aspect='auto', cmap='YlOrRd')
    ticks = np.arange(0, len(mp.columns), 3)
    ax.set_xticks(ticks, mp.columns[ticks], rotation=45, ha='right')
    ax.set_yticks(range(12), [探索_NAMES[s] for s in mp.index])
    ax.set_title('站点 × 月份 PM2.5 均值')
    fig.colorbar(im, ax=ax, label='PM2.5（μg/m³）')
    figsave(fig, '各站点月均浓度热图', '月度与站点差异', '均值基于该站该月非缺失小时；有效样本数见月度统计表，未填补。')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(season_mean.index, season_mean.values, color=[teal, '#6aa5b0', orange, '#566f95'])
    axes[0].set(title='季节差异（站点等权）', ylabel='PM2.5（μg/m³）')
    axes[1].plot(hour_mean.index, hour_mean.values, marker='o', color=teal)
    axes[1].set(title='日内变化（站点等权）', xlabel='小时', ylabel='PM2.5（μg/m³）', xticks=range(0, 24, 3))
    figsave(fig, '季节与日内变化', '季节规律与日内规律', '先计算每站每季节／小时的有效观测均值，再对12站等权平均；为多年汇总，并非因果效应。')
    order = st.sort_values('PM2.5中位数').station.tolist()
    fig, ax = plt.subplots(figsize=(12, 5))
    boxes = ax.boxplot([df.loc[df.station == s, 'PM2.5'].dropna() for s in order], tick_labels=[探索_NAMES[s] for s in order], showfliers=False, patch_artist=True)
    for b in boxes['boxes']:
        b.set_facecolor('#a2cbd0')
    ax.tick_params(axis='x', rotation=30)
    ax.set(ylabel='PM2.5（μg/m³）', title='各站点 PM2.5 分布（按中位数排序）')
    figsave(fig, '各站点浓度分布', '站点分布对比', '箱线图隐藏离群点以便阅读，原始数据没有删除；箱体为25%—75%分位数，须长为1.5 IQR规则。')
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(探索_NUM)), 探索_NUM, rotation=45, ha='right')
    ax.set_yticks(range(len(探索_NUM)), 探索_NUM)
    for i in range(len(探索_NUM)):
        for j in range(len(探索_NUM)):
            v = corr.iloc[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color='white' if abs(v) > 0.65 else '#222')
    fig.colorbar(im, ax=ax, label='Pearson r')
    ax.set_title('污染物与气象变量相关性')
    figsave(fig, '变量相关性热图', '变量之间的关联', '使用全期跨站点成对非缺失观测；未检验显著性，未控制季节和站点等混杂，相关不代表因果。')
    pm = df['PM2.5'].dropna()
    cutoff = pm.quantile(0.995)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(pm[pm <= cutoff], bins=65, color=teal, edgecolor='white', linewidth=0.4)
    ax.set(xlabel='PM2.5（μg/m³）', ylabel='观测条数', title=f'PM2.5 分布（展示至99.5%分位数：{cutoff:.1f}）')
    figsave(fig, '细颗粒物浓度分布', 'PM2.5 分布与高值', '图中仅截取≤99.5%分位数用于阅读，不影响数据保存和统计；最高100条观测另附表。')
    runpm = longest[longest['字段'] == 'PM2.5'].sort_values('最长连续缺失小时')
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(runpm['站点'], runpm['最长连续缺失小时'], color=orange)
    for i, v in enumerate(runpm['最长连续缺失小时']):
        ax.text(v + 1, i, str(v), va='center', fontsize=9)
    ax.set(xlabel='连续缺失小时数', title='各站 PM2.5 最长连续缺失', xlim=(0, runpm['最长连续缺失小时'].max() * 1.15))
    figsave(fig, '细颗粒物连续缺失', '连续缺失的处理难点', '低总体缺失率也可能伴随长时间缺测；不宜无限制前向填充。')
    month_missing = work.assign(missing=work['PM2.5'].isna()).groupby(['station', 'month_period'])['missing'].mean().unstack() * 100
    month_missing = month_missing.reindex(list(探索_NAMES))
    save(month_missing.rename_axis('station').reset_index(), '18_PM2.5月度缺失率_百分比')
    fig, ax = plt.subplots(figsize=(13, 5.5))
    im = ax.imshow(month_missing, aspect='auto', cmap='YlOrBr', vmin=0)
    ax.set_xticks(ticks, month_missing.columns[ticks], rotation=45, ha='right')
    ax.set_yticks(range(12), [探索_NAMES[s] for s in month_missing.index])
    ax.set_title('站点 × 月份 PM2.5 缺失率')
    fig.colorbar(im, ax=ax, label='缺失率（%）')
    figsave(fig, '细颗粒物月度缺失热图', '缺失在时间上的集中情况', '分母为该站该月全部小时记录。')
    print(f'完成：合并数据{len(df):,}条，统计表15张，图表10张。')

特征_POLL = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
特征_WEATHER = ['TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']
特征_NUM = 特征_POLL + 特征_WEATHER
特征_HORIZONS = [1, 6, 24]
特征_START = pd.Timestamp('2013-03-01 00:00:00')
特征_PARTITIONS = [('训练集', pd.Timestamp('2013-03-01'), pd.Timestamp('2016-01-01')), ('验证集', pd.Timestamp('2016-01-01'), pd.Timestamp('2016-07-01')), ('测试集', pd.Timestamp('2016-07-01'), pd.Timestamp('2017-03-01'))]
特征_UNITS = {**dict.fromkeys(特征_POLL, 'μg/m³'), 'TEMP': '℃', 'PRES': 'hPa', 'DEWP': '℃', 'RAIN': 'mm', 'WSPM': 'm/s'}
特征_WIND = dict(zip('N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split(), range(16)))

def 特征_clean_numeric(g):
    raw = g[特征_NUM].astype('float64').copy()
    bad = pd.DataFrame(False, index=g.index, columns=特征_NUM)
    for col in 特征_POLL + ['RAIN', 'WSPM']:
        bad[col] = raw[col].lt(0)
    bad['PRES'] = raw['PRES'].le(0)
    bad |= ~np.isfinite(raw) & raw.notna()
    return (raw.mask(bad), bad)

def 特征_missing_age(s):
    missing = s.isna()
    return missing.groupby((~missing).cumsum()).cumsum().astype('float32')

def 特征_build_station(frame):
    g = frame.sort_values('timestamp').reset_index(drop=True)
    if g['timestamp'].duplicated().any() or not g['timestamp'].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError('站点时间轴必须每小时连续且无重复')
    raw, bad = 特征_clean_numeric(g)
    filled = raw.ffill(limit=3)
    values = {}
    info = []
    processing = []

    def add(name, series, rule, unit='无量纲'):
        values[name] = pd.Series(series, index=g.index).astype('float32')
        info.append({'字段': name, '角色': '特征', '构造方式': rule, '单位': unit})
    for col in 特征_NUM:
        add(f'{col}_当前', filled[col], f'{col}当前观测，最多前向沿用3小时', 特征_UNITS[col])
        add(f'{col}_原始缺失', raw[col].isna(), f'{col}当前原始观测缺失为1，否则0')
        add(f'{col}_连续缺失小时', 特征_missing_age(raw[col]), f'{col}截至当前连续缺失小时数', '小时')
        processing.append({'站点': g.station_cn.iloc[0], '字段': col, '记录数': len(g), '原始缺失数': int(g[col].isna().sum()), '无效值转缺失数': int(bad[col].sum()), '前向填充数': int((raw[col].isna() & filled[col].notna()).sum()), '处理后缺失数': int(filled[col].isna().sum())})
    for lag in [1, 2, 3, 6, 12, 18, 23, 24, 48]:
        add(f'PM2.5_滞后{lag}小时', filled['PM2.5'].shift(lag), f't-{lag}小时的因果处理后PM2.5', 特征_UNITS['PM2.5'])
    for window in [3, 6, 12, 24]:
        rolling = filled['PM2.5'].rolling(window, min_periods=max(2, window // 2))
        for stat, label in [('mean', '均值'), ('std', '标准差'), ('min', '最小值'), ('max', '最大值')]:
            add(f'PM2.5_过去{window}小时{label}', getattr(rolling, stat)(), f'窗口[t-{window - 1},t]的{label}，至少{max(2, window // 2)}个有效值', 特征_UNITS['PM2.5'])
        add(f'PM2.5_过去{window}小时缺失数', raw['PM2.5'].isna().rolling(window, min_periods=window).sum(), f'窗口[t-{window - 1},t]的原始缺失数', '条')
    for lag in [1, 3, 24]:
        add(f'PM2.5_{lag}小时变化', filled['PM2.5'] - filled['PM2.5'].shift(lag), f'当前PM2.5减去{lag}小时前PM2.5', 特征_UNITS['PM2.5'])
    for col in 特征_POLL[1:]:
        for lag in [1, 6, 24]:
            add(f'{col}_滞后{lag}小时', filled[col].shift(lag), f't-{lag}小时的{col}', 特征_UNITS[col])
        for window in [6, 24]:
            add(f'{col}_过去{window}小时均值', filled[col].rolling(window, min_periods=window // 2).mean(), f'窗口[t-{window - 1},t]的均值，至少{window // 2}个有效值', 特征_UNITS[col])
    for col in 特征_WEATHER:
        for lag in [1, 6]:
            add(f'{col}_滞后{lag}小时', filled[col].shift(lag), f't-{lag}小时的{col}', 特征_UNITS[col])
        add(f'{col}_过去6小时均值', filled[col].rolling(6, min_periods=3).mean(), '窗口[t-5,t]的均值，至少3个有效值', 特征_UNITS[col])
    wind = g.wd.where(g.wd.isin(特征_WIND))
    wind_filled = wind.ffill(limit=3)
    angle = wind_filled.map(特征_WIND).astype(float) * 2 * np.pi / 16
    add('风向_正弦', np.sin(angle), '16方位角正弦，最多前向沿用3小时')
    add('风向_余弦', np.cos(angle), '16方位角余弦，最多前向沿用3小时')
    add('风向_原始缺失', wind.isna(), '原始风向缺失或非法为1')
    add('风向_连续缺失小时', 特征_missing_age(wind), '截至当前连续缺失小时数', '小时')
    processing.append({'站点': g.station_cn.iloc[0], '字段': 'wd', '记录数': len(g), '原始缺失数': int(g.wd.isna().sum()), '无效值转缺失数': int((g.wd.notna() & wind.isna()).sum()), '前向填充数': int((wind.isna() & wind_filled.notna()).sum()), '处理后缺失数': int(wind_filled.isna().sum())})
    dt = g.timestamp.dt
    add('小时_正弦', np.sin(2 * np.pi * dt.hour / 24), 'sin(2π×小时/24)')
    add('小时_余弦', np.cos(2 * np.pi * dt.hour / 24), 'cos(2π×小时/24)')
    add('月份_正弦', np.sin(2 * np.pi * (dt.month - 1) / 12), 'sin(2π×(月份-1)/12)')
    add('月份_余弦', np.cos(2 * np.pi * (dt.month - 1) / 12), 'cos(2π×(月份-1)/12)')
    add('星期_正弦', np.sin(2 * np.pi * dt.day_of_week / 7), 'sin(2π×星期序号/7)，周一为0')
    add('星期_余弦', np.cos(2 * np.pi * dt.day_of_week / 7), 'cos(2π×星期序号/7)，周一为0')
    add('是否周末', dt.day_of_week.ge(5), '周六、周日为1；未额外识别法定节假日')
    add('距起点天数', (g.timestamp - 特征_START).dt.total_seconds() / 86400, '距2013-03-01的天数', '天')
    features = pd.DataFrame(values)
    if np.isinf(features.to_numpy()).any():
        raise ValueError('特征包含无穷数值')
    result = pd.concat([pd.DataFrame({'时间': g.timestamp, '站点': g.station_cn}), features], axis=1)
    for h in 特征_HORIZONS:
        result[f'未来{h}小时PM2.5'] = raw['PM2.5'].shift(-h).astype('float32')
    return (result.iloc[48:].reset_index(drop=True), info, processing)

def 特征_default_input():
    parent = Path(__file__).resolve().parent.parent / '分析结果/数据探索分析'
    candidates = [parent / '空气质量合并数据.csv', parent / '数据/空气质量合并数据.csv']
    return next((p for p in candidates if p.exists()), Path(__file__).resolve().parent.parent / '数据/原始数据')

def 特征工程(args):
    out = args.output.resolve()
    if args.input.resolve() == out or args.input.resolve().is_relative_to(out / '建模数据'):
        raise ValueError('输入文件不能放在输出目录内')
    (out / '建模数据').mkdir(parents=True, exist_ok=True)
    if args.input.is_dir():
        
        chunks = []
        for station, chinese in 探索_NAMES.items():
            p = args.input / f'PRSA_Data_{station}_20130301-20170228.csv'
            d = pd.read_csv(p)
            d['timestamp'] = pd.to_datetime(d[['year', 'month', 'day', 'hour']])
            d['station_cn'] = chinese
            d['source_file'] = p.name
            chunks.append(d)
        frame = pd.concat(chunks, ignore_index=True).sort_values(['station', 'timestamp']).reset_index(drop=True)
    else:
        frame = pd.read_csv(args.input, parse_dates=['timestamp'])
    if len(frame) != 420768 or frame.station.nunique() != 12 or frame.duplicated(['station', 'timestamp']).any():
        raise ValueError('输入数据行数、站点数或时间唯一性不符合预期')
    parts = []
    info = None
    processing = []
    for _, g in frame.groupby('station', sort=True):
        part, station_info, stats = 特征_build_station(g)
        if info is not None and info != station_info:
            raise ValueError('站点特征定义不一致')
        info = station_info
        parts.append(part)
        processing.extend(stats)
    all_data = pd.concat(parts, ignore_index=True).sort_values(['时间', '站点']).reset_index(drop=True)
    assert len(all_data) == len(frame) - 48 * 12
    info = [{'字段': '时间', '角色': '元信息', '构造方式': '预测起点t，不直接作为数值特征', '单位': ''}, {'字段': '站点', '角色': '元信息', '构造方式': '站点身份；跨站点实验需按此列留出站点', '单位': ''}] + info
    for h in 特征_HORIZONS:
        info.append({'字段': f'未来{h}小时PM2.5', '角色': '目标', '构造方式': f'原始PM2.5(t+{h})，不填补；缺测或目标时间跨入下一数据集则为NA，训练和评估时按该目标非缺失筛选', '单位': 'μg/m³'})
    division = []
    for name, start, end in 特征_PARTITIONS:
        selected = all_data.loc[all_data['时间'].ge(start) & all_data['时间'].lt(end)].copy()
        assert not selected.empty
        for h in 特征_HORIZONS:
            target = f'未来{h}小时PM2.5'
            target_time = selected['时间'] + pd.Timedelta(hours=h)
            crosses = target_time.ge(end)
            missing_before = int(selected[target].isna().sum())
            selected.loc[crosses, target] = np.nan
            usable = selected[target].notna()
            assert target_time[usable].ge(start).all() and target_time[usable].lt(end).all()
            division.append({'数据集': name, '预测跨度_小时': h, '起点开始': selected['时间'].min(), '起点结束': selected['时间'].max(), '起点记录数': len(selected), '有效目标数': int(usable.sum()), '原始目标缺测或超出观测期数': missing_before, '跨边界屏蔽数': int(crosses.sum()), '其中新增屏蔽数': int((crosses & ~usable & all_data.loc[selected.index, target].notna()).sum()), '最终目标缺失数': int(selected[target].isna().sum())})
        selected.to_csv(out / '建模数据' / f'{name}.csv', index=False, encoding='utf-8-sig', na_rep='NA', float_format='%.8g', date_format='%Y-%m-%d %H:%M:%S', chunksize=20000)
        print(f'{name}：{len(selected):,}条')
    pd.DataFrame(info).to_csv(out / '特征说明.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(division).to_csv(out / '数据划分.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(processing).to_csv(out / '缺失处理统计.csv', index=False, encoding='utf-8-sig')
    print(f"完成：{sum((x['角色'] == '特征' for x in info))}个数值特征，3个预测目标。")

def main():
    parser=argparse.ArgumentParser(description='数据探索、缺失处理和时间序列特征工程')
    parser.add_argument('阶段',choices=['探索','特征','全部'],nargs='?',default='全部')
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--input',type=Path,help='原始CSV目录或已合并数据；默认读取数据/原始数据')
    args=parser.parse_args()
    raw=args.input or args.project_root/'数据/原始数据'
    if args.阶段 in ['探索','全部']:
        数据探索(argparse.Namespace(input=raw,output=args.project_root/'分析结果/数据探索分析'))
    if args.阶段 in ['特征','全部']:
        特征工程(argparse.Namespace(input=raw,output=args.project_root/'数据'))

if __name__=='__main__':
    main()
