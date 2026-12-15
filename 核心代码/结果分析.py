"""验证、消融、留站和独立测试的误差分析与7日块重采样。"""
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
验证_HORIZONS = [1, 6, 24]
验证_METHODS = ['持续性基线', '昨日同小时基线', '岭回归', '随机森林', '梯度提升树']
验证_COLORS = ['#cf853a', '#8a929a', '#167f86', '#5369a2', '#ac667c']

def 验证_metrics(y, p):
    error = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    assert len(error) and np.isfinite(error).all()
    return {'样本数': len(error), 'MAE': float(np.abs(error).mean()), 'RMSE': float(np.sqrt(np.square(error).mean())), '平均偏差': float(error.mean()), '绝对误差中位数': float(np.median(np.abs(error))), '绝对误差90%分位数': float(np.quantile(np.abs(error), 0.9))}

def 验证_default_input():
    root = Path(__file__).resolve().parent.parent / '分析结果/模型训练'
    if not (root / '模型选择.csv').exists():
        raise ValueError('模型训练结果不存在，请用--input指定输入目录')
    return root

def 验证_bootstrap_intervals(d, h, repeats=1000, block=7):
    y = d[f'未来{h}小时PM2.5'].to_numpy()
    base = d['持续性基线'].to_numpy() - y
    model = d['岭回归'].to_numpy() - y
    daily = pd.DataFrame({'日期': d['目标时间'].dt.floor('D'), '数量': 1, '基线绝对误差': np.abs(base), '模型绝对误差': np.abs(model), '基线平方误差': base ** 2, '模型平方误差': model ** 2}).groupby('日期').sum()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq='D'), fill_value=0)
    a = daily.to_numpy(dtype=float)
    rng = np.random.default_rng(20261211 + h)
    estimates = {'MAE': [], 'RMSE': []}
    n = len(a)
    for _ in range(repeats):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        indexes = (starts[:, None] + np.arange(block)).ravel()[:n]
        total = a[indexes].sum(axis=0)
        bmae, mmae = (total[1] / total[0], total[2] / total[0])
        brmse, mrmse = (np.sqrt(total[3] / total[0]), np.sqrt(total[4] / total[0]))
        estimates['MAE'].append(100 * (bmae - mmae) / bmae)
        estimates['RMSE'].append(100 * (brmse - mrmse) / brmse)
    rows = []
    b, m = (验证_metrics(y, d['持续性基线']), 验证_metrics(y, d['岭回归']))
    for metric in ['MAE', 'RMSE']:
        lower, upper = np.quantile(estimates[metric], [0.025, 0.975])
        rows.append({'预测跨度_小时': h, '指标': metric, '基线': '持续性基线', '模型': '岭回归', '样本数': len(d), '基线误差': b[metric], '模型误差': m[metric], '改善率_%': 100 * (b[metric] - m[metric]) / b[metric], '改善率95%区间下限_%': lower, '改善率95%区间上限_%': upper, '区间是否包含零': bool(lower <= 0 <= upper), '时间块_天': block, '重采样次数': repeats})
    return rows

def 分析验证(args):
    src = args.input or 验证_default_input()
    out = args.output
    for name in ['统计表', '图表']:
        (out / name).mkdir(parents=True, exist_ok=True)
    font = Path('C:/Windows/Fonts/simhei.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=str(font)).get_name(), 'DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    def save(table, name):
        pd.DataFrame(table).to_csv(out / '统计表' / f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.8f')

    def figure(fig, name):
        fig.savefig(out / '图表' / f'{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    original = pd.read_csv(src / '验证集比较.csv')
    data = {}
    common = {}
    comparison = []
    groups = []
    intervals = []
    for h in 验证_HORIZONS:
        p = src / '验证预测' / f'{h}小时验证预测.csv'
        d = pd.read_csv(p, parse_dates=['时间'])
        target = f'未来{h}小时PM2.5'
        d['目标时间'] = d['时间'] + pd.Timedelta(hours=h)
        assert not d.duplicated(['时间', '站点']).any()
        assert d['时间'].ge('2016-01-01').all() and d['时间'].lt('2016-07-01').all()
        mask = d[target].notna() & np.isfinite(d[验证_METHODS]).all(axis=1)
        assert np.array_equal(mask.to_numpy(), d['共同评估样本'].eq(1).to_numpy())
        d = d.loc[mask].copy()
        assert d['目标时间'].lt('2016-07-01').all()
        data[h] = pd.read_csv(p, parse_dates=['时间'])
        data[h]['目标时间'] = data[h]['时间'] + pd.Timedelta(hours=h)
        common[h] = d
        base = 验证_metrics(d[target], d['持续性基线'])
        rows = []
        for method in 验证_METHODS:
            m = 验证_metrics(d[target], d[method])
            old = original.loc[original['预测跨度_小时'].eq(h) & original['方法'].eq(method) & original['评估口径'].eq('共同样本')].iloc[0]
            assert m['样本数'] == old['样本数']
            assert np.isclose(m['MAE'], old['MAE'], rtol=1e-06, atol=1e-05)
            assert np.isclose(m['RMSE'], old['RMSE'], rtol=1e-06, atol=1e-05)
            rows.append({'预测跨度_小时': h, '方法': method, **m, '相对持续性基线MAE改善率_%': 100 * (base['MAE'] - m['MAE']) / base['MAE'], '相对持续性基线RMSE改善率_%': 100 * (base['RMSE'] - m['RMSE']) / base['RMSE'], '共同样本覆盖率_%': 100 * len(d) / int(old['有效目标总数'])})
        t = pd.DataFrame(rows)
        t['MAE排名'] = t['MAE'].rank(method='min').astype(int)
        t['RMSE排名'] = t['RMSE'].rank(method='min').astype(int)
        comparison.extend(t.to_dict('records'))
        d['目标月份'] = d['目标时间'].dt.to_period('M').astype(str)
        d['真实浓度区间'] = pd.cut(d[target], [0, 35, 75, 150, np.inf], labels=['0≤值≤35', '35<值≤75', '75<值≤150', '值>150'], include_lowest=True)
        for group_col in ['站点', '目标月份', '真实浓度区间']:
            for key, g in d.groupby(group_col, observed=True):
                for method in 验证_METHODS:
                    groups.append({'预测跨度_小时': h, '分组类型': group_col, '分组': str(key), '方法': method, **验证_metrics(g[target], g[method])})
        intervals.extend(验证_bootstrap_intervals(d, h))
    comparison = pd.DataFrame(comparison)
    groups = pd.DataFrame(groups)
    intervals = pd.DataFrame(intervals)
    save(comparison, '模型误差对比')
    save(groups, '分组误差')
    save(intervals, '基线改进稳定性')
    keys = ['目标时间', '站点']
    shared = None
    for h, d in common.items():
        index = pd.MultiIndex.from_frame(d[keys])
        shared = index if shared is None else shared.intersection(index)
    assert len(shared) > 0
    same_target = []
    reference = None
    for h, d in common.items():
        aligned = d.set_index(keys).loc[shared]
        y = aligned[f'未来{h}小时PM2.5'].to_numpy()
        if reference is None:
            reference = y
        else:
            np.testing.assert_allclose(y, reference, rtol=1e-06, atol=1e-05)
        for method in 验证_METHODS:
            same_target.append({'预测跨度_小时': h, '方法': method, **验证_metrics(y, aligned[method])})
    same_target = pd.DataFrame(same_target)
    save(same_target, '同目标跨度对比')
    cv = pd.read_csv(src / '滚动验证比较.csv')
    gener = []
    for (h, method), g in cv.groupby(['预测跨度_小时', '模型']):
        selected = g.sort_values(['MAE', 'RMSE', '参数编号']).iloc[0]
        v = original.loc[original['预测跨度_小时'].eq(h) & original['方法'].eq(method) & original['评估口径'].eq('各自有效样本')].iloc[0]
        bias = comparison.loc[comparison['预测跨度_小时'].eq(h) & comparison['方法'].eq(method), '平均偏差'].item()
        gener.append({'预测跨度_小时': h, '模型': method, '最优参数': selected['参数'], '滚动验证样本数': selected['验证样本数'], '滚动验证MAE': selected['MAE'], '滚动验证RMSE': selected['RMSE'], '独立验证样本数': v['样本数'], '独立验证MAE': v['MAE'], '独立验证RMSE': v['RMSE'], '独立验证共同样本平均偏差': bias, '独立验证MAE变化率_%': 100 * (v['MAE'] - selected['MAE']) / selected['MAE']})
    save(gener, '滚动与独立验证对比')
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
    for col, h in enumerate(验证_HORIZONS):
        t = comparison[comparison['预测跨度_小时'].eq(h)].set_index('方法').loc[验证_METHODS]
        for row, metric in enumerate(['MAE', 'RMSE']):
            ax = axes[row, col]
            bars = ax.bar(range(5), t[metric], color=验证_COLORS)
            ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
            ax.set_xticks(range(5), 验证_METHODS, rotation=35, ha='right')
            ax.set(title=f'{h}小时预测 · {metric}', ylabel=f'{metric}（μg/m³）', ylim=(0, t[metric].max() * 1.2))
    fig.suptitle('各跨度内部使用相同有效样本；误差越小越好', fontsize=12)
    figure(fig, '模型误差对比')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        for method, color in zip(验证_METHODS, 验证_COLORS):
            t = same_target[same_target['方法'].eq(method)].sort_values('预测跨度_小时')
            ax.plot(t['预测跨度_小时'], t[metric], marker='o', label=method, color=color, linestyle='--' if '基线' in method else '-')
        ax.set(xlabel='预测提前量（小时）', ylabel=f'{metric}（μg/m³）', xticks=验证_HORIZONS, title=metric)
    axes[1].legend(fontsize=9)
    fig.suptitle(f'相同目标时间与站点：{len(shared):,}个观测', fontsize=12)
    figure(fig, '预测跨度对比')
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout='constrained')
    for ax, h in zip(axes, 验证_HORIZONS):
        d = data[h]
        d = d.loc[d['站点'].eq('奥体中心') & d['目标时间'].ge('2016-01-08') & d['目标时间'].lt('2016-01-15')].sort_values('目标时间')
        assert len(d) > 0
        ax.plot(d['目标时间'], d[f'未来{h}小时PM2.5'], color='#333333', label='真实值', linewidth=1.3)
        ax.plot(d['目标时间'], d['岭回归'], color=验证_COLORS[2], label='岭回归', linewidth=1.1)
        ax.plot(d['目标时间'], d['持续性基线'], color=验证_COLORS[0], label='持续性基线', linestyle='--', linewidth=0.9)
        ax.set(title=f'提前{h}小时预测', ylabel='PM2.5（μg/m³）')
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel('目标时间')
    fig.suptitle('奥体中心：2016年1月8日至14日', fontsize=12)
    figure(fig, '真实值与预测值')
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), layout='constrained')
    for ax, metric, cmap in zip(axes, ['MAE', '平均偏差'], ['YlOrRd', 'RdBu_r']):
        t = groups.loc[groups['分组类型'].eq('站点') & groups['方法'].eq('岭回归')]
        p = t.pivot(index='分组', columns='预测跨度_小时', values=metric).reindex(columns=验证_HORIZONS)
        limit = np.abs(p.to_numpy()).max()
        image = ax.imshow(p, cmap=cmap, aspect='auto', vmin=0 if metric == 'MAE' else -limit, vmax=limit)
        ax.set_xticks(range(3), ['1小时', '6小时', '24小时'])
        ax.set_yticks(range(len(p)), p.index)
        for i in range(len(p)):
            for j in range(3):
                ax.text(j, i, f'{p.iloc[i, j]:.1f}', ha='center', va='center', fontsize=9)
        ax.set_title('岭回归 · ' + metric)
        fig.colorbar(image, ax=ax, label='μg/m³')
    fig.suptitle('平均偏差＝预测－真实；正值表示高估', fontsize=12)
    figure(fig, '各站点预测误差')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        t = intervals[intervals['指标'].eq(metric)].sort_values('预测跨度_小时')
        for y, (_, r) in enumerate(t.iterrows()):
            ax.hlines(y, r['改善率95%区间下限_%'], r['改善率95%区间上限_%'], color=验证_COLORS[2], linewidth=3)
            ax.scatter(r['改善率_%'], y, color=验证_COLORS[2], s=45, zorder=3)
        ax.axvline(0, color='#777', linestyle='--')
        ax.set_yticks(range(3), ['1小时', '6小时', '24小时'])
        ax.set(xlabel='相对持续性基线的误差改善率（%）', title=metric, ylim=(-0.6, 2.6))
    fig.suptitle('岭回归改进稳定性：7日块重采样，95%区间，1000次；正值为改善', fontsize=11)
    figure(fig, '基线改进稳定性')
    print(comparison.loc[comparison['方法'].eq('岭回归'), ['预测跨度_小时', 'MAE', 'RMSE', '平均偏差', '相对持续性基线MAE改善率_%', '相对持续性基线RMSE改善率_%']].to_string(index=False))
    print(intervals[['预测跨度_小时', '指标', '改善率_%', '改善率95%区间下限_%', '改善率95%区间上限_%', '区间是否包含零']].to_string(index=False))

def 消融_score(y, p):
    e = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    assert len(e) and np.isfinite(e).all()
    return {'MAE': float(np.abs(e).mean()), 'RMSE': float(np.sqrt((e * e).mean())), '平均偏差': float(e.mean())}

def 配对区间(d, h, reference, candidate, label):
    y = d[f'未来{h}小时PM2.5'].to_numpy()
    e0 = d[reference].to_numpy() - y
    e1 = d[candidate].to_numpy() - y
    a = pd.DataFrame({'日期': (d['时间'] + pd.Timedelta(hours=h)).dt.floor('D'), '数量': 1, '基准绝对误差': np.abs(e0), '候选绝对误差': np.abs(e1), '基准平方误差': e0 ** 2, '候选平方误差': e1 ** 2}).groupby('日期').sum()
    a = a.reindex(pd.date_range(a.index.min(), a.index.max(), freq='D'), fill_value=0).to_numpy()
    n = len(a)
    rng = np.random.default_rng(20261212 + h)
    estimates = []
    for _ in range(1000):
        indexes = (rng.integers(0, n - 6, size=int(np.ceil(n / 7)))[:, None] + np.arange(7)).ravel()[:n]
        total = a[indexes].sum(axis=0)
        estimates.append([100 * (1 - total[2] / total[1]), 100 * (1 - np.sqrt(total[4] / total[3]))])
    estimates = np.asarray(estimates)
    b = 消融_score(y, d[reference])
    c = 消融_score(y, d[candidate])
    result = []
    for i, metric in enumerate(['MAE', 'RMSE']):
        low, high = np.quantile(estimates[:, i], [0.025, 0.975])
        result.append({'预测跨度_小时': h, '比较': label, '指标': metric, '样本数': len(d), '误差改善率_%': 100 * (1 - c[metric] / b[metric]), '95%区间下限_%': low, '95%区间上限_%': high, '区间包含零': bool(low <= 0 <= high), '块长_天': 7, '重采样次数': 1000})
    return result

def 分析消融(args):
    out = args.output
    src = args.input or args.project_root / '分析结果/特征消融'
    if not (src / '消融对比.csv').exists():
        raise ValueError('输入目录缺少必要结果文件')
    for name in ['统计表', '图表']:
        (out / name).mkdir(parents=True, exist_ok=True)
    font = Path('C:/Windows/Fonts/simhei.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=str(font)).get_name(), 'DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    def save(t, name):
        pd.DataFrame(t).to_csv(out / '统计表' / f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.8f')

    def picture(fig, name):
        fig.savefig(out / '图表' / f'{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    t = pd.read_csv(src / '消融对比.csv')
    manifest = json.loads((src / '实验信息.json').read_text(encoding='utf-8'))
    base = args.project_root / '分析结果/模型训练'
    cv = pd.read_csv(base / '滚动验证比较.csv')
    data = {}
    contributions = []
    time_effect = []
    choices = []
    uncertainty = []
    for h in [1, 6, 24]:
        d = pd.read_csv(src / '验证预测' / f'{h}小时消融预测.csv', parse_dates=['时间'])
        assert not d.duplicated(['时间', '站点']).any()
        d = d.loc[d['共同评估样本'].eq(1)].copy()
        assert (d['时间'] + pd.Timedelta(hours=h)).lt('2016-07-01').all()
        target = f'未来{h}小时PM2.5'
        g = t.loc[t['预测跨度_小时'].eq(h)].copy()
        assert g['样本数'].eq(len(d)).all()
        for _, r in g.iterrows():
            s = 消融_score(d[target], d[r['模型'] + '_' + r['方案']])
            for metric in s:
                assert np.isclose(s[metric], r[metric], rtol=1e-06, atol=1e-05)
        data[h] = d
        for _, r in g.loc[g['方案'].ne('完整特征')].iterrows():
            f = g.loc[g['模型'].eq(r['模型']) & g['方案'].eq('完整特征')].iloc[0]
            item = {'预测跨度_小时': h, '模型': r['模型'], '方案': r['方案'], '删除特征数': int(f['特征数'] - r['特征数']), '样本数': len(d), '完整MAE': f['MAE'], '删减后MAE': r['MAE'], '完整RMSE': f['RMSE'], '删减后RMSE': r['RMSE'], 'MAE改善率_%': 100 * (1 - r['MAE'] / f['MAE']), 'RMSE改善率_%': 100 * (1 - r['RMSE'] / f['RMSE'])}
            if r['模型'] == '岭回归':
                contributions.append(item)
            if r['方案'] == '去掉时间趋势':
                time_effect.append({**item, '完整平均偏差': f['平均偏差'], '去时间趋势平均偏差': r['平均偏差']})
                if r['模型'] != '岭回归':
                    uncertainty.extend(配对区间(d, h, r['模型'] + '_完整特征', r['模型'] + '_去掉时间趋势', r['模型'] + '去时间趋势相对完整特征'))
        b = 消融_score(d[target], d['持续性基线'])
        for metric in ['MAE', 'RMSE']:
            selected = g.sort_values([metric, 'RMSE' if metric == 'MAE' else 'MAE', '特征数']).iloc[0]
            name, scheme = (selected['模型'], selected['方案'])
            if scheme == '完整特征':
                path = base / '模型' / f'{name}_{h}小时.joblib'
            else:
                path = src / '模型' / f'{h}小时_{name}_{scheme}.joblib'
            
            params = cv.loc[cv['预测跨度_小时'].eq(h) & cv['模型'].eq(name)].sort_values(['MAE', 'RMSE', '参数编号']).iloc[0]['参数']
            choices.append({'预测跨度_小时': h, '选择指标': metric, '候选模型': name, '特征方案': scheme, '特征数': selected['特征数'], '样本数': len(d), 'MAE': selected['MAE'], 'RMSE': selected['RMSE'], '相对持续性基线MAE改善率_%': 100 * (1 - selected['MAE'] / b['MAE']), '相对持续性基线RMSE改善率_%': 100 * (1 - selected['RMSE'] / b['RMSE']), '参数': params})
            if metric == 'MAE':
                uncertainty.extend(配对区间(d, h, '持续性基线', name + '_' + scheme, 'MAE最优候选相对持续性基线'))
    c = pd.DataFrame(contributions)
    e = pd.DataFrame(time_effect)
    u = pd.DataFrame(uncertainty)
    choices = pd.DataFrame(choices)
    save(c, '特征贡献')
    save(e, '时间趋势影响')
    save(choices, '候选方案')
    save(u, '改进稳定性')
    schemes = ['去掉气象特征', '去掉其他污染物', '去掉时间趋势']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        p = c.pivot(index='方案', columns='预测跨度_小时', values=metric + '改善率_%').reindex(schemes)
        limit = max(np.abs(p.to_numpy()).max(), 1)
        im = ax.imshow(p, aspect='auto', cmap='RdBu', vmin=-limit, vmax=limit)
        ax.set_xticks(range(3), ['1小时', '6小时', '24小时'])
        ax.set_yticks(range(3), schemes)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{p.iloc[i, j]:+.2f}%', ha='center', va='center')
        ax.set_title(metric)
        fig.colorbar(im, ax=ax, label='相对完整特征改善率（%）')
    fig.suptitle('岭回归特征贡献：正值表示删减后误差降低')
    picture(fig, '特征贡献')
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for col, name in enumerate(['随机森林', '梯度提升树']):
        a = e.loc[e['模型'].eq(name)].sort_values('预测跨度_小时')
        x = np.arange(3)
        for row, left, right, title in [(0, '完整MAE', '删减后MAE', 'MAE'), (1, '完整平均偏差', '去时间趋势平均偏差', '平均偏差（预测－真实）')]:
            ax = axes[row, col]
            b1 = ax.bar(x - 0.18, a[left], 0.36, label='完整特征', color='#a7aeb4')
            b2 = ax.bar(x + 0.18, a[right], 0.36, label='去掉时间趋势', color='#187f86')
            ax.bar_label(b1, fmt='%.1f', fontsize=8, padding=2)
            ax.bar_label(b2, fmt='%.1f', fontsize=8, padding=2)
            ax.set_xticks(x, ['1小时', '6小时', '24小时'])
            ax.set_title(name + ' · ' + title)
            ax.set_ylabel('μg/m³')
            ax.axhline(0, color='#777', linewidth=0.6)
            ax.margins(y=0.2)
    axes[0, 0].legend()
    picture(fig, '时间趋势对树模型的影响')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        a = u.loc[u['比较'].eq('MAE最优候选相对持续性基线') & u['指标'].eq(metric)].sort_values('预测跨度_小时')
        for y, (_, r) in enumerate(a.iterrows()):
            ax.hlines(y, r['95%区间下限_%'], r['95%区间上限_%'], color='#187f86', linewidth=3)
            ax.scatter(r['误差改善率_%'], y, color='#187f86', zorder=3)
        ax.axvline(0, color='#777', linestyle='--')
        ax.set_yticks(range(3), ['1小时', '6小时', '24小时'])
        ax.set(title=metric, xlabel='误差改善率（%），正值为改善', ylim=(-0.5, 2.5))
    fig.suptitle('MAE最优候选：7日块重采样95%区间（1000次）')
    picture(fig, '候选方案改进稳定性')
    print(choices.drop(columns=['参数']).to_string(index=False))
    print(u.loc[u['比较'].eq('MAE最优候选相对持续性基线')].to_string(index=False))

def 留站_score(y, p):
    e = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    assert len(e) and np.isfinite(e).all()
    return {'MAE': float(np.abs(e).mean()), 'RMSE': float(np.sqrt((e * e).mean())), '平均偏差': float(e.mean())}

def 分析留站(args):
    out = args.output
    src = args.input or args.project_root / '分析结果/跨站点验证'
    if not (src / '总体对比.csv').exists():
        raise ValueError('输入目录缺少必要结果文件')
    manifest = json.loads((src / '实验信息.json').read_text(encoding='utf-8'))
    config = manifest['配置']
    stations = config['留出站点']
    horizons = config['预测跨度']
    models = list(config['模型参数'])
    details = pd.read_csv(src / '站点对比.csv')
    overall = pd.read_csv(src / '总体对比.csv')
    assert len(details) == len(stations) * len(horizons) * len(models)
    assert not details.duplicated(['留出站点', '预测跨度_小时', '模型']).any()
    assert details['拟合站点数'].eq(11).all() and details['特征数'].eq(116).all()
    for folder in ['统计表', '图表']:
        (out / folder).mkdir(parents=True, exist_ok=True)

    def save(table, name):
        pd.DataFrame(table).to_csv(out / '统计表' / f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.8f')
    data = {}
    stability = []
    differences = []
    interval_rows = []
    for h in horizons:
        pieces = []
        for station in stations:
            d = pd.read_csv(src / '验证预测' / f'{station}_{h}小时.csv', parse_dates=['时间'])
            assert d['站点'].eq(station).all()
            d = d.loc[d['共同评估样本'].eq(1)].copy()
            assert (d['时间'] + pd.Timedelta(hours=h)).lt('2016-07-01').all()
            y = d[f'未来{h}小时PM2.5']
            for name in models:
                r = details.loc[details['留出站点'].eq(station) & details['预测跨度_小时'].eq(h) & details['模型'].eq(name)].iloc[0]
                assert len(d) == r['样本数']
                for suffix, prefix in [('_留站', '留站'), ('_参与训练参考', '参与训练参考')]:
                    s = 留站_score(y, d[name + suffix])
                    for metric in ['MAE', 'RMSE']:
                        assert np.isclose(s[metric], r[prefix + metric], rtol=1e-06, atol=1e-05)
                b = 留站_score(y, d['持续性基线'])
                assert np.isclose(b['MAE'], r['持续性基线MAE'], rtol=1e-06)
            pieces.append(d)
        d = pd.concat(pieces, ignore_index=True).sort_values(['时间', '站点'])
        assert not d.duplicated(['时间', '站点']).any()
        data[h] = d
        y = d[f'未来{h}小时PM2.5']
        for name in models:
            g = details.loc[details['预测跨度_小时'].eq(h) & details['模型'].eq(name)]
            ref = overall.loc[overall['预测跨度_小时'].eq(h) & overall['模型'].eq(name)].iloc[0]
            s = 留站_score(y, d[name + '_留站'])
            f = 留站_score(y, d[name + '_参与训练参考'])
            b = 留站_score(y, d['持续性基线'])
            assert len(d) == ref['样本数'] and len(g) == len(stations)
            for metric in ['MAE', 'RMSE']:
                assert np.isclose(s[metric], ref['留站' + metric], rtol=1e-06, atol=1e-05)
            assert np.isclose(g['留站MAE'].mean(), ref['站点等权MAE'], rtol=1e-06)
            stability.append({'预测跨度_小时': h, '模型': name, '留站数': len(g), '样本数': len(d), '参与训练参考MAE': f['MAE'], '留站MAE': s['MAE'], '留站RMSE': s['RMSE'], '站点等权MAE': g['留站MAE'].mean(), 'MAE绝对增加': s['MAE'] - f['MAE'], 'MAE增加率_%': 100 * (s['MAE'] / f['MAE'] - 1), '持续性基线MAE': b['MAE'], '相对基线MAE改善率_%': 100 * (1 - s['MAE'] / b['MAE']), '误差增加站点数': int(g['留站MAE'].gt(g['参与训练参考MAE']).sum()), '优于持续性基线站点数': int(g['留站MAE'].lt(g['持续性基线MAE']).sum())})
            hardest = g.loc[g['留站MAE'].idxmax()]
            easiest = g.loc[g['留站MAE'].idxmin()]
            loss = g.loc[g['相对参与训练参考MAE增加率_%'].idxmax()]
            differences.append({'预测跨度_小时': h, '模型': name, '绝对MAE最高站点': hardest['留出站点'], '最高MAE': hardest['留站MAE'], '绝对MAE最低站点': easiest['留出站点'], '最低MAE': easiest['留站MAE'], '留站增幅最大站点': loss['留出站点'], '最大MAE增幅_%': loss['相对参与训练参考MAE增加率_%'], '站点MAE中位数': g['留站MAE'].median(), '基线改善率最低_%': g['相对持续性基线MAE改善率_%'].min(), '基线改善率最高_%': g['相对持续性基线MAE改善率_%'].max()})
        for reference, label in [('持续性基线', '留站主模型相对持续性基线'), ('梯度提升树_参与训练参考', '留站主模型相对参与训练参考')]:
            interval_rows.extend(配对区间(d, h, reference, '梯度提升树_留站', label))
    save(stability, '泛化稳定性')
    save(differences, '站点差异')
    save(interval_rows, '配对改进区间')
    plan = {'主指标': 'MAE', '预测跨度': horizons, '特征数': 116, '删除特征': ['距起点天数'], '主模型': {'名称': '梯度提升树', '参数': config['模型参数']['梯度提升树']}, '对照模型': {'名称': '岭回归', '参数': config['模型参数']['岭回归']}, '最终训练开始': '2013-03-01', '最终训练截止_不含': '2016-07-01', '测试开始': '2016-07-01', '测试截止_不含': '2017-03-01', '监督样本规则': '目标时间必须早于所在数据集截止时间；缺失目标不填补', '测试后规则': '报告固定方案结果，不依据测试集重新选择参数或特征'}
    font = Path('C:/Windows/Fonts/simhei.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=str(font)).get_name(), 'DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10})

    def picture(fig, name):
        fig.savefig(out / '图表' / f'{name}.png', dpi=180, bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout='constrained')
    limit = max(abs(details['相对参与训练参考MAE增加率_%']).max(), 0.1)
    for ax, name in zip(axes, models):
        p = details.loc[details['模型'].eq(name)].pivot(index='留出站点', columns='预测跨度_小时', values='相对参与训练参考MAE增加率_%')
        im = ax.imshow(p, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set_xticks(range(len(p.columns)), [f'{h}小时' for h in p.columns])
        ax.set_yticks(range(len(p)), p.index)
        ax.set_title(name)
        for i in range(len(p)):
            for j in range(len(p.columns)):
                ax.text(j, i, f'{p.iloc[i, j]:+.2f}', ha='center', va='center', fontsize=8, color='white' if abs(p.iloc[i, j]) > 0.6 * limit else '#222')
        fig.colorbar(im, ax=ax, label='留站后MAE增加率（%）')
    fig.suptitle('相同验证样本：正值表示排除该站训练后误差增加')
    picture(fig, '留站误差变化')
    p = details.loc[details['模型'].eq('梯度提升树')].pivot(index='留出站点', columns='预测跨度_小时', values='相对持续性基线MAE改善率_%')
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    limit = max(abs(p.to_numpy()).max(), 1)
    im = ax.imshow(p, aspect='auto', cmap='RdBu', vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(p.columns)), [f'{h}小时' for h in p.columns])
    ax.set_yticks(range(len(p)), p.index)
    for i in range(len(p)):
        for j in range(len(p.columns)):
            ax.text(j, i, f'{p.iloc[i, j]:+.1f}%', ha='center', va='center', color='white' if abs(p.iloc[i, j]) > 0.6 * limit else '#222')
    fig.colorbar(im, ax=ax, label='MAE改善率（%）')
    ax.set_title('留站梯度提升树相对持续性基线：正值为改善')
    picture(fig, '各站点基线优势')
    u = pd.DataFrame(interval_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        t = u.loc[u['比较'].eq('留站主模型相对持续性基线') & u['指标'].eq(metric)].sort_values('预测跨度_小时')
        for i, (_, r) in enumerate(t.iterrows()):
            ax.hlines(i, r['95%区间下限_%'], r['95%区间上限_%'], color='#187f86', linewidth=3)
            ax.scatter(r['误差改善率_%'], i, color='#187f86')
        ax.axvline(0, color='#777', linestyle='--')
        ax.set_yticks(range(3), ['1小时', '6小时', '24小时'])
        ax.set(title=metric, xlabel='相对持续性基线的误差改善率（%）', ylim=(-0.5, 2.5))
    fig.suptitle('固定模型的验证期7日块重采样95%区间（1000次）')
    picture(fig, '主模型改进区间')
    print(pd.DataFrame(stability).to_string(index=False))
    print(pd.DataFrame(differences).to_string(index=False))
    print(u.loc[u['比较'].eq('留站主模型相对持续性基线')].to_string(index=False))

def 测试_score(y, p):
    error = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    assert len(error) and np.isfinite(error).all()
    return {'MAE': float(np.abs(error).mean()), 'RMSE': float(np.sqrt((error * error).mean())), '平均偏差': float(error.mean())}

def 分析测试(args):
    out = args.output
    src = args.input or args.project_root / '分析结果/独立测试'
    if not (src / '完成标记.json').exists():
        raise ValueError('输入目录缺少必要结果文件')
    complete = json.loads((src / '完成标记.json').read_text(encoding='utf-8'))
    info = json.loads((src / '实验信息.json').read_text(encoding='utf-8'))
    assert complete['模型数量'] == 6 and complete['冻结主模型'] == '梯度提升树'
    assert info['冻结方案']['主模型']['名称'] == '梯度提升树'
    test = args.project_root / '数据/建模数据/测试集.csv'
    digest = hashlib.sha256()
    with test.open('rb') as f:
        while (block := f.read(1024 * 1024)):
            digest.update(block)
    assert digest.hexdigest() == complete['测试数据SHA256'], '测试文件与已完成实验不一致'
    truth = pd.read_csv(test, usecols=['时间', '站点', '未来1小时PM2.5', '未来6小时PM2.5', '未来24小时PM2.5'], parse_dates=['时间']).set_index(['时间', '站点'])
    original = pd.read_csv(src / '测试总体对比.csv')
    groups = pd.read_csv(src / '分组误差.csv')
    intervals = pd.read_csv(src / '主模型改进区间.csv')
    methods = ['持续性基线', '昨日同小时基线', '梯度提升树', '岭回归']
    data = {}
    metrics = []
    group_rows = []
    for h in [1, 6, 24]:
        d = pd.read_csv(src / '测试预测' / f'{h}小时测试预测.csv', parse_dates=['时间'])
        assert not d.duplicated(['时间', '站点']).any()
        target = f'未来{h}小时PM2.5'
        index = pd.MultiIndex.from_frame(d[['时间', '站点']])
        np.testing.assert_allclose(d[target], truth.loc[index, target], equal_nan=True, rtol=1e-06, atol=1e-05)
        assert d['时间'].ge('2016-07-01').all() and d['时间'].lt('2017-03-01').all()
        common = d['共同评估样本'].eq(1)
        mask = d[target].notna() & np.isfinite(d[methods]).all(axis=1)
        assert np.array_equal(common, mask)
        d = d.loc[common].copy()
        d['目标时间'] = d['时间'] + pd.Timedelta(hours=h)
        assert d['目标时间'].lt('2017-03-01').all()
        data[h] = d
        b = 测试_score(d[target], d['持续性基线'])
        for method in methods:
            s = 测试_score(d[target], d[method])
            r = original.loc[original['预测跨度_小时'].eq(h) & original['方法'].eq(method) & original['评估口径'].eq('共同样本')].iloc[0]
            assert r['样本数'] == len(d)
            for metric in s:
                assert np.isclose(s[metric], r[metric], rtol=1e-06, atol=1e-05)
            row = {'预测跨度_小时': h, '方法': method, '冻结主模型': method == '梯度提升树', '样本数': len(d), '共同样本覆盖率_%': r['覆盖率_%'], **s, '相对持续性基线MAE改善率_%': 100 * (1 - s['MAE'] / b['MAE']), '相对持续性基线RMSE改善率_%': 100 * (1 - s['RMSE'] / b['RMSE'])}
            if method == '梯度提升树':
                for metric in ['MAE', 'RMSE']:
                    ci = intervals.loc[intervals['预测跨度_小时'].eq(h) & intervals['指标'].eq(metric)].iloc[0]
                    assert np.isclose(row[f'相对持续性基线{metric}改善率_%'], ci['误差改善率_%'], atol=1e-05)
                    row[f'{metric}改善率95%下限_%'] = ci['95%区间下限_%']
                    row[f'{metric}改善率95%上限_%'] = ci['95%区间上限_%']
            metrics.append(row)
        for (kind, label), g in groups.loc[groups['预测跨度_小时'].eq(h)].groupby(['分组类型', '分组']):
            a = g.set_index('方法')
            base = a.loc['持续性基线']
            main = a.loc['梯度提升树']
            contrast = a.loc['岭回归']
            assert base['样本数'] == main['样本数'] == contrast['样本数']
            group_rows.append({'预测跨度_小时': h, '分组类型': kind, '分组': label, '样本数': int(main['样本数']), '持续性基线MAE': base['MAE'], '梯度提升树MAE': main['MAE'], '梯度提升树RMSE': main['RMSE'], '梯度提升树平均偏差': main['平均偏差'], '岭回归MAE': contrast['MAE'], '岭回归RMSE': contrast['RMSE'], '主模型相对基线MAE改善率_%': 100 * (1 - main['MAE'] / base['MAE'])})
    metric_table = pd.DataFrame(metrics)
    group_table = pd.DataFrame(group_rows)
    for h in [1, 6, 24]:
        for kind, g in group_table.loc[group_table['预测跨度_小时'].eq(h)].groupby('分组类型'):
            r = metric_table.loc[metric_table['预测跨度_小时'].eq(h) & metric_table['冻结主模型']].iloc[0]
            assert g['样本数'].sum() == r['样本数']
            assert np.isclose((g['梯度提升树MAE'] * g['样本数']).sum() / g['样本数'].sum(), r['MAE'], rtol=1e-06)
            assert np.isclose(np.sqrt((g['梯度提升树RMSE'] ** 2 * g['样本数']).sum() / g['样本数'].sum()), r['RMSE'], rtol=1e-06)
    shared = None
    for d in data.values():
        index = pd.MultiIndex.from_frame(d[['目标时间', '站点']])
        shared = index if shared is None else shared.intersection(index)
    same = []
    reference = None
    for h, d in data.items():
        a = d.set_index(['目标时间', '站点']).loc[shared]
        y = a[f'未来{h}小时PM2.5']
        if reference is None:
            reference = y.to_numpy()
        else:
            np.testing.assert_allclose(y, reference, rtol=1e-06, atol=1e-05)
        for method in ['持续性基线', '梯度提升树', '岭回归']:
            same.append({'预测跨度_小时': h, '方法': method, '样本数': len(a), **测试_score(y, a[method])})
    same = pd.DataFrame(same)
    for name in ['统计表', '图表']:
        (out / name).mkdir(parents=True, exist_ok=True)
    for table, name in [(metric_table, '最终指标'), (group_table, '分组表现'), (same, '同目标跨度对比')]:
        table.to_csv(out / '统计表' / f'{name}.csv', index=False, encoding='utf-8-sig', na_rep='NA', float_format='%.8f')
    font = Path('C:/Windows/Fonts/simhei.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=str(font)).get_name(), 'DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10})

    def picture(fig, name):
        fig.savefig(out / '图表' / f'{name}.png', dpi=180, bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        a = intervals.loc[intervals['指标'].eq(metric)].sort_values('预测跨度_小时')
        for i, (_, r) in enumerate(a.iterrows()):
            ax.hlines(i, r['95%区间下限_%'], r['95%区间上限_%'], color='#187f86', linewidth=3)
            ax.scatter(r['误差改善率_%'], i, color='#187f86')
            ax.text(r['误差改善率_%'], i + 0.13, f"{r['误差改善率_%']:.2f}%", ha='center', fontsize=9)
        ax.axvline(0, color='#777', linestyle='--')
        ax.set_yticks(range(3), ['1小时', '6小时', '24小时'])
        ax.set(title=metric, xlabel='相对持续性基线的误差改善率（%）', ylim=(-0.5, 2.5))
    fig.suptitle('梯度提升树独立测试：7日块重采样95%区间（1000次）')
    picture(fig, '主模型相对基线的改善')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        for method, color in [('持续性基线', '#c98b46'), ('梯度提升树', '#187f86'), ('岭回归', '#536aa2')]:
            a = same.loc[same['方法'].eq(method)].sort_values('预测跨度_小时')
            ax.plot(a['预测跨度_小时'], a[metric], marker='o', label=method, color=color)
        ax.set(xlabel='预测提前量（小时）', ylabel=f'{metric}（μg/m³）', title=metric, xticks=[1, 6, 24])
    axes[-1].legend()
    fig.suptitle(f'相同目标观测：{len(shared):,}条')
    picture(fig, '不同预测跨度')
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
    for ax, kind, column, title, cmap in [(axes[0], '站点', '主模型相对基线MAE改善率_%', '各站点MAE改善率（%）', 'RdBu'), (axes[1], '真实浓度区间', '梯度提升树平均偏差', '按真实浓度分组的平均偏差（μg/m³）', 'RdBu_r')]:
        p = group_table.loc[group_table['分组类型'].eq(kind)].pivot(index='分组', columns='预测跨度_小时', values=column)
        if kind == '真实浓度区间':
            p = p.reindex(['0≤值≤35', '35<值≤75', '75<值≤150', '值>150'])
        limit = max(np.abs(p.to_numpy()).max(), 1)
        im = ax.imshow(p, aspect='auto', cmap=cmap, vmin=-limit, vmax=limit)
        ax.set_xticks(range(3), ['1小时', '6小时', '24小时'])
        ax.set_yticks(range(len(p)), p.index)
        ax.set_title(title, fontsize=11)
        for i in range(len(p)):
            for j in range(3):
                ax.text(j, i, f'{p.iloc[i, j]:+.1f}', ha='center', va='center', fontsize=9, color='white' if abs(p.iloc[i, j]) > 0.6 * limit else '#222')
        fig.colorbar(im, ax=ax)
    fig.suptitle('梯度提升树分组表现：平均偏差＝预测－真实')
    picture(fig, '站点与浓度区间表现')
    print(metric_table.loc[metric_table['冻结主模型']].to_string(index=False))
    print('Checked: completed marker, test SHA256, all predictions, group reconciliation and same-target alignment.')

def main():
    parser=argparse.ArgumentParser(description='从已保存的预测结果生成统计表与图表，不训练模型')
    parser.add_argument('阶段',choices=['验证','消融','留站','测试','全部'],nargs='?',default='全部')
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--output',type=Path,help='分析输出根目录，默认分析结果')
    args=parser.parse_args()
    output=args.output or args.project_root/'分析结果'
    for stage,fn,src,dest in [
        ('验证',分析验证,'模型训练','验证结果分析'),
        ('消融',分析消融,'特征消融','消融结果分析'),
        ('留站',分析留站,'跨站点验证','跨站点结果分析'),
        ('测试',分析测试,'独立测试','最终结果分析')]:
        if args.阶段 in [stage,'全部']:
            print('分析：'+stage,flush=True)
            fn(argparse.Namespace(project_root=args.project_root,input=args.project_root/'分析结果'/src,output=output/dest))

if __name__=='__main__':
    main()
