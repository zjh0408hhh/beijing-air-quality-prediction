"""三模型滚动验证、特征消融、固定方案留站验证及独立测试。

时间边界、原始目标缺失和训练内预处理遵循数据处理.py中的约定。
为保护已经完成的实验，训练入口要求输出阶段目录为空；新复现使用独立项目目录。
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
import os
import math
import time
import joblib
from 结果分析 import 配对区间
BASE = Path(__file__).resolve().parent

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)

def read_json(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default

def digest_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        while (block := f.read(1024 * 1024)):
            digest.update(block)
    return digest.hexdigest()

def dataset_path(root, name):
    for suffix in ['.csv']:
        p = root / '建模数据' / (name + suffix)
        if p.exists():
            return p
    raise FileNotFoundError(f"找不到{name}.csv：{root / '建模数据'}")

def time_mask(frame, horizon, start, end):
    """同一小时的全部站点使用相同边界；目标也必须在该区间内。"""
    target = f'未来{horizon}小时PM2.5'
    target_time = frame['时间'] + pd.Timedelta(hours=horizon)
    return frame['时间'].ge(start) & frame['时间'].lt(end) & target_time.lt(end) & frame[target].notna()

def score(y, prediction):
    y = np.asarray(y, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if y.ndim != 1 or y.shape != prediction.shape or (not len(y)):
        raise ValueError('评估样本为空或预测维度不一致')
    if not (np.isfinite(y).all() and np.isfinite(prediction).all()):
        raise ValueError('评估数据存在缺失或无穷值')
    error = prediction - y
    absolute = float(np.abs(error).sum())
    square = float(np.square(error).sum())
    return {'样本数': len(y), 'MAE': absolute / len(y), 'RMSE': math.sqrt(square / len(y)), '绝对误差和': absolute, '平方误差和': square}

def write_table(path, rows):
    temp = path.with_name(path.name + '.tmp')
    pd.DataFrame(rows).to_csv(temp, index=False, encoding='utf-8-sig', float_format='%.8g')
    os.replace(temp, path)

def build_model(name, parameters, seed, workers):
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    if name == '岭回归':
        return Pipeline([('缺失填补', SimpleImputer(strategy='median', keep_empty_features=True)), ('标准化', StandardScaler()), ('回归', Ridge(**parameters))])
    if name == '随机森林':
        return Pipeline([('缺失填补', SimpleImputer(strategy='median', keep_empty_features=True)), ('回归', RandomForestRegressor(random_state=seed, n_jobs=workers, **parameters))])
    if name == '梯度提升树':
        return HistGradientBoostingRegressor(random_state=seed, early_stopping=False, **parameters)
    raise ValueError(f'未知模型：{name}')

def fit_model(model, x, y, workers):
    from joblib import parallel_backend
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=workers), parallel_backend('threading', n_jobs=workers):
        model.fit(x, y)

def predict_model(model, x, workers):
    from joblib import parallel_backend
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=workers), parallel_backend('threading', n_jobs=workers):
        predictions = np.asarray(model.predict(x), dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise ValueError('模型产生了非有限预测值')
    return np.maximum(predictions, 0)

def baseline_predictions(frame, horizon):
    lag = 24 - horizon
    daily_column = 'PM2.5_当前' if lag == 0 else f'PM2.5_滞后{lag}小时'
    return {'持续性基线': frame['PM2.5_当前'].to_numpy(dtype=float), '昨日同小时基线': frame[daily_column].to_numpy(dtype=float)}

def load_data(path, guide, start, end):
    features = guide.loc[guide['角色'].eq('特征'), '字段'].tolist()
    targets = guide.loc[guide['角色'].eq('目标'), '字段'].tolist()
    dtype = {c: 'float32' for c in features + targets}
    data = pd.read_csv(path, dtype=dtype, parse_dates=['时间'], encoding='utf-8-sig')
    required = ['时间', '站点'] + features + targets
    if list(data.columns) != required or len(features) != len(set(features)):
        raise ValueError(f'字段与特征说明不一致：{path.name}')
    if data.duplicated(['时间', '站点']).any() or data['时间'].isna().any():
        raise ValueError('数据存在重复站点小时或无效时间')
    if not (data['时间'].ge(start).all() and data['时间'].lt(end).all()):
        raise ValueError(f'{path.name}超出预设时间范围')
    if np.isinf(data[features].to_numpy()).any():
        raise ValueError('特征含无穷数值')
    for horizon in [1, 6, 24]:
        target = f'未来{horizon}小时PM2.5'
        if (data[target].dropna() < 0).any():
            raise ValueError('预测目标存在负浓度')
        data.loc[(data['时间'] + pd.Timedelta(hours=horizon)).ge(end), target] = np.nan
    return data.sort_values(['时间', '站点']).reset_index(drop=True)

def validate_config(config):
    if not config['预测跨度'] or not set(config['预测跨度']) <= {1, 6, 24}:
        raise ValueError('预测跨度只能选择1、6、24小时')
    if len(config['预测跨度']) != len(set(config['预测跨度'])):
        raise ValueError('预测跨度不能重复')
    if set(config['模型参数']) != {'岭回归', '随机森林', '梯度提升树'}:
        raise ValueError('配置应包含岭回归、随机森林和梯度提升树')
    if int(config['使用线程数']) < 1:
        raise ValueError('线程数必须为正数')
    folds = config['滚动验证区间']
    if not folds:
        raise ValueError('至少需要一个滚动验证区间')
    previous_end = pd.Timestamp('2013-03-03')
    for fold in folds:
        start, end = (pd.Timestamp(fold['开始']), pd.Timestamp(fold['结束']))
        if not previous_end <= start < end <= pd.Timestamp('2016-01-01'):
            raise ValueError('滚动验证区间必须按顺序、不重叠，且位于训练期内')
        previous_end = end
    for name, candidates in config['模型参数'].items():
        if not candidates or not all((isinstance(p, dict) for p in candidates)):
            raise ValueError(f'{name}的候选参数为空或格式不正确')
        for params in candidates:
            if {'n_jobs', 'random_state', 'early_stopping'} & set(params):
                raise ValueError('线程、种子和early_stopping由程序统一设置，不应写入候选参数')

def run_training(args, config, workers):
    import joblib
    import sklearn
    features_path = args.data / '特征说明.csv'
    guide = pd.read_csv(features_path, encoding='utf-8-sig')
    feature_names = guide.loc[guide['角色'].eq('特征'), '字段'].tolist()
    train_path = dataset_path(args.data, '训练集')
    validation_path = dataset_path(args.data, '验证集')
    say('核对训练和验证数据；测试集不会读取。')
    manifest = {'配置': config, '实际线程数': workers, '文件校验值': {p.name: digest_file(p) for p in [train_path, validation_path, features_path, Path(__file__)]}, '环境': {'Python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit-learn': sklearn.__version__, 'joblib': joblib.__version__}}
    fingerprint = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    output = args.output
    (output / '模型').mkdir(parents=True, exist_ok=True)
    (output / '验证预测').mkdir(exist_ok=True)
    atomic_json(output / '实验信息.json', manifest)
    completed = {}
    say(f'结果目录：{output}；已完成滚动任务{len(completed)}项。')
    train_start, train_end = (pd.Timestamp('2013-03-01'), pd.Timestamp('2016-01-01'))
    val_end = pd.Timestamp('2016-07-01')
    train = load_data(train_path, guide, train_start, train_end)
    validation = load_data(validation_path, guide, train_end, val_end)
    seed = int(config['随机种子'])
    tasks = sum((len(v) for v in config['模型参数'].values())) * len(config['滚动验证区间']) * len(config['预测跨度'])
    for horizon in config['预测跨度']:
        target = f'未来{horizon}小时PM2.5'
        for name, candidates in config['模型参数'].items():
            for number, parameters in enumerate(candidates, 1):
                for fold_number, fold in enumerate(config['滚动验证区间'], 1):
                    key = f'{horizon}|{name}|{number}|{fold_number}'
                    if key in completed:
                        continue
                    start, end = (pd.Timestamp(fold['开始']), pd.Timestamp(fold['结束']))
                    training_mask = time_mask(train, horizon, train_start, start)
                    validation_mask = time_mask(train, horizon, start, end)
                    if training_mask.sum() < 100 or validation_mask.sum() < 100:
                        raise ValueError('滚动验证区间中可用样本不足')
                    say(f'[{len(completed) + 1}/{tasks}] {horizon}小时 / {name} / 参数{number} / 第{fold_number}折')
                    began = time.perf_counter()
                    model = build_model(name, parameters, seed, workers)
                    fit_model(model, train.loc[training_mask, feature_names], train.loc[training_mask, target], workers)
                    predicted = predict_model(model, train.loc[validation_mask, feature_names], workers)
                    metrics = score(train.loc[validation_mask, target], predicted)
                    completed[key] = {'预测跨度_小时': horizon, '模型': name, '参数编号': number, '参数': json.dumps(parameters, ensure_ascii=False, sort_keys=True), '折数': fold_number, '验证开始': fold['开始'], '验证结束_不含': fold['结束'], '训练样本数': int(training_mask.sum()), **metrics, '耗时_秒': round(time.perf_counter() - began, 2)}
                    write_table(output / '滚动验证明细.csv', list(completed.values()))
                    say(f"已保存：MAE={metrics['MAE']:.3f}，RMSE={metrics['RMSE']:.3f}")
                    del model
    details = pd.DataFrame(completed.values())
    write_table(output / '滚动验证明细.csv', list(completed.values()))
    summary_rows = []
    best = {}
    for (horizon, name, number), group in details.groupby(['预测跨度_小时', '模型', '参数编号'], sort=True):
        n = int(group['样本数'].sum())
        summary_rows.append({'预测跨度_小时': int(horizon), '模型': name, '参数编号': int(number), '参数': group['参数'].iloc[0], '验证样本数': n, 'MAE': float(group['绝对误差和'].sum() / n), 'RMSE': float(math.sqrt(group['平方误差和'].sum() / n))})
    summary = pd.DataFrame(summary_rows).sort_values(['预测跨度_小时', '模型', 'MAE', 'RMSE', '参数编号'])
    write_table(output / '滚动验证比较.csv', summary.to_dict('records'))
    for (horizon, name), group in summary.groupby(['预测跨度_小时', '模型']):
        best[int(horizon), name] = group.iloc[0]
    comparisons = []
    recommendations = []
    for horizon in config['预测跨度']:
        target = f'未来{horizon}小时PM2.5'
        train_mask = time_mask(train, horizon, train_start, train_end)
        valid_target = time_mask(validation, horizon, train_end, val_end).to_numpy()
        truth = validation[target].to_numpy(dtype=float)
        predictions = baseline_predictions(validation, horizon)
        common = valid_target.copy()
        for values in predictions.values():
            common &= np.isfinite(values)
        if not common.any():
            raise ValueError('基线与模型没有共同可评估样本')
        for name in config['模型参数']:
            row = best[horizon, name]
            parameters = json.loads(row['参数'])
            say(f'训练最终候选：{horizon}小时 / {name}，参数={parameters}')
            model = build_model(name, parameters, seed, workers)
            fit_model(model, train.loc[train_mask, feature_names], train.loc[train_mask, target], workers)
            predictions[name] = predict_model(model, validation[feature_names], workers)
            del model
        horizon_rows = []
        for name, values in predictions.items():
            for label, mask in [('共同样本', common), ('各自有效样本', valid_target & np.isfinite(values))]:
                metrics = score(truth[mask], values[mask])
                horizon_rows.append({'预测跨度_小时': horizon, '方法': name, '评估口径': label, '有效目标总数': int(valid_target.sum()), '覆盖率': float(mask.sum() / valid_target.sum()), **{k: v for k, v in metrics.items() if k not in ['绝对误差和', '平方误差和']}})
        comparisons.extend(horizon_rows)
        common_rows = [r for r in horizon_rows if r['评估口径'] == '共同样本']
        machine_rows = [r for r in common_rows if r['方法'] in config['模型参数']]
        selected = min(machine_rows, key=lambda r: (r['MAE'], r['RMSE']))
        persistent = next((r['MAE'] for r in common_rows if r['方法'] == '持续性基线'))
        daily = next((r['MAE'] for r in common_rows if r['方法'] == '昨日同小时基线'))
        recommendations.append({'预测跨度_小时': horizon, '最佳机器学习模型': selected['方法'], '共同样本数': selected['样本数'], 'MAE': selected['MAE'], 'RMSE': selected['RMSE'], '相对持续性基线MAE改善率': (persistent - selected['MAE']) / persistent if persistent else float('nan'), '相对昨日基线MAE改善率': (daily - selected['MAE']) / daily if daily else float('nan')})
        prediction_table = validation[['时间', '站点', target]].copy()
        prediction_table['共同评估样本'] = common.astype('int8')
        for name, values in predictions.items():
            prediction_table[name] = values
        prediction_table.to_csv(output / '验证预测' / f'{horizon}小时验证预测.csv', index=False, encoding='utf-8-sig', na_rep='NA', float_format='%.8g', compression=None)
        write_table(output / '验证集比较.csv', comparisons)
        write_table(output / '模型选择.csv', recommendations)
        say(f"{horizon}小时验证完成；最佳机器学习模型：{selected['方法']}，MAE={selected['MAE']:.3f}")
    say('训练与验证完成。测试集尚未使用。')

def inspect_project(project, config):
    import joblib, sklearn
    root = project / '分析结果/模型训练'
    manifest = read_json(root / '实验信息.json')
    guide_path = project / '数据/特征说明.csv'
    guide = pd.read_csv(guide_path, encoding='utf-8-sig')
    features = guide.loc[guide['角色'].eq('特征'), '字段'].tolist()
    paths = [guide_path, dataset_path(project / '数据', '训练集'), dataset_path(project / '数据', '验证集')]
    hashes = manifest['文件校验值']
    for p in paths:
        if digest_file(p) != hashes.get(p.name):
            raise ValueError(f'{p.name}与基准实验数据不一致')
    tasks = []
    deleted = []
    for scheme in config['方案']:
        kept, removed = selected_features(features, scheme['名称'])
        deleted.extend(({'方案': scheme['名称'], '删除特征': f} for f in removed))
        for name in scheme['模型']:
            for h in config['预测跨度']:
                tasks.append({'键': f"{h}|{name}|{scheme['名称']}", '预测跨度_小时': h, '模型': name, '方案': scheme['名称'], '特征': kept})
    cv = pd.read_csv(root / '滚动验证比较.csv')
    methods = [m for m in ['岭回归', '随机森林', '梯度提升树'] if any((t['模型'] == m for t in tasks))]
    parameters = {}
    for h in config['预测跨度']:
        for name in methods:
            g = cv.loc[cv['预测跨度_小时'].eq(h) & cv['模型'].eq(name)].sort_values(['MAE', 'RMSE', '参数编号'])
            parameters[h, name] = json.loads(g.iloc[0]['参数'])
    versions = {'numpy': np.__version__, 'pandas': pd.__version__, 'scikit-learn': sklearn.__version__, 'joblib': joblib.__version__}
    artifacts = {p.name: digest_file(p) for p in [root / '滚动验证比较.csv', root / '验证集比较.csv']}
    for h in config['预测跨度']:
        p = root / '验证预测' / f'{h}小时验证预测.csv'
        artifacts[p.name] = digest_file(p)
    return {'root': root, 'manifest': manifest, 'guide': guide, 'features': features, 'paths': paths, 'parameters': parameters, 'tasks': tasks, 'deleted': deleted, 'methods': methods, 'versions': versions, '基准文件校验值': artifacts}

def selected_features(features, scheme):
    if scheme == '去掉气象特征':
        prefixes = ('TEMP_', 'PRES_', 'DEWP_', 'RAIN_', 'WSPM_', '风向_')
        removed = [f for f in features if f.startswith(prefixes)]
    elif scheme == '去掉其他污染物':
        removed = [f for f in features if f.startswith(('PM10_', 'SO2_', 'NO2_', 'CO_', 'O3_'))]
    elif scheme == '去掉时间趋势':
        removed = [f for f in features if f == '距起点天数']
    else:
        raise ValueError('未知消融方案：' + scheme)
    kept = [f for f in features if f not in removed]
    if not removed or not kept:
        raise ValueError('消融特征组为空或删除了全部特征')
    return (kept, removed)

def result_row(h, name, scheme, features, truth, prediction, mask, full, base):
    s = score(truth[mask], prediction[mask])
    error = prediction[mask] - truth[mask]
    return {'预测跨度_小时': h, '模型': name, '方案': scheme, '特征数': len(features), '样本数': s['样本数'], 'MAE': s['MAE'], 'RMSE': s['RMSE'], '平均偏差': float(error.mean()), '相对完整特征MAE改善率_%': 100 * (full['MAE'] - s['MAE']) / full['MAE'], '相对完整特征RMSE改善率_%': 100 * (full['RMSE'] - s['RMSE']) / full['RMSE'], '相对持续性基线MAE改善率_%': 100 * (base['MAE'] - s['MAE']) / base['MAE']}

def draw_results(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path('C:/Windows/Fonts/simhei.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=str(font)).get_name(), 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    table = pd.DataFrame(rows)
    for name, g in table.groupby('模型'):
        schemes = list(dict.fromkeys(g['方案']))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
        for ax, metric in zip(axes, ['MAE', 'RMSE']):
            for scheme in schemes:
                t = g.loc[g['方案'].eq(scheme)].sort_values('预测跨度_小时')
                ax.plot(t['预测跨度_小时'], t[metric], marker='o', label=scheme)
            ax.set(xlabel='预测提前量（小时）', ylabel=f'{metric}（μg/m³）', title=metric, xticks=sorted(g['预测跨度_小时'].unique()))
        axes[-1].legend(fontsize=9)
        fig.suptitle(name + '：固定参数的特征消融（相同验证样本）')
        fig.savefig(output / f'{name}消融对比.png', dpi=180, bbox_inches='tight')
        plt.close(fig)

def run_ablation(args, config):
    import joblib, sklearn
    say('检查原实验、数据与参数；不会读取测试集。')
    context = inspect_project(args.project_root, config)
    features = context['features']
    tasks = context['tasks']
    if args.check:
        seed = context['manifest']['配置']['随机种子']
        for task in tasks:
            build_model(task['模型'], context['parameters'][task['预测跨度_小时'], task['模型']], seed, 1)
        say(f'检查通过：复用完整特征结果，新增{len(tasks)}项训练；未启动训练。')
        return
    import matplotlib
    identity = {'配置': config, '原实验': '模型训练', '原实验信息': context['manifest'], '基准文件校验值': context['基准文件校验值'], '源代码校验值': {p.name: digest_file(p) for p in [Path(__file__)]}, '环境': {**context['versions'], 'matplotlib': matplotlib.__version__}}
    fingerprint = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    output = args.output
    for folder in ['模型', '验证预测', '图表']:
        (output / folder).mkdir(parents=True, exist_ok=True)
    atomic_json(output / '实验信息.json', identity)
    write_table(output / '删除特征.csv', context['deleted'])
    start, end, val_end = (pd.Timestamp('2013-03-01'), pd.Timestamp('2016-01-01'), pd.Timestamp('2016-07-01'))
    train = load_data(context['paths'][1], context['guide'], start, end)
    validation = load_data(context['paths'][2], context['guide'], end, val_end)
    root = context['root']
    baseline = {}
    predictions = {}
    masks = {}
    rows = []
    original = pd.read_csv(root / '验证集比较.csv')
    for h in config['预测跨度']:
        p = root / '验证预测' / f'{h}小时验证预测.csv'
        d = pd.read_csv(p, parse_dates=['时间']).set_index(['时间', '站点'])
        d = d.loc[pd.MultiIndex.from_frame(validation[['时间', '站点']])].reset_index()
        target = f'未来{h}小时PM2.5'
        truth = validation[target].to_numpy(dtype=float)
        np.testing.assert_allclose(truth, d[target], rtol=1e-06, atol=1e-05, equal_nan=True)
        mask = d['共同评估样本'].eq(1).to_numpy()
        if not np.isfinite(truth[mask]).all():
            raise ValueError('基准共同样本包含无效目标')
        masks[h] = mask
        baseline[h] = {}
        predictions[h] = validation[['时间', '站点', target]].copy()
        predictions[h]['共同评估样本'] = mask.astype('int8')
        predictions[h]['持续性基线'] = d['持续性基线'].to_numpy()
        base = score(truth[mask], d['持续性基线'].to_numpy()[mask])
        for name in context['methods']:
            pred = d[name].to_numpy(dtype=float)
            s = score(truth[mask], pred[mask])
            reference = original.loc[original['预测跨度_小时'].eq(h) & original['方法'].eq(name) & original['评估口径'].eq('共同样本')].iloc[0]
            if not np.isclose(s['MAE'], reference['MAE'], rtol=1e-06):
                raise ValueError('基准预测与原评估结果不一致')
            baseline[h][name] = s
            predictions[h][name + '_完整特征'] = pred
            rows.append(result_row(h, name, '完整特征', features, truth, pred, mask, s, base))
    workers = min(config['使用线程数'], os.cpu_count() or 1)
    seed = context['manifest']['配置']['随机种子']
    say('按固定方案依次计算各项实验。')
    for number, task in enumerate(tasks, 1):
        h, name, scheme = (task['预测跨度_小时'], task['模型'], task['方案'])
        kept = task['特征']
        key = task['键']
        target = f'未来{h}小时PM2.5'
        params = context['parameters'][h, name]
        say(f'[{number}/{len(tasks)}] {h}小时/{name}/{scheme}，保留{len(kept)}个特征')
        fit_mask = time_mask(train, h, start, end)
        model = build_model(name, params, seed, workers)
        fit_model(model, train.loc[fit_mask, kept], train.loc[fit_mask, target], workers)
        pred = predict_model(model, validation[kept], workers)
        del model
        truth = validation[target].to_numpy(dtype=float)
        mask = masks[h]
        base = score(truth[mask], predictions[h]['持续性基线'].to_numpy()[mask])
        row = result_row(h, name, scheme, kept, truth, pred, mask, baseline[h][name], base)
        rows.append(row)
        predictions[h][name + '_' + scheme] = pred
        write_table(output / '消融对比.csv', rows)
        predictions[h].to_csv(output / '验证预测' / f'{h}小时消融预测.csv', index=False, encoding='utf-8-sig', na_rep='NA', float_format='%.8g', compression=None)
        say(f"已保存：MAE={row['MAE']:.3f}，RMSE={row['RMSE']:.3f}")
    write_table(output / '消融对比.csv', rows)
    for h, d in predictions.items():
        d.to_csv(output / '验证预测' / f'{h}小时消融预测.csv', index=False, encoding='utf-8-sig', na_rep='NA', float_format='%.8g', compression=None)
    draw_results(rows, output / '图表')
    say('消融训练与验证完成。测试集尚未使用。')

def spatial_prepare(project, config):
    context = inspect_project(project, {'预测跨度': config['预测跨度'], '方案': [{'名称': '去掉时间趋势', '模型': list(config['模型参数'])}]})
    kept = [f for f in context['features'] if f not in config['删除特征']]
    if len(kept) != 116:
        raise ValueError('留站验证需要116个特征')
    for h in config['预测跨度']:
        for name, params in config['模型参数'].items():
            if context['parameters'][h, name] != params:
                raise ValueError('固定参数与滚动验证选定参数不同')
    actual = pd.read_csv(context['paths'][1], usecols=['站点'])['站点'].unique()
    if not set(config['留出站点']) <= set(actual):
        raise ValueError('留出站点不在训练数据中')
    source = project / '分析结果/特征消融'
    reference_hashes = {f'{h}小时消融预测.csv': digest_file(source / '验证预测' / f'{h}小时消融预测.csv') for h in config['预测跨度']}
    tasks = [{'留出站点': site, '预测跨度_小时': h, '模型': name} for site in config['留出站点'] for h in config['预测跨度'] for name in config['模型参数']]
    return (context, kept, source, reference_hashes, tasks)

def masks(train, validation, site, h):
    fit = time_mask(train, h, pd.Timestamp('2013-03-01'), pd.Timestamp('2016-01-01')) & train['站点'].ne(site)
    evaluate = time_mask(validation, h, pd.Timestamp('2016-01-01'), pd.Timestamp('2016-07-01')) & validation['站点'].eq(site)
    return (fit, evaluate)

def summarize(rows):
    table = pd.DataFrame(rows)
    result = []
    for (h, name), g in table.groupby(['预测跨度_小时', '模型'], sort=True):
        n = g['样本数'].sum()
        weighted = lambda col: float((g[col] * g['样本数']).sum() / n)
        mae = weighted('留站MAE')
        full = weighted('参与训练参考MAE')
        base = weighted('持续性基线MAE')
        result.append({'预测跨度_小时': h, '模型': name, '已完成留站数': g['留出站点'].nunique(), '样本数': int(n), '留站MAE': mae, '留站RMSE': float(np.sqrt(weighted_square(g, '留站RMSE', n))), '站点等权MAE': float(g['留站MAE'].mean()), '留站平均偏差': weighted('留站平均偏差'), '参与训练参考MAE': full, '参与训练参考RMSE': float(np.sqrt(weighted_square(g, '参与训练参考RMSE', n))), '持续性基线MAE': base, '持续性基线RMSE': float(np.sqrt(weighted_square(g, '持续性基线RMSE', n))), '昨日同小时基线MAE': weighted('昨日同小时基线MAE'), '相对参与训练参考MAE增加率_%': 100 * (mae / full - 1), '相对持续性基线MAE改善率_%': 100 * (1 - mae / base)})
    return result

def weighted_square(g, column, n):
    return float((g[column] ** 2 * g['样本数']).sum() / n)

def draw_spatial(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path('C:/Windows/Fonts/simhei.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=str(font)).get_name(), 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    table = pd.DataFrame(rows)
    names = list(table['模型'].unique())
    fig, axes = plt.subplots(1, len(names), figsize=(11, 6), squeeze=False, layout='constrained')
    for ax, name in zip(axes[0], names):
        p = table.loc[table['模型'].eq(name)].pivot(index='留出站点', columns='预测跨度_小时', values='留站MAE')
        image = ax.imshow(p, aspect='auto', cmap='YlOrRd')
        ax.set_xticks(range(len(p.columns)), [f'{h}小时' for h in p.columns])
        ax.set_yticks(range(len(p)), p.index)
        for i in range(len(p)):
            for j in range(len(p.columns)):
                ax.text(j, i, f'{p.iloc[i, j]:.1f}', ha='center', va='center', fontsize=9)
        ax.set_title(name)
        fig.colorbar(image, ax=ax, label='留站MAE（μg/m³）')
    fig.savefig(output / '各站点泛化误差.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    summary = pd.DataFrame(summarize(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    labels = [f'{r.模型}\n{r.预测跨度_小时}小时' for r in summary.itertuples()]
    x = np.arange(len(summary))
    for ax, metric in zip(axes, ['MAE', 'RMSE']):
        for offset, column, label, color in [(-0.25, '持续性基线' + metric, '持续性基线', '#c98a46'), (0, '参与训练参考' + metric, '参与训练参考', '#9ca3ad'), (0.25, '留站' + metric, '留站模型', '#187f86')]:
            ax.bar(x + offset, summary[column], width=0.25, label=label, color=color)
        ax.set_xticks(x, labels, rotation=25, ha='right')
        ax.set_title(metric)
        ax.set_ylabel('μg/m³')
    axes[-1].legend(fontsize=9)
    fig.savefig(output / '总体泛化对比.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

def run_spatial(args, config):
    import joblib, matplotlib
    say('检查既有方案和数据；本实验不读取测试集。')
    context, features, source, reference_hashes, tasks = spatial_prepare(args.project_root, config)
    seed = context['manifest']['配置']['随机种子']
    if args.check:
        for name, params in config['模型参数'].items():
            build_model(name, params, seed, 1)
        say(f"检查通过：{len(config['留出站点'])}站 × {len(config['预测跨度'])}跨度 × 2模型 = {len(tasks)}项；未启动训练。")
        return
    identity = {'配置': config, '原实验信息': context['manifest'], '参考消融预测校验值': reference_hashes, '环境': {**context['versions'], 'matplotlib': matplotlib.__version__}, '代码校验值': {p.name: digest_file(p) for p in [Path(__file__)]}}
    fingerprint = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    output = args.output
    for name in ['模型', '验证预测', '图表']:
        (output / name).mkdir(parents=True, exist_ok=True)
    atomic_json(output / '实验信息.json', identity)
    guide = context['guide']
    train = load_data(context['paths'][1], guide, pd.Timestamp('2013-03-01'), pd.Timestamp('2016-01-01'))
    validation = load_data(context['paths'][2], guide, pd.Timestamp('2016-01-01'), pd.Timestamp('2016-07-01'))
    references = {}
    for h in config['预测跨度']:
        path = source / '验证预测' / f'{h}小时消融预测.csv'
        d = pd.read_csv(path, parse_dates=['时间']).set_index(['时间', '站点'])
        d = d.loc[pd.MultiIndex.from_frame(validation[['时间', '站点']])].reset_index()
        np.testing.assert_allclose(d[f'未来{h}小时PM2.5'], validation[f'未来{h}小时PM2.5'], equal_nan=True, rtol=1e-06, atol=1e-05)
        references[h] = d
    workers = min(config['使用线程数'], os.cpu_count() or 1)
    rows = []
    predictions = {}
    say('按固定方案依次计算各项实验。')
    for number, task in enumerate(tasks, 1):
        site, h, name = (task['留出站点'], task['预测跨度_小时'], task['模型'])
        target = f'未来{h}小时PM2.5'
        key = f'{site}|{h}|{name}'
        fit, evaluate = masks(train, validation, site, h)
        assert not train.loc[fit, '站点'].eq(site).any()
        if fit.sum() < 100 or evaluate.sum() < 100:
            raise ValueError('可用训练或留站评估样本不足')
        site_mask = validation['站点'].eq(site)
        subset = validation.loc[site_mask].copy()
        reference = references[h].loc[site_mask].copy()
        y = subset[target].to_numpy(dtype=float)
        mask = reference['共同评估样本'].eq(1).to_numpy() & evaluate.loc[site_mask].to_numpy()
        baseline = baseline_predictions(subset, h)
        assert np.isfinite(y[mask]).all() and all((np.isfinite(p[mask]).all() for p in baseline.values()))
        say(f"[{number}/{len(tasks)}] 留出{site}/{h}小时/{name}，仅使用其余{train.loc[fit, '站点'].nunique()}站拟合")
        model = build_model(name, config['模型参数'][name], seed, workers)
        fit_model(model, train.loc[fit, features], train.loc[fit, target], workers)
        pred = predict_model(model, subset[features], workers)
        del model
        m = score(y[mask], pred[mask])
        full = score(y[mask], reference[name + '_去掉时间趋势'].to_numpy()[mask])
        b = score(y[mask], baseline['持续性基线'][mask])
        daily = score(y[mask], baseline['昨日同小时基线'][mask])
        row = {'留出站点': site, '预测跨度_小时': h, '模型': name, '特征数': len(features), '拟合站点数': int(train.loc[fit, '站点'].nunique()), '训练样本数': int(fit.sum()), '可评估目标数': int(evaluate.sum()), '样本数': m['样本数'], '覆盖率_%': 100 * m['样本数'] / evaluate.sum(), '留站MAE': m['MAE'], '留站RMSE': m['RMSE'], '留站平均偏差': float((pred[mask] - y[mask]).mean()), '参与训练参考MAE': full['MAE'], '参与训练参考RMSE': full['RMSE'], '持续性基线MAE': b['MAE'], '持续性基线RMSE': b['RMSE'], '昨日同小时基线MAE': daily['MAE'], '相对参与训练参考MAE增加率_%': 100 * (m['MAE'] / full['MAE'] - 1), '相对持续性基线MAE改善率_%': 100 * (1 - m['MAE'] / b['MAE'])}
        rows.append(row)
        if (site, h) not in predictions:
            frame = subset[['时间', '站点', target]].copy()
            frame['共同评估样本'] = mask.astype('int8')
            for label, values in baseline.items():
                frame[label] = values
            for label in config['模型参数']:
                frame[label + '_参与训练参考'] = reference[label + '_去掉时间趋势'].to_numpy()
            predictions[site, h] = frame
        frame = predictions[site, h]
        frame[name + '_留站'] = pred
        frame.to_csv(output / '验证预测' / f'{site}_{h}小时.csv', index=False, encoding='utf-8-sig', na_rep='NA', float_format='%.8g', compression=None)
        write_table(output / '站点对比.csv', rows)
        write_table(output / '总体对比.csv', summarize(rows))
        say(f"已保存：留站MAE={m['MAE']:.3f}，RMSE={m['RMSE']:.3f}；参与训练参考MAE={full['MAE']:.3f}")
    draw_spatial(rows, output / '图表')
    say('跨站点训练与验证完成。测试集尚未使用。')

def final_prepare(project, config):
    plan = config['最终方案']
    if plan['主指标'] != 'MAE' or plan['删除特征'] != ['距起点天数'] or plan['特征数'] != 116:
        raise ValueError('冻结特征或主指标与既定方案不一致')
    names = [plan['主模型']['名称'], plan['对照模型']['名称']]
    if names != ['梯度提升树', '岭回归']:
        raise ValueError('冻结主模型或对照模型不一致')
    if (plan['最终训练开始'], plan['最终训练截止_不含'], plan['测试开始'], plan['测试截止_不含']) != ('2013-03-01', '2016-07-01', '2016-07-01', '2017-03-01'):
        raise ValueError('冻结时间边界与项目原划分不一致')
    context = inspect_project(project, {'基准实验': '模型训练', '预测跨度': plan['预测跨度'], '使用线程数': config['使用线程数'], '方案': [{'名称': '去掉时间趋势', '模型': names}]})
    features = [f for f in context['features'] if f not in plan['删除特征']]
    if len(features) != 116:
        raise ValueError('特征数应为116')
    parameters = {item['名称']: item['参数'] for item in [plan['主模型'], plan['对照模型']]}
    for h in plan['预测跨度']:
        for name in names:
            if parameters[name] != context['parameters'][h, name]:
                raise ValueError('冻结参数与原验证阶段参数不一致')
    test_path = dataset_path(project / '数据', '测试集')
    return (context, plan, features, parameters, test_path, hashlib.sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True).encode()).hexdigest())

def train_mask(combined, h, start, end):
    return time_mask(combined, h, pd.Timestamp(start), pd.Timestamp(end))

def evaluated_rows(y, predictions, common, h, valid):
    rows = []
    for name, p in predictions.items():
        for scope, mask in [('共同样本', common), ('各自有效样本', valid & np.isfinite(p))]:
            s = score(y[mask], p[mask])
            error = p[mask] - y[mask]
            rows.append({'预测跨度_小时': h, '方法': name, '评估口径': scope, '有效目标总数': int(valid.sum()), '样本数': s['样本数'], '覆盖率_%': 100 * s['样本数'] / valid.sum(), 'MAE': s['MAE'], 'RMSE': s['RMSE'], '平均偏差': float(error.mean()), '绝对误差中位数': float(np.median(np.abs(error))), '绝对误差90%分位数': float(np.quantile(np.abs(error), 0.9))})
    return rows

def draw_final(tables, predictions, grouped, output, start, primary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path('C:/Windows/Fonts/simhei.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=str(font)).get_name(), 'DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10})
    horizons = sorted(predictions)
    methods = ['持续性基线', '昨日同小时基线', '岭回归', '梯度提升树']
    fig, axes = plt.subplots(2, len(horizons), figsize=(13, 7), squeeze=False, layout='constrained')
    t = pd.DataFrame(tables)
    for j, h in enumerate(horizons):
        a = t.loc[t['预测跨度_小时'].eq(h) & t['评估口径'].eq('共同样本')].set_index('方法').loc[methods]
        for i, metric in enumerate(['MAE', 'RMSE']):
            ax = axes[i, j]
            bars = ax.bar(range(4), a[metric], color=['#c98b46', '#a6aab0', '#536aa2', '#187f86'])
            ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
            ax.set_xticks(range(4), methods, rotation=30, ha='right')
            ax.set(title=f'{h}小时 · {metric}', ylabel='μg/m³', ylim=(0, a[metric].max() * 1.2))
    fig.suptitle('固定方案独立测试：各跨度内部使用相同样本')
    fig.savefig(output / '测试误差对比.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(len(horizons), 1, figsize=(12, 9), squeeze=False, sharex=True, layout='constrained')
    for ax, h in zip(axes[:, 0], horizons):
        d = predictions[h].copy()
        d['目标时间'] = d['时间'] + pd.Timedelta(hours=h)
        a = d.loc[d['站点'].eq('奥体中心') & d['目标时间'].ge(start + pd.Timedelta(days=7)) & d['目标时间'].lt(start + pd.Timedelta(days=14))]
        ax.plot(a['目标时间'], a[f'未来{h}小时PM2.5'], color='#333', label='真实值', linewidth=1.3)
        ax.plot(a['目标时间'], a[primary], color='#187f86', label=primary, linewidth=1)
        ax.plot(a['目标时间'], a['岭回归'], color='#536aa2', label='岭回归', linewidth=0.9)
        ax.plot(a['目标时间'], a['持续性基线'], color='#c98b46', label='持续性基线', linestyle='--', linewidth=0.9)
        ax.set(title=f'奥体中心 · 提前{h}小时预测', ylabel='PM2.5（μg/m³）')
    axes[0, 0].legend(ncol=4, fontsize=9)
    axes[-1, 0].set_xlabel('目标时间')
    fig.savefig(output / '测试预测曲线.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    g = pd.DataFrame(grouped)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout='constrained')
    for ax, name in zip(axes, ['梯度提升树', '岭回归']):
        p = g.loc[g['分组类型'].eq('站点') & g['方法'].eq(name)].pivot(index='分组', columns='预测跨度_小时', values='MAE')
        im = ax.imshow(p, aspect='auto', cmap='YlOrRd')
        ax.set_title(name)
        ax.set_xticks(range(len(p.columns)), [f'{h}小时' for h in p.columns])
        ax.set_yticks(range(len(p)), p.index)
        for i in range(len(p)):
            for j in range(len(p.columns)):
                ax.text(j, i, f'{p.iloc[i, j]:.1f}', ha='center', va='center', fontsize=8, color='white' if p.iloc[i, j] > p.to_numpy().min() + 0.7 * np.ptp(p.to_numpy()) else '#222')
        fig.colorbar(im, ax=ax, label='测试MAE（μg/m³）')
    fig.savefig(output / '各站点测试误差.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

def run_final(args, config):
    import joblib, matplotlib
    say('核对冻结方案和训练数据；尚未读取测试集。')
    context, plan, features, parameters, test_path, plan_hash = final_prepare(args.project_root, config)
    seed = context['manifest']['配置']['随机种子']
    names = [plan['主模型']['名称'], plan['对照模型']['名称']]
    tasks = [(h, name) for h in plan['预测跨度'] for name in names]
    if args.check:
        for h, name in tasks:
            build_model(name, parameters[name], seed, 1)
        say(f'检查通过：{len(tasks)}项最终训练；没有拟合模型或打开测试集。')
        return
    identity = {'冻结方案': plan, '方案校验值': plan_hash, '配置': config, '原实验信息': context['manifest'], '代码校验值': {p.name: digest_file(p) for p in [Path(__file__)]}, '环境': {**context['versions'], 'matplotlib': matplotlib.__version__}}
    fingerprint = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    output = args.output
    for folder in ['测试预测', '图表']:
        (output / folder).mkdir(parents=True, exist_ok=True)
    models_dir = args.project_root / '模型'
    models_dir.mkdir(parents=True, exist_ok=True)
    if (output / '完成标记.json').exists():
        say('本方案的独立测试已完成，请查看已有结果；不重复训练或评估。')
        return
    atomic_json(output / '实验信息.json', identity)
    cutoff = pd.Timestamp(plan['最终训练截止_不含'])
    test_end = pd.Timestamp(plan['测试截止_不含'])
    train = load_data(context['paths'][1], context['guide'], pd.Timestamp('2013-03-01'), pd.Timestamp('2016-01-01'))
    validation = load_data(context['paths'][2], context['guide'], pd.Timestamp('2016-01-01'), cutoff)
    combined = pd.concat([train, validation], ignore_index=True).sort_values(['时间', '站点']).reset_index(drop=True)
    assert combined['时间'].lt(cutoff).all() and (not combined.duplicated(['时间', '站点']).any())
    workers = min(config['使用线程数'], os.cpu_count() or 1)
    records = []
    for number, (h, name) in enumerate(tasks, 1):
        target = f'未来{h}小时PM2.5'
        mask = train_mask(combined, h, plan['最终训练开始'], plan['最终训练截止_不含'])
        if mask.sum() < 100:
            raise ValueError('最终训练样本不足')
        path = models_dir / f'{name}_{h}小时.joblib'
        if path.exists():
            b = joblib.load(path)
            if b['实验标识'] != fingerprint or b['特征'] != features or b['预测跨度_小时'] != h or (b['模型名称'] != name):
                raise ValueError('已保存最终模型与冻结方案不一致')
            del b
            say(f'[{number}/{len(tasks)}] 复用已保存最终模型：{h}小时/{name}')
        else:
            say(f'[{number}/{len(tasks)}] 最终训练：{h}小时/{name}，{int(mask.sum())}条样本')
            model = build_model(name, parameters[name], seed, workers)
            fit_model(model, combined.loc[mask, features], combined.loc[mask, target], workers)
            temp = path.with_name(path.name + '.tmp')
            joblib.dump({'模型': model, '模型名称': name, '特征': features, '预测跨度_小时': h, '参数': parameters[name], '实验标识': fingerprint, '训练截止_不含': str(cutoff), '预测非负截断': True}, temp, compress=0)
            os.replace(temp, path)
            del model
        records.append({'预测跨度_小时': h, '模型': name, '特征数': len(features), '训练样本数': int(mask.sum()), '训练站点数': int(combined.loc[mask, '站点'].nunique()), '训练截止_不含': str(cutoff)})
        write_table(output / '最终训练记录.csv', records)
        say('已保存最终模型；测试集尚未读取。')
    del train, validation, combined
    say(f'{len(tasks)}个最终模型已就绪；现在开始独立测试，不再调整模型。')
    test_hash = digest_file(test_path)
    guard = output / '测试数据校验.json'
    if guard.exists() and json.loads(guard.read_text(encoding='utf-8'))['SHA256'] != test_hash:
        raise ValueError('测试数据在运行期间发生改变，不能混合不同测试结果')
    atomic_json(guard, {'文件': test_path.name, 'SHA256': test_hash})
    test = load_data(test_path, context['guide'], cutoff, test_end)
    metric_rows = []
    grouped = []
    predictions = {}
    intervals = []
    for h in plan['预测跨度']:
        target = f'未来{h}小时PM2.5'
        truth = test[target].to_numpy(dtype=float)
        valid = time_mask(test, h, cutoff, test_end).to_numpy()
        pred = baseline_predictions(test, h)
        common = valid.copy()
        for p in pred.values():
            common &= np.isfinite(p)
        if not common.any():
            raise ValueError('测试集没有共同可评估样本')
        for name in names:
            bundle = joblib.load(models_dir / f'{name}_{h}小时.joblib')
            pred[name] = predict_model(bundle['模型'], test[features], workers)
        metric_rows.extend(evaluated_rows(truth, pred, common, h, valid))
        frame = test[['时间', '站点', target]].copy()
        frame['共同评估样本'] = common.astype('int8')
        for name, p in pred.items():
            frame[name] = p
        frame.to_csv(output / '测试预测' / f'{h}小时测试预测.csv', index=False, encoding='utf-8-sig', na_rep='NA', float_format='%.8g', compression=None)
        predictions[h] = frame
        d = frame.loc[common].copy()
        d['目标月份'] = (d['时间'] + pd.Timedelta(hours=h)).dt.to_period('M').astype(str)
        d['真实浓度区间'] = pd.cut(d[target], [0, 35, 75, 150, np.inf], labels=['0≤值≤35', '35<值≤75', '75<值≤150', '值>150'], include_lowest=True)
        for column in ['站点', '目标月份', '真实浓度区间']:
            for key, g in d.groupby(column, observed=True):
                for name in names + ['持续性基线']:
                    s = score(g[target], g[name])
                    bias = float((g[name] - g[target]).mean())
                    grouped.append({'预测跨度_小时': h, '分组类型': column, '分组': str(key), '方法': name, '样本数': s['样本数'], 'MAE': s['MAE'], 'RMSE': s['RMSE'], '平均偏差': bias})
        intervals.extend(配对区间(d, h, '持续性基线', plan['主模型']['名称'], '冻结主模型相对持续性基线'))
        write_table(output / '测试总体对比.csv', metric_rows)
        write_table(output / '分组误差.csv', grouped)
        write_table(output / '主模型改进区间.csv', intervals)
        say(f"{h}小时测试结果已保存；主模型保持为{plan['主模型']['名称']}。")
    draw_final(metric_rows, predictions, grouped, output / '图表', cutoff, plan['主模型']['名称'])
    atomic_json(output / '完成标记.json', {'状态': '最终训练和独立测试完成', '实验标识': fingerprint, '测试数据SHA256': test_hash, '模型数量': len(tasks), '冻结主模型': plan['主模型']['名称']})
    say('最终训练和独立测试全部完成。请使用固定方案结果撰写报告，不依据测试结果再调参。')

def say(message):
    print(message, flush=True)

def main():
    parser = argparse.ArgumentParser(description='滚动验证、特征消融、留站验证和固定方案独立测试')
    parser.add_argument('阶段', choices=['基准', '消融', '留站', '测试', '全部'], nargs='?', default='全部')
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('复现配置.json'))
    parser.add_argument('--check', action='store_true', help='只核对数据、参数与任务，不训练；先完成前置阶段')
    args = parser.parse_args()
    config = read_json(args.config)
    workers = min(max(1, int(config['基准']['使用线程数'])), os.cpu_count() or 1)
    for stage, key, folder, fn in [('基准', '基准', '模型训练', run_training), ('消融', '消融', '特征消融', run_ablation), ('留站', '留站', '跨站点验证', run_spatial), ('测试', '测试', '独立测试', run_final)]:
        if args.阶段 not in [stage, '全部']:
            continue
        output = args.project_root / '分析结果' / folder
        if not args.check and output.exists() and any(output.iterdir()):
            raise FileExistsError(f'{output}已有结果。复现请使用新的--project-root，避免覆盖已完成实验。')
        cfg = config[key]
        if stage == '测试':
            cfg = {**cfg, '最终方案': config['最终方案']}
        task_args = argparse.Namespace(project_root=args.project_root, data=args.project_root / '数据', output=output, check=args.check)
        if stage == '基准':
            validate_config(cfg)
            if args.check:
                guide = pd.read_csv(args.project_root / '数据/特征说明.csv')
                for name in ['训练集', '验证集']:
                    columns = pd.read_csv(dataset_path(args.project_root / '数据', name), nrows=0).columns
                    if list(columns) != guide['字段'].tolist():
                        raise ValueError('建模数据字段不一致')
                say('基准检查通过；未训练，也未读取测试集。')
            else:
                fn(task_args, cfg, workers)
        else:
            fn(task_args, cfg)
if __name__ == '__main__':
    main()
