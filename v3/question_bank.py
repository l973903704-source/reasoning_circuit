"""生成 V3 多项式指定系数题库，核验题面、标记母题并导出固定的数据划分。"""

import ast
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


FAMILIES = ('nested', 'product', 'power', 'substitution', 'branches')
BUCKETS = ((1, 9, 80), (10, 49, 150), (50, 99, 125), (100, 199, 125))
TARGETS = ('constant term', 'coefficient of x', 'coefficient of x^2', 'coefficient of x^3')
ENDING = 'Give your final answer as a single integer.'
VERSION = 'poly-bank-v3.1'


def _write(path, data, lines=False):
    """原子发布 JSON 或 JSONL，使中断的生成不会留下半份文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        if lines:
            for row in data:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        else:
            json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write('\n')
    os.replace(temporary, path)


def _identity(prefix, text):
    """以内容散列生成与候选枚举顺序无关的标识符。"""
    return prefix + hashlib.sha256(text.encode('utf-8')).hexdigest()[:20]


def _poly(coefficients, variable='x'):
    """把从常数项开始排列的整数系数转成省略零项的多项式叶子。"""
    return {'op': 'poly', 'variable': variable, 'terms': [
        {'degree': degree, 'coefficient': value} for degree, value in enumerate(coefficients) if value
    ]}


def _binary(op, left, right):
    """构造二元运算节点，保留两个运算数的原有次序。"""
    return {'op': op, 'left': left, 'right': right}


def _nz(rng, limit):
    """在对称整数区间中等概率取非零数。"""
    return rng.choice((-1, 1)) * rng.randint(1, limit)


def _random_leaf(rng, degree, limit, variable='x'):
    """生成最高次项非零、允许低次缺项的稀疏叶子。"""
    return _poly([_nz(rng, limit) if i == degree or rng.random() > .20 else 0
                  for i in range(degree + 1)], variable)


def _candidate(rng, family, high):
    """按答案区间调节参数尺度，构造五种题型的非零候选。"""
    k = rng.randrange(4)
    small = rng.choice((4, 8, 12)) if high <= 49 else 12
    if family == 'nested':
        limit = rng.choice((4, 9, 16)) if high <= 9 else high
        leaves = [_random_leaf(rng, rng.randint(1, 2), limit) for _ in range(3)]
        tree = _binary(rng.choice(('add', 'sub')), leaves[0], leaves[1])
        if rng.random() < .75:
            tree = _binary(rng.choice(('add', 'sub')), leaves[2], tree)
    elif family == 'product':
        tree = _binary('mul', _random_leaf(rng, rng.randint(1, 3), small),
                       _random_leaf(rng, rng.randint(1, 2), small))
    elif family == 'power':
        tree = {'op': 'pow', 'base': _poly([_nz(rng, small), _nz(rng, small)]),
                'exponent': rng.choice((2, 3))}
        k = rng.randrange(tree['exponent'] + 1)
    elif family == 'substitution':
        tree = _binary('substitute', _random_leaf(rng, rng.choice((2, 3)), small, 't'),
                       _poly([_nz(rng, small), _nz(rng, small)]))
    else:
        branches = []
        for _ in range(2):
            leaf = _random_leaf(rng, rng.choice((1, 2)), small)
            if rng.random() < .35:
                branches.append({'op': 'pow', 'base': leaf, 'exponent': 2})
            else:
                branches.append(_binary('mul', leaf, _random_leaf(rng, 1, small)))
        tree = _binary(rng.choice(('add', 'sub')), *branches)
    return tree, k


def _zero_candidate(rng, family, zero_kind):
    """分别构造缺项和抵消题，并让目标来源随后由独立计算核查。"""
    a, b, c, d = [_nz(rng, 12) for _ in range(4)]
    absent = zero_kind == 'absent'
    if family == 'nested':
        lhs = _binary('add', _poly([c, a]), _poly([_nz(rng, 12), b]))
        return _binary('sub', lhs, _poly([d, a + b])), 3 if absent else 1
    if family == 'product':
        if absent:
            return _binary('mul', _poly([a, 0, b]), _poly([c, 0, d])), rng.choice((1, 3))
        return _binary('mul', _poly([a, b]), _poly([-a, b])), 1
    if family == 'substitution':
        return _binary('substitute', _poly([c, -2 * a * b, a], 't'), _poly([b, d])), 3 if absent else 1
    left = _binary('mul', _poly([a, c]), _poly([b, d]))
    right = _binary('mul', _poly([_nz(rng, 12), d]), _poly([_nz(rng, 12), c]))
    return _binary('sub', left, right), 3 if absent else 2


def _targeted(rng, family, desired, high):
    """针对加减、乘积或代入题反解一个参数，用区间内罕见的目标答案补候选池。"""
    if family == 'nested':
        # 一次项 a - (b - c) 恰为 desired，常数和二次项独立抽取。
        b, c = _nz(rng, high), _nz(rng, high)
        a = desired + b - c
        if 0 < abs(a) <= high:
            outer = _poly([_nz(rng, high), a, _nz(rng, high)])
            inner = _binary('sub', _poly([_nz(rng, high), b]), _poly([_nz(rng, high), c]))
            return _binary('sub', outer, inner), 1
    elif family == 'product':
        # (ax²+bx+c)(dx+e) 的二次项由 ae+bd 给出。
        a, b, c, d = [_nz(rng, 12) for _ in range(4)]
        residual = desired - b * d
        if residual % a == 0 and 0 < abs(residual // a) <= 12:
            return _binary('mul', _poly([c, b, a]), _poly([residual // a, d])), 2
    elif family == 'substitution':
        # P(t)=at²+bt+c 在 t=dx+e 处的一次项为 d(2ae+b)。
        a, c, d, e = [_nz(rng, 12) for _ in range(4)]
        b = desired // d - 2*a*e
        if desired % d == 0 and 0 < abs(b) <= 12:
            return _binary('substitute', _poly([c, b, a], 't'), _poly([e, d])), 1
    return None


def _render(tree):
    """递归渲染英文题面使用的算式，显式保留括号、符号和缺项。"""
    op = tree['op']
    if op == 'poly':
        parts = []
        for term in reversed(tree['terms']):
            n, degree = term['coefficient'], term['degree']
            power = tree['variable'] if degree == 1 else f"{tree['variable']}^{degree}"
            body = str(abs(n)) if degree == 0 else ('' if abs(n) == 1 else str(abs(n))) + power
            sign = ('-' if n < 0 else '') if not parts else (' - ' if n < 0 else ' + ')
            parts.append(sign + body)
        return ''.join(parts) or '0'
    if op == 'pow':
        return f"({_render(tree['base'])})^{tree['exponent']}"
    if op == 'substitute':
        return f"P({_render(tree['right'])})"
    left, right = _render(tree['left']), _render(tree['right'])
    if op == 'mul':
        return f'({left})({right})'
    sign = '+' if op == 'add' else '-'
    return f'({left}) {sign} ({right})'


def _prompt(tree, k):
    """组装给模型的英文题面，代入题额外给出外函数定义。"""
    prefix = f"Let P(t) = {_render(tree['left'])}. " if tree['op'] == 'substitute' else ''
    return f'{prefix}What is the {TARGETS[k]} in {_render(tree)}? {ENDING}'


def _multiply(left, right):
    """逐项相乘并串联来源，使展开前的每个非零贡献都可追溯。"""
    return [(i + j, a * b, sa + '*' + sb) for i, a, sa in left for j, b, sb in right]


def _power(terms, exponent):
    """重复逐项乘法来展开整数次幂，保留二项式系数对应的各条来源。"""
    if exponent == 0:
        return [(0, 1, '1')]
    result = terms
    for _ in range(1, exponent):
        result = _multiply(result, terms)
    return result


def _coefficients(terms):
    """汇总展开项得到规范的非零次数系数表，零多项式记为空表。"""
    result = Counter()
    for degree, value, _ in terms:
        result[degree] += value
    return {degree: value for degree, value in sorted(result.items()) if value}


def _expand(tree, path='root', nodes=None):
    """递归求值表达式树，并可选保存各节点的完整非零系数表。"""
    op = tree['op']
    if op == 'poly':
        terms = [(t['degree'], t['coefficient'], f"{path}[{t['degree']}]") for t in tree['terms']]
    elif op == 'pow':
        terms = _power(_expand(tree['base'], path + '.base', nodes), tree['exponent'])
    else:
        left = _expand(tree['left'], path + '.left', nodes)
        right = _expand(tree['right'], path + '.right', nodes)
        if op == 'mul':
            terms = _multiply(left, right)
        elif op == 'substitute':
            terms = []
            for degree, value, source in left:
                terms.extend(_multiply([(0, value, source)], _power(right, degree)))
        else:
            sign = 1 if op == 'add' else -1
            terms = left + [(i, sign * value, source) for i, value, source in right]
    if nodes is not None:
        nodes[path] = {'op': op, 'coefficients': _coefficients(terms)}
    return terms


def _parse_math(expression):
    """从展示给模型的隐式乘法和幂次记号独立还原为可检查的语法树。"""
    expression = re.sub(r'(\d)([xt])', r'\1*\2', expression)
    return ast.parse(expression.replace(')(', ')*(').replace('^', '**'), mode='eval').body


def _numeric(node, value, outer=None):
    """只解释白名单算术语法，在整数点对题面求值以独立复核真值。"""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name) and node.id in ('x', 't'):
        return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_numeric(node.operand, value, outer)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'P' and outer is not None and len(node.args) == 1:
        return _numeric(outer, _numeric(node.args[0], value))
    if isinstance(node, ast.BinOp):
        a, b = _numeric(node.left, value, outer), _numeric(node.right, value, outer)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Pow) and b in (2, 3):
            return a ** b
    raise ValueError(f'不支持的题面语法 {ast.dump(node)}')


def _verify(prompt, target, expected):
    """仅从最终题面解析问法和算式，用精确 Newton 插值重建整张系数表。"""
    match = re.fullmatch(r'(?:Let P\(t\) = (.+?)\. )?What is the (.+?) in (.+)\? ' + re.escape(ENDING), prompt)
    if not match or TARGETS.index(match[2]) != target:
        raise ValueError('题面目标项与标签不符')
    outer = _parse_math(match[1]) if match[1] else None
    expr = _parse_math(match[3])
    # 五类模板最高次数为 5，使用八个不同点插值，再用另一个点检查。
    values = [_numeric(expr, x, outer) for x in range(8)]
    result = [Fraction(0)] * len(values)
    basis = [1]
    for order in range(len(result)):
        weight = Fraction(values[0], math.factorial(order))
        for i, coefficient in enumerate(basis):
            result[i] += coefficient * weight
        basis = [b - order * a for a, b in zip(basis + [0], [0] + basis)]
        values = [b - a for a, b in zip(values, values[1:])]
    decoded = {i: c for i, c in enumerate(result) if c}
    if decoded != expected or sum(c * 9**i for i, c in decoded.items()) != _numeric(expr, 9, outer):
        raise ValueError(f'题面复算不一致 {prompt}')


def _bucket(value):
    """给答案赋予区分正负号的绝对值配额标签。"""
    if value == 0:
        return 'zero'
    for low, high, _ in BUCKETS:
        if low <= abs(value) <= high:
            return ('negative' if value < 0 else 'positive') + f'_{low}_{high}'
    raise ValueError(f'答案超界 {value}')


def _slots(rng):
    """建立精确的全库配额和均衡题型计划，预留各 20 个缺项与抵消名额。"""
    slots = []
    for family in FAMILIES:
        if family != 'power':
            for kind in ('absent', 'cancellation'):
                slots.extend([(family, 0, 0, 0, kind)] * 5)
        for low, high, count in BUCKETS:
            amount = count // 5
            if low == 1:
                amount += 4 if family == 'power' else -1
            for sign in (-1, 1):
                slots.extend([(family, low, high, sign, None)] * amount)
    rng.shuffle(slots)
    return slots


def _groups_and_splits(items, rng):
    """并合同母题和同展开式的传递关系，按整组贪心平衡题数、题型和答案区间。"""
    parents = {q['qid']: q['qid'] for q, _ in items}

    def find(key):
        """带路径压缩地查找每条题属于哪个连通组。"""
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    seen = {}
    for q, g in items:
        polynomial = tuple(g['nodes']['root']['coefficients'].items())
        for key in (('base', q['base_id']), ('expanded', polynomial)):
            peer = seen.setdefault(key, q['qid'])
            parents[find(q['qid'])] = find(peer)
    groups = defaultdict(list)
    for pair in items:
        groups[find(pair[0]['qid'])].append(pair)
    batches = list(groups.values())
    rng.shuffle(batches)
    batches.sort(key=len, reverse=True)
    targets = {'train': 400, 'explore': 400, 'test': 200}
    counts = Counter()
    by_split = defaultdict(Counter)
    totals = Counter((q['type'], _bucket(g['answer'])) for q, g in items)
    for batch in batches:
        group_id = _identity('g_', '|'.join(sorted(q['qid'] for q, _ in batch)))
        strata = Counter((q['type'], _bucket(g['answer'])) for q, g in batch)
        eligible = [s for s, n in targets.items() if counts[s] + len(batch) <= n]

        def deficit(split):
            """衡量将整组分配给该划分后可弥补的分层缺口。"""
            ratio = targets[split] / len(items)
            strata_gap = sum(n * (1 - by_split[split][key] / (totals[key] * ratio)) for key, n in strata.items())
            return strata_gap / len(batch) + 1 - counts[split] / targets[split]

        split = max(eligible or list(targets), key=deficit)
        counts[split] += len(batch)
        by_split[split].update(strata)
        for q, _ in batch:
            q.update(group_id=group_id, split=split)
    # 极端种子可能因整组大小无法恰分；优先补足探索集 400 道的硬性下限。
    if counts['explore'] < 400:
        remaining = sorted((b for b in batches if b[0][0]['split'] != 'explore'), key=len)
        for batch in remaining:
            for q, _ in batch:
                q['split'] = 'explore'
            counts['explore'] += len(batch)
            if counts['explore'] >= 400:
                break


def _pilot(items, rng):
    """固定 400 个探索题号，整组分配导致超额时兼顾题型、符号区间与母题。"""
    pool = [(q, g) for q, g in items if q['split'] == 'explore']
    if len(pool) == 400:
        return sorted(q['qid'] for q, _ in pool)
    rng.shuffle(pool)
    totals = Counter((q['type'], _bucket(g['answer'])) for q, g in pool)
    taken, picked_groups, result = Counter(), Counter(), []
    for _ in range(400):
        def priority(i):
            """优先选取尚未充分代表的题型答案区间及母题。"""
            q, g = pool[i]
            key = (q['type'], _bucket(g['answer']))
            return taken[key] / totals[key], picked_groups[q['group_id']]

        q, g = pool.pop(min(range(len(pool)), key=priority))
        taken[q['type'], _bucket(g['answer'])] += 1
        picked_groups[q['group_id']] += 1
        result.append(q['qid'])
    return sorted(result)


def _distribution(items):
    """统计配额、实际答案频数、组覆盖和各类题的计算复杂度。"""
    report = {}
    for kind, field, keys in [('by_family', 'type', FAMILIES), ('by_split', 'split', ('train', 'explore', 'test'))]:
        report[kind] = {}
        for key in keys:
            rows = [(q, g) for q, g in items if q[field] == key]
            report[kind][key] = {
                'count': len(rows), 'unique_groups': len({q['group_id'] for q, _ in rows}),
                'unique_bases': len({q['base_id'] for q, _ in rows}),
                'degree_histogram': dict(Counter(q['k'] for q, _ in rows)),
                'answer_histogram': dict(Counter(g['answer'] for _, g in rows)),
                'bucket_histogram': dict(Counter(_bucket(g['answer']) for _, g in rows)),
                'contribution_counts': dict(Counter(len(g['contributions']) for _, g in rows)),
                'zero_kinds': dict(Counter(g['zero_kind'] for _, g in rows if g['zero_kind'])),
                'direct_readable': sum(g['direct_readable'] for _, g in rows),
            }
    target = {'zero': 40}
    for lo, _, count in BUCKETS:
        for sign in (-1, 1):
            target[_bucket(sign * lo)] = count
    actual = dict(Counter(_bucket(g['answer']) for _, g in items))
    report.update(target_buckets=target, actual_buckets=actual,
                  family_target=200, family_gaps={f: 200 - report['by_family'][f]['count'] for f in FAMILIES},
                  all_integer_frequencies={str(i): sum(g['answer'] == i for _, g in items) for i in range(-199, 200)},
                  direct_readable_rule='单条目标贡献来自原题一个未改符号的叶项，且路径只经过加减。')
    if actual != target or any(report['family_gaps'].values()):
        raise ValueError('题库的区间配额或题型配额不符')
    return report


def generate_questions(root: Path, cfg: dict):
    """生成并独立核验 1000 道新题，按组划分并将所有题库产物写入当前运行目录。"""
    root = Path(root)
    seed = int(cfg['seed'])
    rng = random.Random(seed)
    options = {'seed': seed, 'version': VERSION, 'source': 'fresh', 'size': 1000,
               'target_powers': [0, 1, 2, 3], 'bucket_plan_per_sign': BUCKETS, 'zero_quota': 40,
               'parameter_ranges': {'nested': 'nonzero ±1..199 by magnitude band', 'product': 'nonzero ±1..12',
                                    'power': 'nonzero ±1..12', 'substitution': 'nonzero ±1..12',
                                    'branches': 'nonzero ±1..12', 'zero_constructions': 'base ±1..12, derived cancellation coefficients'},
               'split_targets': {'train': .4, 'explore': .4, 'test': .2}, 'pilot_questions': 400}
    used, answer_counts, degree_counts = set(), Counter(), Counter()
    originals, items = defaultdict(list), []
    targeted_fills = Counter()
    for family, low, high, sign, requested_zero in _slots(rng):
        candidates = []
        for attempt in range(12000):
            source_base = None
            targeted = False
            if requested_zero:
                tree, k = _zero_candidate(rng, family, requested_zero)
            elif originals[family] and rng.random() < .05:
                tree, source_base = rng.choice(originals[family])
                k = rng.randrange(4)
            else:
                proposal = None
                if family in ('nested', 'product', 'substitution') and rng.random() < .12:
                    options_in_band = list(range(low, high + 1))
                    minimum = min(answer_counts[sign * n] for n in options_in_band)
                    desired = sign * rng.choice([n for n in options_in_band if answer_counts[sign * n] == minimum])
                    proposal = _targeted(rng, family, desired, high)
                targeted = proposal is not None
                tree, k = proposal or _candidate(rng, family, high)
            prompt = _prompt(tree, k)
            if prompt in used:
                continue
            terms = _expand(tree)
            relevant = [(i, v, s) for i, v, s in terms if i == k]
            answer = sum(v for _, v, _ in relevant)
            kind = ('cancellation' if relevant else 'absent') if answer == 0 else None
            if kind != requested_zero or not low <= sign * answer <= high:
                continue
            base_id = source_base or _identity('b_', _prompt(tree, 0))
            score = (answer_counts[answer], degree_counts[family, k], rng.random())
            candidates.append((score, tree, k, prompt, answer, base_id, source_base is None, kind, targeted))
            if len(candidates) >= 8 or attempt >= 1000:
                break
        if not candidates:
            raise RuntimeError(f'候选池未能填补 {family}, 区间 {low}..{high}, 符号 {sign}, 零型 {requested_zero}')
        _, tree, k, prompt, answer, base_id, original, kind, targeted = min(candidates, key=lambda candidate: candidate[0])
        qid = _identity('q_', prompt)
        nodes = {}
        terms = _expand(tree, nodes=nodes)
        coefficients = nodes['root']['coefficients']
        try:
            _verify(prompt, k, coefficients)
        except (ValueError, SyntaxError) as exc:
            _write(root / 'data/generation_verification_failure.json', {
                'qid': qid, 'prompt': prompt, 'tree': tree, 'reason': str(exc), 'seed': seed})
            raise
        contributions = [{'source': source, 'value': v} for degree, v, source in terms if degree == k]
        if sum(c['value'] for c in contributions) != answer or coefficients.get(k, 0) != answer:
            raise ValueError(f'题号 {qid} 的目标项贡献之和不符')
        operations = sorted({n['op'] for n in nodes.values()} - {'poly'})
        direct = False
        if len(contributions) == 1 and set(operations) <= {'add', 'sub'}:
            source_path = contributions[0]['source'].split('[')[0]
            direct = nodes[source_path]['coefficients'].get(k) == answer
        q = {'qid': qid, 'base_id': base_id, 'type': family, 'k': k, 'prompt': prompt, 'operations': operations}
        g = {'qid': qid, 'answer': answer, 'tree': tree, 'nodes': nodes, 'contributions': contributions,
             'zero_kind': kind, 'direct_readable': direct}
        used.add(prompt)
        answer_counts[answer] += 1
        degree_counts[family, k] += 1
        if original:
            originals[family].append((tree, base_id))
        if targeted:
            targeted_fills[family] += 1
        items.append((q, g))
    _groups_and_splits(items, rng)
    distribution = _distribution(items)
    distribution['accepted_targeted_fills'] = dict(targeted_fills)
    pilot_ids = _pilot(items, rng)
    split_ids = {s: sorted(q['qid'] for q, _ in items if q['split'] == s) for s in ('train', 'explore', 'test')}
    if len(set(q['qid'] for q, _ in items)) != 1000 or len(set(pilot_ids)) != 400:
        raise ValueError('唯一题号数或预实验题号数异常')
    partitions = defaultdict(set)
    for q, _ in items:
        partitions[q['group_id']].add(q['split'])
    expected_zero = {'absent': 20, 'cancellation': 20}
    zero_types = Counter(g['zero_kind'] for _, g in items if g['answer'] == 0)
    if zero_types != expected_zero:
        raise ValueError(f'缺项和抵消零题数量异常 {zero_types}')
    if any(len(s) != 1 for s in partitions.values()) or not set(pilot_ids) <= set(split_ids['explore']):
        raise ValueError('分组或预实验划分泄漏')
    items.sort(key=lambda item: item[0]['qid'])
    files = {'config/data_generation.json': options, 'data/questions.jsonl': [q for q, _ in items],
             'data/gold_nodes.jsonl': [g for _, g in items], 'data/splits.json': split_ids,
             'data/distribution.json': distribution, 'data/pilot_qids.json': {'qids': pilot_ids}}
    hashes = {}
    for relative, content in files.items():
        path = root / relative
        _write(path, content, lines=relative.endswith('.jsonl'))
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(root / 'data/manifest.json', {'generator_version': VERSION, 'sha256': hashes, 'questions': len(items),
            'independently_verified': len(items), 'unique_groups': len(partitions), 'zero_kind_verified': dict(zero_types),
            'split_disjoint': True, 'pilot_explore_qids': len(pilot_ids), 'seed': seed})
