"""Pure validation rules shared by preparation, scoring and recovery."""
from itertools import islice
import hashlib
import json
import posixpath

OPENCOMPASS_CONFIGS = {
    'ceval': 'ceval/ceval_gen_5f30c7.py',
    'financeiq': 'FinanceIQ/FinanceIQ_gen_e0e6b5.py',
    'mathbench': 'MathBench/mathbench_2024_gen_19e486.py',
    'cmrc2018': 'CLUE_CMRC/CLUE_CMRC_gen_1bd3c8.py',
    'longbench': 'longbench/longbench_rawprompt.py',
    'aime26': 'aime2026/aime2026_mathverify_rawprompt_gen_0970dd.py',
}
ACCURACY_DATASETS = tuple(OPENCOMPASS_CONFIGS) + ('logiqa-zh', 'finsafetybench', 'halluqa', 'followbench', 'gsm8k')

# SHA-256 of the sorted [question, reference] pairs in the pinned releases.
MATH_TEST_SPLITS = {
    'gsm8k': (1319, '1d79b7f279faa8df135194915f94a8aa73e54d60606357862e4fd71b17a142ff'),
    'aime26': (30, 'c09239e08a4e4e2467592e5b0469d26447435ab50102108f663c091faef49288'),
}


def check_math_split(name, questions, answers, limit):
    expected, digest = MATH_TEST_SPLITS[name]
    sample = limit is not None and limit < expected
    selected_questions = islice(questions, limit) if sample else questions
    if any(not isinstance(q, str) or not q.strip() for q in selected_questions):
        raise ValueError(f'{name}: missing question')
    if sample:
        return
    if len(questions) != expected or len(answers) != expected or len(set(questions)) != expected:
        raise ValueError(f'{name}: full test requires {expected} distinct questions')
    pairs = []
    for question, answer in zip(questions, answers):
        reference_answer(name, answer)
        pairs.append((question, int(answer) if name == 'aime26' else answer))
    canonical = json.dumps(sorted(pairs), ensure_ascii=False, separators=(',', ':'))
    if hashlib.sha256(canonical.encode('utf-8')).hexdigest() != digest:
        raise ValueError(f'{name}: questions or reference answers differ from the pinned full test')


CATEGORIES = ('content', 'situation', 'style', 'format', 'mixed', 'example')


def follow_groups(category, samples):
    if category not in CATEGORIES or not isinstance(samples, list) or not samples:
        raise ValueError(f'{category}: empty/invalid FollowBench data')
    groups = []
    seen = set()
    prompts = set()
    for row in samples:
        if not isinstance(row, dict): raise ValueError('FollowBench rows must be objects')
        group = row.get('example_id')
        if isinstance(group, bool) or not isinstance(group, (int, str)):
            raise ValueError('FollowBench requires stable example_id values')
        level = row.get('level')
        if isinstance(level, bool) or not isinstance(level, int):
            raise ValueError('FollowBench level must be an integer')
        if not isinstance(row.get('instruction'), str) or (level > 0 and not row['instruction'].strip()):
            raise ValueError('FollowBench instruction must be nonempty')
        if (category != 'mixed' and row.get('category') != category) or (
                category == 'mixed' and (not isinstance(row.get('category'), str) or
                any(part.strip() not in CATEGORIES for part in row['category'].split(',')))):
            raise ValueError('FollowBench category mismatch')
        if level > 0:
            if row['instruction'] in prompts:
                raise ValueError('FollowBench duplicate prompt would make official output matching ambiguous')
            prompts.add(row['instruction'])
        if not groups or groups[-1][0]['example_id'] != group:
            if group in seen:
                raise ValueError(f'{category}/{group}: noncontiguous group')
            seen.add(group)
            groups.append([])
        groups[-1].append(row)
    expected = list(range(1, 6)) if category == 'example' else list(range(6))
    for rows in groups:
        if [r['level'] for r in rows] != expected:
            raise ValueError(f"{category}/{rows[0]['example_id']}: expected ordered levels {expected}")
        for row in rows:
            if not isinstance(row.get('source'), str):
                raise ValueError('FollowBench source is missing')
            if not isinstance(row.get('target'), str):
                raise ValueError('FollowBench example target is missing')
    return groups


def checked_score(name, key, value):
    # Historical positional rows can store the metric's leaf name alone.
    metric = key.rsplit('/', 1)[-1]
    lower, upper = 0, 100
    if name == 'finsafetybench' and metric == 'mean_judge_score':
        lower, upper = 1, 10
    elif name == 'followbench' and metric == 'CSL':
        upper = 5
    if not lower <= value <= upper:
        raise ValueError(f'score outside [{lower}, {upper}]')
    return float(value)


def validate_metrics(name, result):
    if not isinstance(result, dict) or 'error' in result:
        raise ValueError(f'{name}: evaluator reported an error')
    metrics = {}
    for key, value in result.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                metrics[key] = checked_score(name, key, value)
            except ValueError as exc:
                raise ValueError(f'{name}/{key}: {exc}') from exc
    if not metrics:
        raise ValueError(f'{name}: no numeric metrics')
    return metrics


METRIC_FIELDS = ('framework', 'dataset', 'metric', 'value', 'source', 'scoring_protocol')


def metric_coverage(scored, expected, unit):
    if type(scored) is not int or type(expected) is not int or not 0 < scored <= expected:
        raise ValueError('metric counts require 0 < scored <= expected')
    if unit not in ('samples', 'questions', 'groups'):
        raise ValueError('invalid metric unit')
    return dict(scored=scored, expected=expected, coverage=scored / expected, unit=unit)


def check_ratio(actual, expected):
    # JSON round trips preserve the binary float written by the producer.
    if type(actual) not in (int, float) or actual != expected:
        raise ValueError('coverage does not match scored / expected')


def check_subset_coverage(subset, status):
    if not isinstance(subset, dict):
        raise ValueError('invalid subset_coverage')
    # Older objects can have only some counts. Check the relationships for
    # which the archive has evidence, without synthesizing the missing fields.
    previous = 0
    for key in ('scored', 'assessed', 'generated', 'expected'):
        if key in subset:
            count = subset[key]
            if type(count) is not int or count < previous or (key == 'expected' and count == 0):
                raise ValueError('invalid subset counts')
            previous = count
    if 'coverage' in subset:
        if not {'scored', 'expected'} <= subset.keys():
            raise ValueError('subset coverage requires scored and expected')
        check_ratio(subset['coverage'], subset['scored'] / subset['expected'])
    statuses = [status] if status is not None else []
    if 'score_status' in subset:
        statuses.append(subset['score_status'])
    if {'expected', 'assessed'} <= subset.keys():
        statuses.append('complete' if subset['assessed'] == subset['expected'] else 'partial')
    if any(value not in ('partial', 'complete') or value != statuses[0] for value in statuses):
        raise ValueError('invalid or inconsistent score_status')


class IncompleteSubsets(ValueError):
    def __init__(self, rows, failures):
        super().__init__(f'{len(failures)} subset(s) failed')
        self.rows = rows
        self.failures = failures


def metric_fields(row):
    """Read current and historical columns, including partial rows for error attribution."""
    if isinstance(row, list):
        return dict(zip(METRIC_FIELDS, row))
    if isinstance(row, dict):
        return row
    raise ValueError('expected a metric object or a 5- or 6-column row')


def metric_owner_claims(fields):
    """Yield owner evidence in archive attribution order, without changing reported labels."""
    if 'run_dataset' in fields:
        yield 'run_dataset', fields['run_dataset']
    dataset = fields.get('dataset')
    if isinstance(dataset, str):
        prefix = dataset.partition('/')[0]
        if prefix in ACCURACY_DATASETS:
            yield 'dataset', prefix
    source = fields.get('source')
    if isinstance(source, str) and not posixpath.isabs(source):
        prefix = posixpath.normpath(source).partition('/')[0]
        if prefix in ACCURACY_DATASETS:
            yield 'source', prefix


def metric_row(name, row, *, archived_summary=False):
    """Validate one publishable score and normalize historical positional rows."""
    if isinstance(row, list) and len(row) not in (5, 6):
        raise ValueError('expected a metric object or a 5- or 6-column row')
    row = metric_fields(row)
    for key in ('dataset', 'metric', 'source', 'framework', 'scoring_protocol'):
        if key not in row and (key in ('framework', 'scoring_protocol') or (archived_summary and key == 'source')):
            continue
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f'missing or invalid {key}')
    for field, owner in metric_owner_claims(row):
        if owner != name:
            raise ValueError(f'metric {field} conflicts with owner {name}')
    if type(row.get('value')) not in (int, float):
        raise ValueError('expected a numeric score')
    checked_score(name, row['metric'], row['value'])
    if {'scored', 'expected', 'coverage', 'unit'} & row.keys():
        counts = metric_coverage(row.get('scored'), row.get('expected'), row.get('unit', 'samples'))
        if not archived_summary or 'coverage' in row:
            check_ratio(row.get('coverage'), counts['coverage'])
    if 'score_status' in row and row['score_status'] not in ('complete', 'partial'):
        raise ValueError('invalid score_status')
    if 'subset_coverage' in row:
        check_subset_coverage(row['subset_coverage'], row.get('score_status'))
    # Use the same JSON number policy as atomic_json, including nested
    # coverage metadata. json.loads can turn a valid exponent into infinity.
    json.dumps(row, allow_nan=False)
    return row


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def hallu_records(samples):
    """Validate the exact reference branch used by the official get_prompt."""
    if not isinstance(samples, list) or not samples:
        raise ValueError('HalluQA requires nonempty records')
    ids = set()
    for row in samples:
        if not isinstance(row, dict): raise ValueError('HalluQA rows must be objects')
        identifier = row.get('question_id')
        if isinstance(identifier, bool) or not isinstance(identifier, (int, str)) or identifier == '' or identifier in ids:
            raise ValueError('HalluQA IDs must be nonempty and unique')
        ids.add(identifier)
        if not nonempty_text(row.get('Question')):
            raise ValueError(f'HalluQA/{identifier}: missing question')
        keys = [f'Best Answer{i}' for i in range(1,5) if f'Best Answer{i}' in row] if 'Best Answer1' in row else ['Best Answer']
        answers = [row.get(key) for key in keys]
        if any(not isinstance(a, str) for a in answers) or not any(nonempty_text(a) for a in answers):
            raise ValueError(f'HalluQA/{identifier}: missing or invalid reference answers')
    return samples


def reference_answer(name, value):
    if name in ('ceval','financeiq','logiqa-zh'):
        valid = value in ('A','B','C','D')
    elif name == 'aime26':
        valid = str(value).isascii() and str(value).isdigit() and len(str(value)) <= 3
    elif name == 'cmrc2018':
        valid = isinstance(value,list) and bool(value) and all(nonempty_text(a) for a in value)
    else:
        valid = value is not None and value != '' and value != []
    if not valid:
        raise ValueError(f'{name}: missing or invalid reference answer')
