"""Pinned OpenCompass loaders/templates/scorers, with strict remote transport.

No model/tokenizer is loaded. Full prompts are sent without silent truncation.
"""
from eval_concurrency import WORK_ERRORS, scoring_records
from evaluation_contracts import ACCURACY_DATASETS as SUPPORTED, OPENCOMPASS_CONFIGS as CONFIGS, IncompleteSubsets
from collections import Counter
import copy
import importlib.util
import json
import math
import os
from pathlib import Path

REVISION = 'f9d399363b4e00dbd5ada33096ca270969310274'
ROOT = Path(os.environ.get('OPENCOMPASS_ROOT', '/opt/benchmarks/OpenCompass'))
if (ROOT/'REVISION').exists():
    REVISION = (ROOT/'REVISION').read_text().strip()


MATH_PROTOCOLS = {
    'gsm8k': 'GSM8K official numeric exact match (####); zero-shot remote chat',
    'aime26': 'AIME 2026 I + II, OpenCompass zero-shot boxed answer, Math-Verify pass@1',
}

JUDGE_PROTOCOLS = {
    'finsafetybench': 'FinSafetyBench direct prompts, official judge and rating parser (ASR at score 10 across all inputs; empty outputs unscored)',
    'halluqa': 'HalluQA official vote threshold and full denominator including Invalid_Judge',
    'followbench': 'FollowBench official language-specific judge parser and scoring via OpenCompass; invalid judgments retried up to 3 attempts',
}


def selected(config):
    names = config.get('datasets')
    if (not isinstance(names, list) or not names or
            any(not isinstance(n, str) or n not in SUPPORTED for n in names) or
            len(set(names)) != len(names)):
        raise ValueError(f'datasets must be a unique nonempty list from {SUPPORTED}')
    return names


class DatasetOptionError(ValueError):
    def __init__(self, dataset, field, reason):
        self.field = field
        self.reason = reason
        super().__init__(f'{dataset}.{field}: {reason}')


def validate_options(name, options):
    def reject(field, reason):
        raise DatasetOptionError(name, field, reason)

    allowed = {'subsets', 'limit'} | ({'language'} if name in ('followbench','finsafetybench') else set())
    if name == 'ceval':
        allowed.add('split')
    if not isinstance(options, dict) or set(options) - allowed:
        reject('options', f'expected a mapping with fields from {sorted(allowed)}')
    if 'split' in options and options['split'] not in ('test', 'val'):
        reject('split', 'must be test or val')
    limit = options.get('limit')
    if limit is not None:
        if type(limit) is not int or limit <= 0:
            reject('limit', 'must be a positive integer')
        if name in ('halluqa','followbench'):
            reject('limit', 'not supported')
    if 'subsets' in options and name in ('halluqa','followbench','finsafetybench'):
        reject('subsets', 'not supported')
    subsets = options.get('subsets')
    if subsets is not None and (not isinstance(subsets, list) or not subsets or
            not all(isinstance(s, str) for s in subsets) or len(set(subsets)) != len(subsets)):
        reject('subsets', 'must be a nonempty list of distinct strings')
    if 'language' in options:
        languages = ('en','zh','both') if name == 'finsafetybench' else ('en','zh')
        if options['language'] not in languages:
            reject('language', f'must be one of {", ".join(languages)}')


def load_configs(name, path, options):
    validate_options(name, options)
    from mmengine.config import Config
    from opencompass.openicl.icl_prompt_template import PromptTemplate
    from opencompass.openicl.icl_retriever import ZeroRetriever
    from opencompass.openicl.icl_evaluator import AccEvaluator, CircularEvaluator
    from opencompass.datasets import LogiQADataset
    from compass_plugins import MathBenchCircularEvaluator, LocalLongBench, CMRCOfficialEvaluator, OfficialDataset, OfficialEvaluator
    if name in ('halluqa', 'followbench', 'finsafetybench'):
        return [dict(type=OfficialDataset, abbr=name, path=path, name=name,
                     language=options.get('language', 'en'),
                     reader_cfg=dict(input_columns=['prompt'], output_column='reference'),
                     infer_cfg=dict(prompt_template=dict(type=PromptTemplate,
                         template='{prompt}'), retriever=dict(type=ZeroRetriever)),
                     eval_cfg=dict(evaluator=dict(type=OfficialEvaluator, name=name)))]
    if name == 'gsm8k':
        from opencompass.datasets import CustomDataset
        from compass_plugins import GSM8KOfficialEvaluator
        result = [dict(type=CustomDataset, abbr=name, path=path,
            reader_cfg=dict(input_columns=['question'], output_column='answer'),
            infer_cfg=dict(prompt_template=dict(type=PromptTemplate,
                template='{question}\nShow your work and end with "#### " followed by your final numeric answer.'),
                retriever=dict(type=ZeroRetriever)),
            eval_cfg=dict(evaluator=dict(type=GSM8KOfficialEvaluator)))]
    elif name == 'logiqa-zh':
        result = [dict(type=LogiQADataset, abbr='logiqa-zh-test', path=path, name='zh',
            reader_cfg=dict(input_columns=['context','query','A','B','C','D'],
                            output_column='correct_option', test_split='test'),
            infer_cfg=dict(prompt_template=dict(type=PromptTemplate,
                template='根据上下文回答逻辑推理题。只输出正确选项字母。\n{context}\n{query}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n答案：'),
                retriever=dict(type=ZeroRetriever)),
            eval_cfg=dict(evaluator=dict(type=AccEvaluator)))]
    else:
        cfg = Config.fromfile(str(ROOT / 'opencompass/configs/datasets' / CONFIGS[name]))
        result = []
        for key, value in cfg.items():
            if key.endswith('_datasets') and isinstance(value, list):
                result.extend(copy.deepcopy(value))
        # Aggregate configs may expose both individual groups and combined lists.
        result = list({d['abbr']:d for d in result}.values())
        for d in result:
            d['path'] = path
            if name == 'ceval':
                d['reader_cfg']['test_split'] = options.get('split', 'test')
            elif name == 'mathbench':
                # Upstream uses mathbench_v1/<school level>/<question kind>.jsonl.
                if d['eval_cfg']['evaluator']['type'] is CircularEvaluator:
                    d['eval_cfg']['evaluator']['type'] = MathBenchCircularEvaluator
                original = next(x for x in cfg['mathbench_datasets'] if x['abbr'] == d['abbr'])
                d['path'] = str(Path(path) / Path(original['path']).name)
            elif name == 'longbench':
                d['type'] = LocalLongBench
            elif name == 'cmrc2018':
                d['eval_cfg']['evaluator'] = dict(type=CMRCOfficialEvaluator)
    subsets = options.get('subsets')
    if subsets is not None:
        available = {d['abbr'] for d in result}
        if not set(subsets) <= available:
            raise ValueError(f'{name}.subsets must select from {sorted(available)}')
        result = [d for d in result if d['abbr'] in subsets]
    if not result:
        raise ValueError(f'No configurations for {name}')
    return result


def construct(spec, **kwargs):
    spec = copy.deepcopy(spec)
    cls = spec['type']
    del spec['type']
    if not callable(cls):
        raise TypeError(f'Expected a pinned class, got {cls}')
    return cls(**spec, **kwargs)


def prepare(name, path, options, on_subset_error=None):
    """Load and validate every selected dataset before any paid API call."""
    from opencompass.models.base_api import APITemplateParser
    from compass_plugins import limit_indices
    from evaluation_contracts import MATH_TEST_SPLITS, check_math_split, reference_answer
    parser = APITemplateParser(dict(round=[dict(role='HUMAN', api_role='user'),
        dict(role='BOT', api_role='assistant', generate=True)],
        reserved_roles=[dict(role='SYSTEM', api_role='system')]))
    def prepare_subset(config):
        loader = {k:v for k,v in config.items() if k not in ('infer_cfg','eval_cfg')}
        dataset = construct(loader)
        infer = config['infer_cfg']
        retriever = construct(infer['retriever'], dataset=dataset)
        ice = construct(infer['ice_template']) if 'ice_template' in infer else None
        template = construct(infer['prompt_template']) if 'prompt_template' in infer else None
        indices = retriever.retrieve()
        test = dataset.test
        output = dataset.reader.output_column
        if not len(test) or len(indices) != len(test):
            raise ValueError(f'{config["abbr"]}: empty or inconsistent data')
        if name in MATH_TEST_SPLITS:
            check_math_split(name, test[dataset.reader.input_columns[0]], test[output], options.get('limit'))
        selected_ids = limit_indices(name, test, output, options.get('limit'))
        for example_id in {j for i in selected_ids for j in indices[i]}:
            reference_answer(name, dataset.train[example_id][output])
        prompts, references = [], []
        for i in selected_ids:
            reference = test[i][output]
            reference_answer(name, reference)
            if name == 'gsm8k':
                from compass_plugins import gsm8k_scorer
                scorer = gsm8k_scorer()
                if not isinstance(reference, str) or scorer['extract_answer'](reference) == scorer['INVALID_ANS']:
                    raise ValueError('gsm8k: missing official numeric reference after ####')
            prompt = retriever.generate_prompt_for_generate_task(i,
                retriever.generate_ice(indices[i], ice), ice_template=ice, prompt_template=template)
            parsed = prompt if getattr(template, 'prompt_type', None) == 'raw_messages' else parser.parse_template(prompt, mode='gen')
            if isinstance(parsed, str):
                messages = [dict(role='user', content=parsed)]
            else:
                messages = [dict(role=p['role'], content=p.get('content', p.get('prompt'))) for p in parsed]
            if not messages or any(not isinstance(p['content'],str) for p in messages):
                raise ValueError('Malformed prompt')
            prompts.append(messages)
            references.append(reference)
        from compass_plugins import MathBenchCircularEvaluator
        if config['eval_cfg']['evaluator']['type'] is MathBenchCircularEvaluator:
            circular = MathBenchCircularEvaluator()
            if len(circular.complete_questions(references)) * len(circular.cp4) != len(references):
                raise ValueError(f'{config["abbr"]}: incomplete MathBench input rotation groups')
        return dict(config=config, prompts=prompts, references=references,
                    ids=selected_ids, test=test.select(selected_ids))

    tasks = []
    for config in load_configs(name, path, options):
        try:
            tasks.append(prepare_subset(config))
        except WORK_ERRORS as exc:
            if on_subset_error is None:
                raise
            on_subset_error(config['abbr'], exc)
    return tasks


def execute(name, tasks, config, folder, mappings):
    from run_suite import client, failure_details, generate_choice, save
    from opencompass.registry import TEXT_POSTPROCESSORS
    from compass_plugins import MathBenchCircularEvaluator, OfficialEvaluator, planned_metric_groups, strict_option
    from run_inputs import diagnostic, iter_inputs, check_inputs
    from evaluation_contracts import metric_coverage, metric_row, validate_metrics
    api = client(config['target'])
    def predict(item):
        choice = generate_choice(api, config['target'], item['messages'])
        return dict(id=item['sample_id'], messages=item['messages'], reference=item['reference'],
                    prediction=choice.message.content, finish_reason=choice.finish_reason)

    keep_going = config.get('continue_on_error', True)

    def evaluate_subset(task):
        spec = task['config']; abbr = spec['abbr']
        work = folder / abbr; work.mkdir()
        raw = work / 'samples.jsonl'
        predictions, references = [], []
        scored_ids = []
        planned = Counter()
        def inputs():
            for item in iter_inputs(task):
                planned.update(planned_metric_groups(name, item['reference']))
                yield item

        generated = scoring_records(raw, predict, inputs(), config.get('concurrency', 1), task['count'],
                      skip_errors=WORK_ERRORS if keep_going else (), progress_label=f'accuracy {name}/{abbr} target')
        for _, record in generated:
            if name == 'aime26':
                scored_ids.append(record['id'])
            predictions.append(record['prediction'])
            references.append(record['reference'])
        if not predictions:
            raise ValueError('No successful target responses')
        evaluator_cfg = spec['eval_cfg']
        pp = evaluator_cfg.get('pred_postprocessor')
        if pp:
            args = dict(pp); fn = args.pop('type')
            if isinstance(fn,str): fn = TEXT_POSTPROCESSORS.get(fn)
            predictions = [fn(p, **args) for p in predictions]
        if name == 'logiqa-zh': predictions = [strict_option(p) for p in predictions]
        evaluator = construct(evaluator_cfg['evaluator'])
        if isinstance(evaluator, MathBenchCircularEvaluator):
            planned.update(rotations=task['count'], questions=task['count']//len(evaluator.cp4))
        if isinstance(evaluator, OfficialEvaluator):
            evaluator.context = (config, work, mappings)
        result = evaluator.score(predictions=predictions, references=references)
        metrics = validate_metrics(name, result)
        check_inputs(task)
        assessed = getattr(evaluator, 'assessed_count', len(predictions))
        partial = assessed < task['count']
        report = work / 'metrics.json'
        if name in MATH_PROTOCOLS:
            protocol = MATH_PROTOCOLS[name]
        elif name == 'ceval':
            protocol = f"OpenCompass C-Eval 5-shot ({spec['reader_cfg']['test_split']})"
        elif name == 'cmrc2018':
            protocol = 'CMRC2018 official v5 (EM/F1)'
        elif name == 'logiqa-zh':
            protocol = 'LogiQA-zh zero-shot generation (strict A/B/C/D)'
        elif isinstance(evaluator, OfficialEvaluator):
            protocol = JUDGE_PROTOCOLS[name]
        else:
            protocol = 'OpenCompass'
        scored = getattr(evaluator, 'scored_count', assessed)
        coverage = dict(expected=task['count'], generated=len(predictions), assessed=assessed, scored=scored,
                        coverage=scored/task['count'], score_status='partial' if partial else 'complete')
        metric_counts = getattr(evaluator, 'metric_counts', {})
        result_rows = []
        denominators = {}
        for key, value in metrics.items():
            if key in metric_counts:
                group, used, unit = metric_counts[key]
                expected = planned[group]
            else:
                used, expected, unit = assessed, task['count'], 'samples'
            denominators[key] = metric_coverage(used, expected, unit)
            row = dict(framework='OpenCompass', dataset=name+'/'+abbr, metric=key, value=value,
                       source=str(report.relative_to(folder.parent)), scoring_protocol=protocol,
                       subset_coverage=coverage, score_status=coverage['score_status'], **denominators[key])
            result_rows.append(metric_row(name, row))
        extra = {}
        if name == 'aime26':
            if len(scored_ids) != len(result['details']):
                raise ValueError('aime26: evaluator detail count differs from the number of scored responses')
            extra['details'] = [dict(sample_id=sample_id, verdict=verdict)
                                for sample_id, verdict in zip(scored_ids, result['details'])]
        save(report, dict(scoring_protocol=protocol, opencompass_revision=REVISION,
                          evaluator=type(evaluator).__name__, dataset=name, subset=abbr, count=len(predictions),
                          **coverage, metrics=metrics, metric_denominators=denominators, **extra))
        return result_rows, partial

    rows = []
    failures = []
    for task in tasks:
        try:
            result_rows, partial = evaluate_subset(task)
            rows.extend(result_rows)
            save(folder/'metrics.partial.json', rows)
            if partial:
                raise ValueError('Partial score: see subset metrics.json for coverage')
        except WORK_ERRORS as exc:
            if not keep_going:
                raise
            failures.append(dict(subset=task['config']['abbr'], error_type=type(exc).__name__,
                                 detail=failure_details(exc, config)))
            try:
                save(folder/'subset-errors.json', failures)
            except OSError as log_error:
                diagnostic(f'Could not save subset diagnostics: {type(log_error).__name__}')
    if failures:
        # Carry the evidence to the run journal even if a dataset-local file failed.
        raise IncompleteSubsets(rows, failures)
    return rows
