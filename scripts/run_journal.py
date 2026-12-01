"""Explicit run lifecycle, independent of dataset state aggregation."""
import errno
import json
import os
import stat
import sys
from uuid import uuid4
from datetime import datetime, timezone

from evaluation_contracts import IncompleteSubsets, dataset_namespace, metric_row
from run_inputs import diagnostic


def apply_access(path, source, mode):
    """Apply source identities before mode bits (chown may clear setgid)."""
    original = source.stat()
    current = path.stat()
    if (current.st_uid,current.st_gid) != (original.st_uid,original.st_gid):
        os.chown(path,original.st_uid,original.st_gid)
    if sys.platform.startswith('linux'):
        # chmod changes the ACL mask, but leaves inherited named entries intact.
        keys = ['system.posix_acl_access']
        if stat.S_ISDIR(original.st_mode):
            keys.append('system.posix_acl_default')
        for key in keys:
            try:
                value = os.getxattr(source,key)
            except OSError as exc:
                if exc.errno not in (errno.ENODATA,errno.ENOTSUP):
                    raise
                try:
                    os.removexattr(path,key)
                except OSError as missing:
                    if missing.errno not in (errno.ENODATA,errno.ENOTSUP):
                        raise
            else:
                os.setxattr(path,key,value)
    path.chmod(mode)


def atomic_json(path, value):
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        original = path.stat()
    except FileNotFoundError:
        original = None
    # Keep replacement bytes private until access metadata is restored.
    fd = os.open(temporary,os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                 0o600 if original is not None else 0o666)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',errors='backslashreplace') as output:
            json.dump(value,output,indent=2,ensure_ascii=False,allow_nan=False)
            output.write('\n')
        if original is not None:
            apply_access(temporary,path,original.st_mode & 0o777)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class JournalWriteError(OSError):
    """A shared run checkpoint could not be committed."""


def read_partial_snapshot(root, name):
    path = root/name/'metrics.partial.json'
    try:
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError('expected a list of metric rows')
    except FileNotFoundError:
        return None, []
    except (OSError, ValueError, RecursionError) as err:
        # Do not put arbitrary file contents or private paths in diagnostics.
        warning = f'Could not restore {path.name}: {type(err).__name__}'
        if isinstance(err, json.JSONDecodeError):
            warning += f' at line {err.lineno}, column {err.colno}'
        return None, [(err, warning)]

    recovered = []
    issues = []
    for index, row in enumerate(rows, start=1):
        try:
            recovered.append(metric_row(name, row))
        except (ValueError, RecursionError) as err:
            issues.append((err, f'{path.name} row {index}: {err}'))
    return recovered, issues


def compact_score(name, row):
    score = dict(subset=row['dataset'].removeprefix(name + '/'), metric=row['metric'], value=row['value'])
    if 'score_status' in row:
        score['score_status'] = row['score_status']
    if 'scored' in row:
        score.update(scored=row['scored'], expected=row['expected'], unit=row.get('unit', 'samples'))
    return score


def compact_accuracy_results(selected, journal, *, errors=None, partial_root=None):
    """Live checkpoints are strict. During recovery retain each independently valid score."""
    states, rows = journal['status'], journal['metrics']
    if not isinstance(states, dict) or not isinstance(rows, list):
        raise ValueError('Invalid accuracy status or metrics')
    results = {}
    restored = set()
    for name in selected:
        status = states.get(name)
        if not isinstance(status, str) or not status:
            if errors is None:
                raise ValueError(f'{name}: invalid accuracy dataset status')
            errors.append(f'{name}: invalid accuracy dataset status')
            status = 'unavailable'
        results[name] = dict(status=status, scores=[])
        if (partial_root is not None and status == 'running' and journal.get('active_dataset', name) == name
                and journal.get('overall_status') not in ('complete', 'failed', 'interrupted', 'validated')):
            partial, issues = read_partial_snapshot(partial_root, name)
            if issues:
                errors.extend(f'{name}: {detail}' for _, detail in issues)
                results[name]['status'] = 'unavailable'
            # Each partial file is a cumulative snapshot. A missing/unreadable file
            # leaves the journal rows in force; an explicit empty snapshot supersedes them.
            if partial is not None:
                restored.add(name)
                results[name]['scores'] = [compact_score(name, row) for row in partial]
    for index, row in enumerate(rows, 1):
        owner = None
        try:
            if isinstance(row, list) and len(row) >= 2:
                dataset, name = row[1], None
                source = row[4] if len(row) > 4 else None
            elif isinstance(row, dict):
                dataset, name, source = row.get('dataset'), row.get('run_dataset'), row.get('source')
            else:
                raise ValueError('Invalid accuracy metric row')
            if name is None and isinstance(dataset, str):
                name = dataset_namespace(dataset) or dataset_namespace(source) or dataset.partition('/')[0]
            if not isinstance(name, str) or name not in results:
                raise ValueError('Unknown accuracy dataset')
            owner = name
            if name not in restored:
                normalized = metric_row(name, row, archived_summary=errors is not None)
                results[name]['scores'].append(compact_score(name, normalized))
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            if errors is None:
                raise
            if owner is not None:
                results[owner]['status'] = 'unavailable'
            errors.append(f'{owner or "unknown dataset"}, metric row {index}: {exc}')
    return results


class RunJournal:
    def __init__(self, root, selected, available):
        self.root = root
        self._summary_published = False
        self.last_error = None
        self.selected = list(selected)
        self.data = dict(schema_version=2, overall_status='preparing',
            setup={'stages':list(selected), 'tasks':{}, 'snapshot_complete':False},
            phase='configuration', active_dataset=None, errors=[],
            status={n:('pending' if n in selected else 'skipped') for n in available},metrics=[])

    def flush(self):
        self.data['accuracy_results'] = compact_accuracy_results(self.selected, self.data)
        self.data['updated_at'] = datetime.now(timezone.utc).isoformat()
        self.write('summary.json', self.data)
        self._summary_published = True

    def write(self, name, data):
        try:
            atomic_json(self.root/name, data)
        except OSError as exc:
            raise JournalWriteError(f'{self.root/name}: {exc}') from exc

    def checkpoint(self, phase, dataset=None, setup=None):
        self.data.update(phase=phase, active_dataset=dataset)
        if setup is not None:
            self.data['setup'] = setup
            self.write('setup.json', setup)
        self.flush()

    def error(self, exc, detail, *, flush=True, error_type=None, field=None, reason=None):
        if self.last_error is exc: return
        self.last_error = exc
        self.data['errors'].append(dict(phase=self.data['phase'],
            dataset=self.data['active_dataset'], type=error_type or type(exc).__name__, detail=detail))
        if field is not None:
            self.data['errors'][-1].update(field=field, reason=reason)
        if flush:
            self.flush()

    def ready(self, setup, validate_only=False):
        if validate_only:
            # A published validated summary promises this artifact is available.
            atomic_json(self.root/'validation.json', dict(status='passed', datasets=self.selected, api_calls=0))
        self.data['setup'] = setup
        self.data.update(phase='validated' if validate_only else 'execution', active_dataset=None)
        self.data['overall_status'] = 'validated' if validate_only else 'running'
        if validate_only:
            self.data['status'].update({n:'validated' for n in self.selected})
        self.flush()

    def start(self, name):
        if self.data['overall_status'] != 'running' or self.data['status'][name] != 'pending':
            raise ValueError('Invalid dataset start transition')
        self.data.update(phase='execution', active_dataset=name)
        self.data['status'][name] = 'running'
        self.flush()

    def read_partial_metrics(self, name):
        rows, issues = read_partial_snapshot(self.root, name)
        for exc, detail in issues:
            self.error(exc, detail, flush=False)
            if rows is None:
                diagnostic(detail)
        return rows

    def merge_metrics(self, name, rows):
        replacement = [dict(metric_row(name, row), run_dataset=name) for row in rows]
        others = [row for row in self.data['metrics'] if row.get('run_dataset') != name]
        self.data['metrics'] = others + replacement

    def _dataset_outcome(self, name, status, rows, error):
        # None means no in-memory result. An explicit empty list is authoritative.
        if isinstance(error, IncompleteSubsets):
            rows = error.rows
        elif rows is None and self.data['status'][name] == 'running':
            rows = self.read_partial_metrics(name)
        if rows is not None:
            self.merge_metrics(name, rows)
        self.data['status'][name] = status

    def record(self, name, rows=None, error=None, *, error_type=None):
        if rows is None and error is None:
            raise ValueError('A successful dataset must supply its score rows')
        status = 'complete' if error is None else 'failed: ' + (error_type or type(error).__name__)
        self._dataset_outcome(name, status, rows, error)
        self.data['active_dataset'] = None
        self.flush()

    def finish(self):
        self.data.update(phase='finished', active_dataset=None)
        states = [self.data['status'][n] for n in self.selected]
        self.data['overall_status'] = 'complete' if all(s=='complete' for s in states) else 'failed'
        self.data['status'].update({n:'not_run' for n,s in self.data['status'].items() if s=='pending'})
        self.flush()

    def terminate(self, interrupted=False, *, error=None, detail=None):
        if interrupted:
            # A signal can land on either side of summary.json's atomic replace.
            # Start from the published state, even if the interrupted writer had
            # already changed its in-memory status or active dataset.
            try:
                self.data = json.loads((self.root/'summary.json').read_text())
            except FileNotFoundError:
                # Before the first replace, the registered initial state is authoritative.
                if self._summary_published:
                    raise
            if self.data['overall_status'] in ('complete', 'validated', 'failed', 'interrupted'):
                return
        status = 'interrupted' if interrupted else 'failed'
        name = self.data['active_dataset']
        if name and self.data['status'][name] == 'running':
            self._dataset_outcome(name, status, None, error)
        if error is not None:
            self.error(error, detail, flush=False)
        self.data['overall_status'] = status
        self.data['status'].update({n: 'not_run' for n, state in self.data['status'].items() if state == 'pending'})
        self.flush()
