"""Read retained outputs as data. Never execute, repair or rename generated code."""
import ast
import builtins
from collections import Counter
import hashlib
import json
from pathlib import Path
import symtable
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def classify(source):
    try:
        tree = ast.parse(source)
        table = symtable.symtable(source, '<candidate>', 'exec')
    except (SyntaxError, ValueError, RecursionError):
        return {'category': 'syntax_error', 'unbound_names': []}
    module_names = set(table.get_identifiers())
    unresolved = set()
    def visit(scope):
        for name in scope.get_identifiers():
            symbol = scope.lookup(name)
            if symbol.is_referenced() and symbol.is_global() and name not in module_names and name not in vars(builtins):
                unresolved.add(name)
        for child in scope.get_children():
            visit(child)
    visit(table)
    returns = [node for node in ast.walk(tree) if isinstance(node, ast.Return) and node.value is not None]
    if unresolved:
        category = 'unbound_names'
    elif any(isinstance(n.value, ast.Name) and n.value.id in ('sum', 'all', 'abs', 'max', 'min', 'len', 'reversed') for n in returns):
        category = 'builtin_callable_return'
    elif not returns:
        category = 'no_value_return'
    else:
        category = 'other_output'  # AST cannot establish semantic correctness.
    return {'category': category, 'unbound_names': sorted(unresolved)}


def audit():
    directory = ROOT/'docs/evidence/neutral-binding-v1'
    manifest = json.loads((directory/'manifest.json').read_bytes())
    raw = (directory/'raw.zip').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != manifest['archive_sha256']:
        raise ValueError('Retained archive changed')
    with zipfile.ZipFile(directory/'raw.zip') as archive:
        report_bytes = archive.read('report.json')
    if hashlib.sha256(report_bytes).hexdigest() != manifest['files']['report.json']:
        raise ValueError('Raw report changed')
    report = json.loads(report_bytes)
    result = {'archive_sha256': digest, 'report_sha256': hashlib.sha256(report_bytes).hexdigest(),
              'scope': 'Exposed historical development; syntactic categories are not a causal diagnosis.', 'arms': {}}
    for arm, data in report['arms'].items():
        rows = []
        for row in data['groups']['development']:
            if 'args1' not in row['id'] and not row['id'].endswith('long-args'):
                continue
            if hashlib.sha256(row['output'].encode()).hexdigest() != row['output_sha256']:
                raise ValueError('Output identity mismatch')
            rows.append({'id': row['id'], 'output_sha256': row['output_sha256'],
                         'functional_status': row['functional_status'], **classify(row['output'])})
        if len(rows) != 60:
            raise ValueError('Incomplete argument readout')
        result['arms'][arm] = {'total': len(rows), 'functional_passed': sum(r['functional_status']==0 for r in rows),
                              'categories': dict(sorted(Counter(r['category'] for r in rows).items())), 'rows': rows}
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit(), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
