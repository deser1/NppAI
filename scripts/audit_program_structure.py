"""Read raw model replies, never execute them; gate actual three-function assembly."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from own_identifier_assistance import TOKENS
from scripts.train_own_program_engine import save


def assembled(code,language):
    if language=='python':
        try:tree=ast.parse(code)
        except (ValueError,SyntaxError,RecursionError):return False
        functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        if set(functions)!={'first_step','second_step','process'}:return False
        calls={n.func.id for n in ast.walk(functions['process']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
        return {'first_step','second_step'}<=calls
    if language not in ('javascript','cpp'):return False
    clean=''.join(' ' if m['opaque'] else m[0] for m in TOKENS.finditer(code))
    prefix='function' if language=='javascript' else 'int'
    names=re.findall(r'\b'+prefix+r'\s+([A-Za-z_]\w*)\s*\([^()]*\)\s*\{',clean)
    if sorted(names)!=['first_step','process','second_step']:return False
    match=re.search(r'\bprocess\s*\([^()]*\)\s*\{([^{}]*)\}',clean,re.S)
    return bool(match and all(re.search(r'\b'+name+r'\s*\(',match[1]) for name in ('first_step','second_step')))


def audit(directory):
    path=directory/'report.json';report=json.loads(path.read_bytes())
    if not report['complete']:raise ValueError('Incomplete functional readout')
    result=dict(raw_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),arms={},promotion=False)
    for arm,data in report['arms'].items():
        groups={}
        for group in ('composition_training_probes','composition_development','composition_wording_development'):
            rows=[]
            for row in data['groups'][group]:
                if row['output_sha256']!=hashlib.sha256(row['output'].encode()).hexdigest():raise ValueError('Raw output changed')
                shape=assembled(row['output'],row['language'])
                rows.append(dict(id=row['id'],language=row['language'],three_function_assembly=shape,
                                 functional_status=row['functional_status'],functional_and_structural=shape and row['functional_status']==0))
            groups[group]=dict(rows=rows,structural=sum(r['three_function_assembly'] for r in rows),
                               functional_and_structural=sum(r['functional_and_structural'] for r in rows))
        result['arms'][arm]=groups
    reasons=list(report['decision'].get('reasons',[]))
    if report['validator_image']:
        for group in ('composition_development','composition_wording_development'):
            candidate=result['arms']['candidate'][group]['functional_and_structural']
            source=result['arms']['source'][group]['functional_and_structural']
            if candidate<12 or candidate<=source:reasons.append('three-function functional gate failed: '+group)
        result['final_gate']=dict(status='rejected' if reasons else 'development_gate_passed',
                                  eligible_for_fresh_evaluation=not reasons,promotion=False,reasons=reasons)
    else:result['final_gate']=dict(status='not_measured',eligible_for_fresh_evaluation=False,promotion=False)
    save(directory/'program-structure.json',result)
    print(result['final_gate'],flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    audit(parser.parse_args().output)
