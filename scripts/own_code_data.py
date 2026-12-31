"""Small authored multilingual curriculum, not third-party code or model outputs.

Only this training module has reference programs. Inference never imports it.
Development changes identifiers; it is exposed, correlated same-family data.
"""
import hashlib
import itertools
import json

LANGUAGES=('python','javascript','cpp')
OPERATIONS={
 'add':('Return the sum of the two integers.','Zwróć sumę dwóch liczb całkowitych.'),
 'subtract':('Subtract the second integer from the first.','Odejmij drugą liczbę całkowitą od pierwszej.'),
 'multiply':('Return the product of the two integers.','Zwróć iloczyn dwóch liczb całkowitych.'),
 'maximum':('Return the larger of the two integers.','Zwróć większą z dwóch liczb całkowitych.'),
}
PAIRS=(('a','b'),('x','y'),('left','right'),('first','second'),('p','q'),('v','w'),('aa','bb'),('lhs','rhs'))


def expression(operation,a,b,language):
    if operation=='maximum':
        return f'max({a}, {b})' if language=='python' else f'{a} > {b} ? {a} : {b}'
    return f'{a} '+{'add':'+','subtract':'-','multiply':'*'}[operation]+f' {b}'


def reference(language,operation,name,a,b):
    expr=expression(operation,a,b,language)
    if language=='python':return f'def {name}({a}, {b}):\n    return {expr}\n'
    if language=='javascript':return f'function {name}({a}, {b}) {{\n    return {expr};\n}}\n'
    return f'int {name}(int {a}, int {b}) {{\n    return {expr};\n}}\n'


def row(language,operation,name,args,wording,split):
    a,b=args
    task=('Implement ' if wording==0 else 'Napisz funkcję ')+f'{name}({a}, {b}). '+OPERATIONS[operation][wording]
    cases=[]
    for x,y in ((0,0),(2,3),(-4,7),(9,-2),(-5,-3)):
        expected={'add':x+y,'subtract':x-y,'multiply':x*y,'maximum':max(x,y)}[operation]
        cases.append(dict(args=[x,y],expected=expected))
    return dict(id=f'{split}-{language}-{operation}-{name}-{a}-{wording}',language=language,operation=operation,
                function=name,arguments=list(args),request=dict(prompt=f'@language {language}\n'+task,max_new_tokens=192),
                answer=reference(language,operation,name,a,b),cases=cases,split=split)


def banks():
    train=[row(l,o,n,a,w,'train') for l,o,n,a,w in itertools.product(LANGUAGES,OPERATIONS,
           ('fn_a','fn_b','fn_c','fn_d'),PAIRS,(0,1))]
    dev=[row(l,o,n,a,w,'development') for l,o,n,a,w in itertools.product(LANGUAGES,OPERATIONS,
         ('fn_e',),(('m','n'),('input_a','input_b')),(0,1))]
    return train,dev


def digest(rows):
    return hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
