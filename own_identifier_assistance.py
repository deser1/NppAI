"""Optional mechanical identifier restoration for single-return functions.

This is compiler assistance, not learned copying. It never selects/replaces an
operation, reads examples/tests or executes code. Complex scopes fail closed.
"""
import ast
import builtins
import io
import keyword
import re
import tokenize

IDENT=r'[A-Za-z_][A-Za-z0-9_]*'
JS=re.compile(r'^\s*function\s+('+IDENT+r')\s*\(([^()]*)\)\s*\{\s*return\s+([^;{}]+);\s*\}\s*$',re.S)
CPP=re.compile(r'^\s*(?:int|long long|double|float|bool|auto)\s+('+IDENT+r')\s*\(([^()]*)\)\s*\{\s*return\s+([^;{}]+);\s*\}\s*$',re.S)
TOKENS=re.compile(r'''(?P<opaque>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//[^\n]*|/\*.*?\*/)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<other>.)''',re.S)
RESERVED=set(keyword.kwlist)|set('int long double float bool auto return function const let var if else true false null void class new delete'.split())


def requested(payload):
    marker=re.match(r'@language\s+(\S+)\s*\n',payload.prompt)
    language=marker[1] if marker else 'python'
    matches=re.findall(r'\b('+IDENT+r')\(\s*('+IDENT+r'(?:\s*,\s*'+IDENT+r')*)?\s*\)',payload.prompt)
    signatures={(name,tuple(a.strip() for a in args.split(',')) if args else ()) for name,args in matches}
    if len(signatures)!=1:raise ValueError('Identifier assistance needs one explicit function signature')
    name,args=next(iter(signatures))
    if len(set((name,)+args))!=len(args)+1 or any(n in RESERVED for n in (name,)+args):
        raise ValueError('Ambiguous or reserved requested identifiers')
    return language,name,args


def names_in_expression(text):
    return {m['name'] for m in TOKENS.finditer(text) if m['name']}


def restore(code,payload):
    language,name,args=requested(payload)
    if language=='python':
        tree=ast.parse(code)
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):raise ValueError('Single function required')
        f=tree.body[0];a=f.args
        if (len(f.body)!=1 or not isinstance(f.body[0],ast.Return) or f.body[0].value is None
            or a.posonlyargs or a.kwonlyargs or a.kwarg or a.vararg or a.defaults or f.decorator_list
            or f.returns or any(x.annotation for x in a.args)):
            raise ValueError('Complex Python scopes are not restored')
        expression=f.body[0].value
        if any(isinstance(n,(ast.Lambda,ast.comprehension,ast.NamedExpr,ast.Await,ast.Yield,ast.Attribute,ast.keyword,ast.JoinedStr)) for n in ast.walk(expression)):
            raise ValueError('Nested/expression scopes are not restored')
        old_name=f.name;old_args=tuple(x.arg for x in a.args)
        loaded={n.id for n in ast.walk(expression) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
        free=loaded-set(old_args)
        if not free<=set(vars(builtins)):raise ValueError('Unbound source identifiers cannot be repaired')
    elif language in ('javascript','cpp'):
        match=(JS if language=='javascript' else CPP).fullmatch(code)
        if not match:raise ValueError('Only single-return JS/C++ functions can be restored')
        old_name,parameters,expression=match.groups()
        if language=='javascript':
            old_args=tuple(a.strip() for a in parameters.split(',')) if parameters.strip() else ()
            if any(not re.fullmatch(IDENT,a) for a in old_args):raise ValueError('Simple parameters required')
            allowed={'Math','max','min','abs','true','false','null'}
        else:
            fields=parameters.split(',') if parameters.strip() else []
            parsed=[re.fullmatch(r'\s*(?:int|long long|double|float|bool)\s+('+IDENT+r')\s*',a) for a in fields]
            if any(p is None for p in parsed):raise ValueError('Simple typed parameters required')
            old_args=tuple(p[1] for p in parsed)
            allowed={'std','max','min','abs','true','false','int','long','double','float','bool'}
        if re.search(r'\.|::|`',expression):raise ValueError('Member/template expressions are not restored')
        free=names_in_expression(expression)-set(old_args)
        if not free<=allowed:raise ValueError('Unknown source bindings cannot be repaired')
    else:raise ValueError('Unsupported identifier assistance language')
    if len(args)!=len(old_args) or len(set((old_name,)+old_args))!=len(old_args)+1:
        raise ValueError('Identifier arity/identity mismatch')
    if free & set((name,)+args):raise ValueError('Requested identifiers would capture a free binding')
    mapping=dict(zip((old_name,)+old_args,(name,)+args))
    if language=='python':
        tokens=tokenize.generate_tokens(io.StringIO(code).readline)
        return tokenize.untokenize(t._replace(string=mapping.get(t.string,t.string)) if t.type==tokenize.NAME else t for t in tokens)
    return TOKENS.sub(lambda m:mapping.get(m['name'],m['name']) if m['name'] else m[0],code)


def canonical_request(payload):
    """Normalize only an explicit two-argument signature, never an operation.

    This is compiler assistance. It intentionally maps the exposed identifier
    views to familiar TRAIN signatures, not evidence of learned name transfer.
    """
    language,name,args=requested(payload)
    if payload.assistant_prefix or payload.context:
        raise ValueError('This initial signature profile requires an empty context and no assistant prefill')
    if len(args)!=2:raise ValueError('This initial assistance profile requires two arguments')
    signature=re.compile(r'\b'+re.escape(name)+r'\(\s*'+re.escape(args[0])+r'\s*,\s*'+re.escape(args[1])+r'\s*\)')
    outside=signature.sub('',payload.prompt)
    # Ambiguous natural-language variable references are not rewritten.
    for identifier in (name,)+args:
        if re.search(r'\b'+re.escape(identifier)+r'\b',outside):
            raise ValueError('Identifiers outside the signature require an explicit unambiguous task')
    return payload.model_copy(update={'prompt':signature.sub('fn_a(a, b)',payload.prompt)})


class IdentifierAssistedBackend:
    def __init__(self,backend,normalize_input=True):
        self.backend=backend
        self.normalize_input=normalize_input
        self.model_id=backend.model_id
        self.context_bytes=backend.context_bytes
        self.identifier_assistance=True

    def generate(self,payload):
        response=self.backend.generate(canonical_request(payload) if self.normalize_input else payload)
        return type(response).model_validate({**response.model_dump(), 'output':restore(response.output,payload)})
