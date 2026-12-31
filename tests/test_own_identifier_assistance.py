import unittest
from model_backends import GenerationRequest
from own_identifier_assistance import restore
from scripts.own_code_data import row


class IdentifierAssistanceTests(unittest.TestCase):
    def test_changes_only_identifiers_in_each_language(self):
        for language in ('python','javascript','cpp'):
            for operation in ('add','subtract','multiply','maximum'):
                before=row(language,operation,'fn_a',('x','y'),0,'train')
                after=row(language,operation,'fn_e',('left','right'),0,'development')
                self.assertEqual(restore(before['answer'],GenerationRequest(**after['request'])),after['answer'])

    def test_rejects_capture_unbound_names_ambiguous_signature_and_nested_scopes(self):
        invalid=[('def f(x, y):\n    return max(x, y)\n','Implement g(max, other).'),
                 ('def f(x, y):\n    return a + b\n','Implement g(left, right).'),
                 ('def f(x, y):\n    return x + y\n','Implement g(a, b) and h(a, b).'),
                 ('def f(x, y):\n    return sum(x for x in y)\n','Implement g(left, right).')]
        for code,prompt in invalid:
            with self.assertRaises(ValueError):restore(code,GenerationRequest(prompt=prompt))

    def test_simultaneous_swap_and_string_literals_are_preserved(self):
        request=GenerationRequest(prompt='Implement g(y, x).')
        self.assertEqual(restore('def f(x, y):\n    return x - y\n',request),'def g(y, x):\n    return y - x\n')
        request=GenerationRequest(prompt='@language javascript\nImplement g(left, right).')
        self.assertEqual(restore('function f(x, y) {\n    return "x y";\n}\n',request),'function g(left, right) {\n    return "x y";\n}\n')

    def test_cli_rejects_corrupt_model_and_unknown_language(self):
        import subprocess,sys,tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bad.nppaicode';path.write_bytes(b'bad')
            base=[sys.executable,'scripts/generate_own_code.py','--model',str(path),'--prompt','Implement f(a, b).']
            r=subprocess.run(base+['--language','python'],capture_output=True,text=True)
            self.assertEqual(r.returncode,2)
            self.assertNotIn('Traceback',r.stderr)
            r=subprocess.run(base+['--language','ruby'],capture_output=True,text=True)
            self.assertEqual(r.returncode,2)

    def test_signature_normalization_never_changes_the_instruction(self):
        from own_identifier_assistance import canonical_request
        p=GenerationRequest(prompt='@language cpp\nImplement sum_two(left, right). Return the sum of the two integers.')
        q=canonical_request(p)
        self.assertEqual(q.prompt,'@language cpp\nImplement fn_a(a, b). Return the sum of the two integers.')
        self.assertEqual(p.prompt,'@language cpp\nImplement sum_two(left, right). Return the sum of the two integers.')
        with self.assertRaises(ValueError):canonical_request(GenerationRequest(prompt='Implement f(left, right). Return left.'))
