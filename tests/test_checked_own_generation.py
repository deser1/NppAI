import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from scripts.generate_checked_code import test_profile,generate_checked,ProgramRejected


class CheckedOwnGenerationTests(unittest.TestCase):
    def setUp(self):
        self.profile=test_profile(dict(function='process',cases=[dict(args=[2,3],expected=5)]),'python')
        self.backend=Mock();self.backend.generate.return_value=SimpleNamespace(output='def process(a, b):\n    return a + b\n')
        self.image='sha256:'+'a'*64

    def test_only_a_measured_pass_returns_generated_code(self):
        validator=Mock(return_value=0)
        response=generate_checked(self.backend,object(),self.profile,self.image,validator)
        self.assertIs(response,self.backend.generate.return_value)
        validator.assert_called_once_with(response.output,self.profile,self.image)
        for status,error in ((1,ProgramRejected),(2,RuntimeError),(None,RuntimeError),(True,RuntimeError)):
            with self.assertRaises(error):generate_checked(self.backend,object(),self.profile,self.image,Mock(return_value=status))

    def test_malformed_tests_and_image_never_start_generation(self):
        for value in (dict(function='process()',cases=self.profile['cases']),
                      dict(function='process',cases=[dict(args=[True,3],expected=4)]),
                      dict(function='process',cases=[dict(args=[2,3],expected=True)]),
                      dict(function='process',cases=[])):
            with self.assertRaises(ValueError):test_profile(value,'python')
        with self.assertRaises(ValueError):generate_checked(self.backend,object(),self.profile,'latest',Mock())
        self.backend.generate.assert_not_called()

    def test_cli_failure_has_empty_stdout_and_distinct_exit_status(self):
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from scripts.generate_checked_code import main
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cases.json'
            path.write_text(json.dumps({k:self.profile[k] for k in ('function','cases')}))
            args=['generate_checked_code','--model','unused.nppaicode','--language','python',
                  '--prompt','Implement process(a, b). Add the arguments.', '--cases',str(path),'--image',self.image]
            for status,expected in ((1,3),(2,2)):
                output=io.StringIO()
                with patch('sys.argv',args),patch('own_code_engine.OwnCodeBackend',return_value=self.backend),patch('own_code_validation.validate',return_value=status),contextlib.redirect_stdout(output),contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:main()
                self.assertEqual(exc.exception.code,expected)
                self.assertEqual(output.getvalue(),'')
