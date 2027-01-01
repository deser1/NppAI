import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import program_validate as validator
ROOT=Path(__file__).resolve().parents[1]


class ProgramValidationContracts(unittest.TestCase):
    def setUp(self):
        self.profile=json.loads((ROOT/'validation/program-profiles/python.json').read_text())
        self.cases=[dict(stdin='2 3\n',stdout='5\n')]
        self.image='sha256:'+'a'*64

    def test_explicit_language_and_bounded_profile(self):
        self.assertEqual(validator.checked_profile(self.profile,'python'),self.profile)
        for changes in (dict(language='cpp'),dict(source='../main.py'),dict(source='/tmp/main.py'),dict(build='sh -c command'),dict(run=[])):
            with self.assertRaises(ValueError):validator.checked_profile(dict(self.profile,**changes),'python')
        for value in ([],{},[dict(stdin='x',stdout=3)],[dict(stdin='x',stdout='y',command='cmd')]):
            with self.assertRaises(ValueError):validator.checked_cases(value)

    def test_isolated_local_only_container(self):
        args=validator.docker_command('docker','unix:///var/run/docker.sock',self.image,'fixture')
        for flag in ('--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=65534:65534','--pull=never'):
            self.assertIn(flag,args)
        for flag in ('--mount','-v','--volume','--privileged','--env','--env-file'):self.assertNotIn(flag,args)
        with self.assertRaises(ValueError):validator.docker_command('docker','tcp://remote:2375',self.image,'fixture')
        with self.assertRaises(ValueError):validator.docker_command('docker','unix:///var/run/docker.sock','latest','fixture')

    def test_cancelled_request_never_launches_container(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cancel';path.touch()
            with patch.object(validator.subprocess,'Popen') as launch:
                self.assertEqual(validator.validate('print(5)','tests',self.cases,self.image,self.profile,'python',path)[0],3)
                launch.assert_not_called()


@unittest.skipUnless(os.getenv('NPPAI_PROGRAM_INTEGRATION')=='1','actual Docker tests run in dedicated CI')
class RealProgramTests(unittest.TestCase):
    def setUp(self):
        self.image=os.environ['NPPAI_VALIDATION_IMAGE']
        self.cases=json.loads((ROOT/'validation/program-sum-tests.json').read_text())

    def validate(self,source,language='python',phase='tests',cases=None,profile=None):
        profile=profile or json.loads((ROOT/f'validation/program-profiles/{language}.json').read_text())
        return validator.validate(source,phase,self.cases if cases is None else cases,self.image,profile,language)

    def test_complete_authored_programs_compile_and_run_in_four_languages(self):
        programs={
            'python':'a, b = map(int, input().split())\nprint(a + b)\n',
            'javascript':"const fs = require('fs');\nconst [a,b] = fs.readFileSync(0,'utf8').trim().split(/\\s+/).map(Number);\nconsole.log(a+b);\n",
            'cpp':'#include <iostream>\nint main() { int a,b; std::cin >> a >> b; std::cout << a+b << "\\n"; }\n',
            'rust':'use std::io::{self, Read};\nfn main() { let mut s=String::new(); io::stdin().read_to_string(&mut s).unwrap(); let n:Vec<i32>=s.split_whitespace().map(|x| x.parse().unwrap()).collect(); println!("{}", n[0]+n[1]); }\n',
        }
        for language,source in programs.items():
            with self.subTest(language=language):
                self.assertEqual(self.validate(source,language,'syntax')[0],0)
                status,message=self.validate(source,language)
                self.assertEqual(status,0,message)
                self.assertEqual(self.validate(source,language,cases=[dict(stdin='2 3\n',stdout='WRONG\n')])[0],1)

    def test_syntax_error_wrong_algorithm_premature_exit_and_timeout_fail(self):
        for source in ('a = (','a,b=map(int,input().split());print(a-b)','import sys;sys.exit(0)','while True: pass'):
            with self.subTest(source=source):self.assertEqual(self.validate(source)[0],1)

    def test_missing_runtime_is_infrastructure_failure(self):
        profile=json.loads((ROOT/'validation/program-profiles/python.json').read_text())
        profile['build']=[];profile['run']=['nppai-nonexistent-runtime']
        self.assertEqual(self.validate('print(5)',profile=profile)[0],2)
