import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from own_code_validation import validate
from scripts.own_code_data import banks


class OwnCodeValidationTests(unittest.TestCase):
    def test_candidate_only_enters_restricted_container_without_expected_answers(self):
        row=banks()[0][0]
        response=SimpleNamespace(returncode=0,stdout=json.dumps([c['expected'] for c in row['cases']]))
        with patch('own_code_validation.subprocess.run',return_value=response) as run:
            self.assertEqual(validate(row['answer'],row,'sha256:'+'a'*64),0)
            cmd=run.call_args_list[0].args[0]
            self.assertIn('--network=none',cmd);self.assertIn('--read-only',cmd)
            self.assertNotIn('--privileged',cmd)
            payload=json.loads(run.call_args_list[0].kwargs['input'])
            self.assertEqual(set(payload),{'source','language','function','arguments'})
            self.assertNotIn('expected',payload)
            self.assertNotIn('NPPAI_API_KEY',run.call_args_list[0].kwargs['env'])
            self.assertEqual(run.call_args_list[-1].args[0][-2],'-f')

    def test_infrastructure_and_wrong_output_are_distinct(self):
        row=banks()[0][0]
        for code,stdout,expected in ((125,'',2),(1,'',1),(0,'[true]',1),(0,'success',1),(0,'[]',1)):
            with patch('own_code_validation.subprocess.run',return_value=SimpleNamespace(returncode=code,stdout=stdout)):
                self.assertEqual(validate(row['answer'],row,'sha256:'+'a'*64),expected)
        with self.assertRaises(ValueError):validate(row['answer'],row,'ubuntu:latest')
