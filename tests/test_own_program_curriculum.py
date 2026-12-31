import ast
import itertools
import unittest
from scripts.own_program_data import banks,HELD_OUT,PRIMITIVES,DESCRIPTIONS,expected
from model_backends import GenerationRequest
from own_code_engine import prompt_bytes


class ProgramCurriculumTests(unittest.TestCase):
    def test_graph_split_is_by_semantics_not_alias(self):
        data=banks()
        train={tuple(r['graph']) for r in data['composition_train']}
        development={tuple(r['graph']) for r in data['composition_development']}
        self.assertEqual(len(train),12)
        self.assertEqual(development,set(HELD_OUT))
        self.assertFalse(train&development)
        self.assertEqual(train|development,set(itertools.product(PRIMITIVES,repeat=2)))
        for name,rows in data.items():
            self.assertEqual(len(rows),len({r['id'] for r in rows}))
        self.assertFalse({r['request']['prompt'] for r in data['single_train']} & {r['request']['prompt'] for r in data['single_development']})

    def test_no_prompt_or_completion_is_silently_truncated(self):
        data=banks()
        for rows in data.values():
            for row in rows:
                prefix=prompt_bytes(GenerationRequest(**row['request']))
                self.assertLessEqual(len(prefix)+1+512,1024)
                self.assertLess(len(row['answer'].encode()),512)
                self.assertNotIn('expected',row['request'])
                if row['language']=='python':
                    tree=ast.parse(row['answer'])
                    functions=[x.name for x in tree.body if isinstance(x,ast.FunctionDef)]
                    self.assertIn('process',functions)
                    self.assertEqual(len(functions),3 if row['kind']=='composition' else 1)

    def test_reference_values_are_known_math_not_generated_code_execution(self):
        self.assertEqual(expected('factorial',7,0),5040)
        self.assertEqual(expected('gcd',-12,18),6)
        self.assertEqual(expected('integer_average',-5,0),-2)
        self.assertEqual(expected('digit_sum',-95,0),14)
        self.assertEqual(expected('count_even_range',-3,3),3)
        self.assertEqual(len(DESCRIPTIONS),12)
        for rows in banks().values():
            for row in rows:
                self.assertTrue(any(c['expected']!=0 for c in row['cases']))

    def test_primary_held_out_graphs_have_new_observed_semantics(self):
        data=banks()
        train={tuple(c['expected'] for c in r['cases']) for r in data['composition_train']}
        for row in data['composition_development']:
            self.assertNotIn(tuple(c['expected'] for c in row['cases']),train)

    def test_gate_requires_real_execution_gains_and_per_case_retention(self):
        from scripts.train_own_program_engine import groups,decision,manifest,schedule
        m=manifest()
        self.assertEqual(len(schedule(m)),3072)
        self.assertEqual(schedule(m),schedule(m))
        def arm(good):
            return dict(groups={group:[dict(id=t['id'],functional_status=0 if good or group.startswith('v1_') else 1) for t in tasks]
                                for group,tasks in groups().items()})
        report=dict(validator_image=None,arms=dict(source=arm(False),candidate=arm(True)))
        self.assertEqual(decision(report)['status'],'not_measured')
        report['validator_image']='sha256:'+'a'*64
        self.assertEqual(decision(report)['status'],'development_gate_passed')
        report['arms']['candidate']['groups']['v1_assisted_retention'][0]['functional_status']=1
        self.assertEqual(decision(report)['status'],'rejected')
        self.assertFalse(decision(report)['promotion'])
        report['arms']['candidate']['groups']['v1_assisted_retention']=[]
        with self.assertRaisesRegex(ValueError,'missing'):decision(report)

    def test_three_function_assembly_is_not_a_single_function_or_comment(self):
        from scripts.audit_program_structure import assembled
        from scripts.own_program_data import composition_source
        for language in ('python','javascript','cpp'):
            self.assertTrue(assembled(composition_source(language,'add','multiply'),language))
            self.assertFalse(assembled('def process(a, b):\n    return (a + b) * b\n',language))
        self.assertFalse(assembled('function process(a,b) { return "first_step(a,b) second_step(a,b)"; }','javascript'))
