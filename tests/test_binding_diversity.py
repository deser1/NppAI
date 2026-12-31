import ast
import unittest
from scripts.audit_binding_failures import audit, classify
from scripts.binding_diversity_data import ARGUMENT_PAIRS, renamed, training_views


class BindingDiversityTests(unittest.TestCase):
    def test_detects_actual_unbound_comprehension_and_callable_failures(self):
        self.assertEqual(classify('def f(ee):\n return sum(x*x for x in aa)')['unbound_names'], ['aa'])
        self.assertEqual(classify('def f(ee):\n return sum(x*x for x in ee)')['category'], 'other_output')
        self.assertEqual(classify('def f(ee):\n return sum')['category'], 'builtin_callable_return')
        self.assertEqual(classify('def f(ee):\n b)')['category'], 'syntax_error')

    def test_every_target_binds_renamed_arguments_without_changing_operation(self):
        bank = training_views()
        self.assertEqual(len(bank), 144)
        for row in bank:
            for pair in ARGUMENT_PAIRS:
                changed = renamed(row, pair)
                self.assertEqual(changed['arguments'], list(pair[:len(row['arguments'])]))
                self.assertEqual(classify(changed['answer'])['category'], 'other_output')
                self.assertEqual(classify(changed['answer'])['unbound_names'], [])
                self.assertEqual(changed['cases'], row['cases'])
                # Round-trip renaming recovers the exact authored TRAIN AST.
                back = renamed(changed, row['arguments'])
                self.assertEqual(ast.dump(ast.parse(back['answer'])), ast.dump(ast.parse(row['answer'])))
        self.assertFalse({'ee','ff','input_left','input_right'} & {a for p in ARGUMENT_PAIRS for a in p})

    def test_complete_retained_readout(self):
        result = audit()
        for data in result['arms'].values():
            self.assertEqual(data['total'],60)
            self.assertEqual(data['functional_passed'],0)
            self.assertEqual(sum(data['categories'].values()),60)

    def test_gate_requires_functional_gain_and_every_retained_hit(self):
        from scripts.binding_diversity_training import decision
        from scripts.neutral_binding_training import groups
        dev=groups()['development']
        def arm(good=False):
            return dict(groups=dict(development=[dict(id=r['id'],functional_status=0 if good and r['primary'] else 1) for r in dev],
                original=[dict(id='old',metrics=dict(exact=True))],factorial=[dict(id='fact',functional_status=0)]))
        r=dict(validator_image=None,arms={n:arm() for n in ('source','jitter_control','diverse_arguments')})
        self.assertEqual(decision(r)['status'],'not_measured')
        r['validator_image']='sha256:'+'a'*64
        self.assertEqual(decision(r)['status'],'rejected')
        r['arms']['diverse_arguments']=arm(True)
        self.assertTrue(decision(r)['eligible_for_fresh_evaluation'])
        self.assertFalse(decision(r)['promotion'])
        r['arms']['diverse_arguments']['groups']['factorial'][0]['functional_status']=1
        self.assertEqual(decision(r)['status'],'rejected')
        r['arms']['diverse_arguments']['groups']['original']=[]
        with self.assertRaisesRegex(ValueError,'missing'): decision(r)

    def test_schedule_is_frozen_and_covers_each_alias(self):
        from scripts.binding_diversity_training import draws,load_manifest
        m=load_manifest()
        schedule=draws(m)
        self.assertEqual(schedule,draws(m))
        self.assertEqual(len(schedule),1024)
        self.assertEqual({a for d in schedule for a in d['aliases']},set(range(16)))
        for d in schedule:
            self.assertEqual(list(map(len,[d['original'],d['factorial'],d['bodies']])),[2,2,4])
