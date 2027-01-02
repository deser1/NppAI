import copy
import unittest
import torch
from own_code_engine import CodeModel,Config,prompt_bytes
from model_backends import GenerationRequest
from scripts.own_intent_program_data import banks,FAMILIES
from scripts.train_own_intent_program import hidden,intent_loss,schedule
from scripts.train_own_code_engine import sample


class OwnIntentProgramTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_authored_splits_and_no_silent_context_truncation(self):
        data=banks()
        self.assertEqual({k:len(v) for k,v in data.items()},dict(program_train=576,program_development=72,program_fresh=72))
        normalize=lambda s:' '.join(s.split())
        sets=[{normalize(r['request']['prompt']) for r in rows} for rows in data.values()]
        for i in range(len(sets)):
            for j in range(i):self.assertFalse(sets[i]&sets[j])
        for rows in data.values():
            self.assertEqual(set(r['family'] for r in rows),set(FAMILIES))
            for r in rows:
                request=GenerationRequest(**r['request'])
                self.assertLessEqual(len(prompt_bytes(request))+1+512,1024)
                self.assertLess(len(r['answer'].encode()),512)
                self.assertIn('main',r['answer']) if r['language']!='javascript' else self.assertIn('readFileSync',r['answer'])
                self.assertTrue(all(set(c)=={'stdin','stdout'} for c in r['program_cases']))
                self.assertNotIn(r['answer'],r['request']['prompt'])
                sample(r,1024)
        self.assertEqual(schedule(2),schedule(2))

    def test_auxiliary_recognition_never_sees_the_answer(self):
        torch.manual_seed(419)
        model=CodeModel(Config(dim=16,hidden=32,heads=2,layers=1,context=1024)).eval()
        row=banks()['program_train'][0]
        altered=copy.deepcopy(row);altered['answer']='a completely different answer\n'
        x,y=sample(row,1024);xx,yy=sample(altered,1024)
        position=int((y!=-100).int().argmax())
        self.assertEqual(position,int((yy!=-100).int().argmax()))
        self.assertTrue(torch.equal(x[:position+1],xx[:position+1]))
        with torch.no_grad():
            actual=hidden(model,x[None])
            torch.testing.assert_close(model.output(actual),model(x[None]),atol=0,rtol=0)
            torch.testing.assert_close(actual[0,position],hidden(model,xx[None])[0,position],atol=1e-6,rtol=1e-6)

    def test_both_heads_learn_but_only_joint_training_changes_generator_features(self):
        for arm in ('detached','joint'):
            features=torch.randn(3,16,requires_grad=True);head=torch.nn.Linear(16,len(FAMILIES))
            intent_loss(features,head,torch.tensor([0,1,2]),arm).backward()
            self.assertGreater(float(head.weight.grad.abs().sum()),0)
            if arm=='detached':self.assertIsNone(features.grad)
            else:self.assertGreater(float(features.grad.abs().sum()),0)
