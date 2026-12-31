import math
import unittest
import torch
from own_code_engine import CodeModel,Config,prompt_bytes
from model_backends import GenerationRequest
from scripts.widen_own_code_engine import widen,parity,state_digest
from scripts.own_semantic_data import banks,foil,TRAIN_GRAPHS
from scripts.own_program_data import banks as v2_banks,composition_row


class SemanticCurriculumTests(unittest.TestCase):
    def test_graphs_and_utterances_stay_out_of_optimization(self):
        data=banks()
        train=data['single_train']+data['composition_train']
        held=data['single_heldout']+data['composition_heldout']
        normalize=lambda s:' '.join(s.split())
        trained={normalize(r['request']['prompt']) for r in train}
        self.assertFalse(trained & {normalize(r['request']['prompt']) for r in held})
        v2=v2_banks()
        for name in ('single_development','composition_development','composition_wording_development'):
            self.assertFalse(trained & {normalize(r['request']['prompt']) for r in v2[name]})
        self.assertEqual(len(data['single_train']),576)
        self.assertEqual(len(data['composition_train']),576)
        self.assertEqual(len(data['single_heldout']),72)
        self.assertEqual(len(data['composition_heldout']),24)
        for row in data['composition_train']:
            self.assertIn(tuple(row['graph']),TRAIN_GRAPHS)
            for slot in (0,1):
                bad=foil(row,slot)
                self.assertIn(tuple(bad['foil_graph']),TRAIN_GRAPHS)
                self.assertNotEqual(bad['answer'],row['answer'])
                self.assertEqual(bad['request'],row['request'])
                other=composition_row(row['language'],*bad['foil_graph'],0)
                self.assertNotEqual([c['expected'] for c in other['cases']],[c['expected'] for c in row['cases']])

    def test_program_and_request_capacity(self):
        for rows in banks().values():
            for row in rows:
                self.assertLessEqual(len(prompt_bytes(GenerationRequest(**row['request'])))+1+512,1024)
                self.assertLess(len(row['answer'].encode()),512)


class WideningTests(unittest.TestCase):
    def test_initial_old_paths_are_near_equal_and_extra_channels_can_learn(self):
        torch.set_num_threads(1);torch.manual_seed(307)
        old=CodeModel(Config());before=state_digest(old)
        new=widen(old)
        self.assertEqual(new.config.dim,96)
        self.assertEqual(old.config.dim//old.config.heads,new.config.dim//new.config.heads)
        report=parity(old,new,[([257,65,66,67,258],3)])
        self.assertLess(report['max_absolute_logit_difference'],.001)
        self.assertEqual(state_digest(old),before)
        self.assertGreater(sum(p.numel() for p in new.parameters()),sum(p.numel() for p in old.parameters()))
        new.train();new(torch.tensor([[257,65,66]])).square().mean().backward()
        self.assertGreater(float(new.embedding.weight.grad[:,64:].abs().sum()),0)

class ContrastiveObjectiveTests(unittest.TestCase):
    def test_correct_role_is_rewarded_and_control_ignores_foils(self):
        from scripts.train_own_semantics import objective,completion_nll,schedule
        nll=torch.ones(16,requires_grad=True)
        objective(nll,'contrastive').backward()
        self.assertTrue(bool((nll.grad[8:12]>0).all()))
        self.assertTrue(bool((nll.grad[12:]<0).all()))
        nll=torch.ones(16,requires_grad=True);objective(nll,'control').backward()
        self.assertTrue(bool((nll.grad[12:]==0).all()))
        self.assertEqual(schedule(2),schedule(2))
        logits=torch.zeros(1,3,259);targets=torch.tensor([[-100,65,258]])
        self.assertAlmostEqual(float(completion_nll(logits,targets)),math.log(259),places=5)
