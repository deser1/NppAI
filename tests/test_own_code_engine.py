import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import torch
from model_backends import GenerationRequest
from own_code_engine import (BOS,EOS,PAD,CodeModel,Config,OwnCodeBackend,load_model,prompt_bytes,save_model)
from scripts.own_code_data import banks
from scripts.train_own_code_engine import sample


class OwnCodeEngineTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_causal_attention_never_reads_future_bytes(self):
        torch.manual_seed(2)
        model=CodeModel(Config(dim=16,hidden=32,layers=1,context=128)).eval()
        left=torch.tensor([[BOS,65,66,67]])
        right=torch.tensor([[BOS,65,99,100]])
        with torch.no_grad():
            torch.testing.assert_close(model(left)[:,:2],model(right)[:,:2],atol=1e-6,rtol=1e-6)
            self.assertFalse(torch.allclose(model(left)[:,2:],model(right)[:,2:]))
        with self.assertRaises(ValueError):model(torch.zeros((1,129),dtype=torch.long))

    def test_utf8_language_and_supervision_boundaries(self):
        train,dev=banks()
        self.assertEqual(len(train),768);self.assertEqual(len(dev),48)
        self.assertFalse({r['request']['prompt'] for r in train}&{r['request']['prompt'] for r in dev})
        self.assertFalse({'fn_e','m','n','input_a','input_b'}&{v for r in train for v in [r['function']]+r['arguments']})
        for row in train+dev:
            request=GenerationRequest(**row['request']);prefix=prompt_bytes(request)
            self.assertIn(row['language'].encode(),prefix)
            x,y=sample(row,1024)
            self.assertEqual(x[0],BOS)
            self.assertTrue(torch.all(y[:len(prefix)]==-100))
            self.assertEqual(bytes(y[len(prefix):-1].tolist()).decode(),row['answer'])
            self.assertEqual(int(y[-1]),EOS)
        with self.assertRaises(ValueError):prompt_bytes(GenerationRequest(prompt='@language cobol\nx'))

    def test_roundtrip_checkpoint_hash_and_corruption(self):
        torch.manual_seed(3);model=CodeModel(Config(dim=16,hidden=32,layers=1,context=128))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'own.nppaicode';save_model(model,path,{'initialization':'random'})
            loaded,manifest,identity=load_model(path)
            self.assertEqual(identity,'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest())
            for k,v in model.state_dict().items():torch.testing.assert_close(v,loaded.state_dict()[k])
            with self.assertRaises(ValueError):save_model(model,path,{})
            with zipfile.ZipFile(path) as z:meta=z.read('manifest.json');weights=bytearray(z.read('weights.pt'))
            weights[-1]^=1
            with zipfile.ZipFile(path,'w') as z:z.writestr('manifest.json',meta);z.writestr('weights.pt',weights)
            with self.assertRaisesRegex(ValueError,'identity'):load_model(path)

    def test_no_truncated_empty_or_invalid_utf8_success(self):
        class Fake:
            class C:context=1024
            config=C()
            def __init__(self,tokens):self.tokens=iter(tokens)
            def __call__(self,tokens):
                out=torch.zeros((1,tokens.shape[1],259));out[0,-1,next(self.tokens)]=10;return out
        backend=object.__new__(OwnCodeBackend);backend.model_id='own-test'
        request=GenerationRequest(prompt='task',max_new_tokens=3)
        backend.model=Fake([65,66,EOS]);self.assertEqual(backend.generate(request).output,'AB')
        backend.model=Fake([65,65,65])
        with self.assertRaisesRegex(ValueError,'incomplete'):backend.generate(request)
        backend.model=Fake([EOS])
        with self.assertRaisesRegex(ValueError,'empty'):backend.generate(request)
        backend.model=Fake([255,EOS])
        with self.assertRaises(UnicodeError):backend.generate(request)

    def test_no_foreign_model_or_training_data_dependency_at_inference(self):
        import own_code_engine
        source=Path(own_code_engine.__file__).read_text()
        for word in ('transformers','ollama','own_code_data','huggingface','load_dataset'):
            self.assertNotIn(word,source)
