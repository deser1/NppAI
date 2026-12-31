import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from own_code_engine import CodeModel,Config,save_model
from scripts.start_nppai import connection_environment
import server_backend
from test_server_backend import call_app


class OwnCodeServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_checkpoint_health_and_explicit_service_routing(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'own.nppaicode'
            save_model(CodeModel(Config(dim=16,hidden=32,layers=1,context=1024)),path,{'initialization':'random fixture'})
            env=connection_environment(path,8001,{'NPPAI_PROMPT_BYTES':'256','NPPAI_PYTHON_FUNCTIONS':'1'})
            self.assertEqual(env['NPPAI_PLUGIN_MODE'],'online')
            self.assertNotIn('NPPAI_PROMPT_BYTES',env)
            with self.assertRaises(ValueError):connection_environment(path,8001,prompt_bytes=256)
            with patch.dict(os.environ,env,clear=True),patch.object(server_backend,'inference_backend',None):
                status,body,_=await call_app(b'','0',path='/api/v1/health',method='GET',extra_headers={'X-API-Key':env['NPPAI_API_KEY']})
                self.assertEqual(status,200)
                health=json.loads(body)
                self.assertEqual(health['backend'],'nppai-code-rope-v1')
                self.assertEqual(health['context_bytes'],1023)
                self.assertEqual(health['languages'],['python','javascript','cpp'])
                self.assertFalse(server_backend.inference_lock.locked())

    async def test_bad_checkpoint_is_not_ready(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bad.nppaicode';path.write_bytes(b'bad')
            env=connection_environment(path,8001)
            with patch.dict(os.environ,env,clear=True),patch.object(server_backend,'inference_backend',None):
                status,_,_=await call_app(b'','0',path='/api/v1/health',method='GET',extra_headers={'X-API-Key':env['NPPAI_API_KEY']})
                self.assertEqual(status,503)
                self.assertFalse(server_backend.inference_lock.locked())
