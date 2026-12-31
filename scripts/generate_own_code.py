"""Generate source with the own frozen NppAI engine; never execute the result."""
import argparse
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--language',choices=('python','javascript','cpp'),required=True)
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--restore-identifiers',action='store_true')
    parser.add_argument('--max-new-tokens',type=int,default=512)
    a=parser.parse_args()
    try:
        import torch
        from model_backends import GenerationRequest
        from own_code_engine import OwnCodeBackend
        torch.set_num_threads(2)
        backend=OwnCodeBackend(a.model)
        if a.restore_identifiers:
            from own_identifier_assistance import IdentifierAssistedBackend
            backend=IdentifierAssistedBackend(backend)
        result=backend.generate(GenerationRequest(prompt='@language '+a.language+'\n'+a.prompt,max_new_tokens=a.max_new_tokens))
        if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
        sys.stdout.write(result.output)
    except ImportError:
        parser.exit(2,'Install requirements-code-engine.txt before running the own engine.\n')
    except (OSError,ValueError,RuntimeError,zipfile.BadZipFile,KeyError,TypeError) as exc:
        parser.exit(2,'NppAI own engine: '+str(exc)+'\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
