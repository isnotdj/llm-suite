import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_fat_tokenizers as prep


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PrepareTokenizers(unittest.TestCase):
    def test_validation_and_retry_leave_no_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = []
            argv = ['prepare']
            for name, arg, _ in prep.MODELS:
                source = root / arg
                source.mkdir()
                files = {'tokenizer.json': (name + '-tokens').encode(),
                         'config.json': b'{}',
                         'tokenizer_config.json': json.dumps({'tokenizer_class': 'TokenizersBackend'}).encode()}
                if arg != 'deepseek':
                    files['chat_template.jinja'] = b'template'
                for filename, payload in files.items():
                    (source / filename).write_bytes(payload)
                models.append((name, arg, {filename: sha(payload) for filename, payload in files.items()}))
                argv += ['--' + arg, str(source)]
            converted = (json.dumps({'tokenizer_class': 'PreTrainedTokenizerFast'},
                                    ensure_ascii=False, indent=2) + '\n').encode()
            overrides = {models[0][0]: {'chat_template.jinja': sha(prep.DEEPSEEK_TEMPLATE.encode())},
                         models[2][0]: {'tokenizer_config.json': sha(converted)}}
            output = root / 'out'
            argv += ['--output', str(output)]
            target = root/'qwen'/'tokenizer_config.json'
            original = target.read_bytes()
            target.write_text('{"tokenizer_class":"other"}')
            with patch.object(prep, 'MODELS', models), patch.object(prep, 'PREPARED_OVERRIDES', overrides), patch.object(sys, 'argv', argv):
                with self.assertRaisesRegex(ValueError, 'tokenizer_config.json'):
                    prep.main()
                self.assertFalse(output.exists())
                target.write_bytes(original)
                source_config = root/'glm'/'tokenizer_config.json'
                source_bytes = source_config.read_bytes()
                source_config.chmod(0o444)
                prep.main()
                self.assertEqual(source_config.read_bytes(), source_bytes)
                self.assertEqual(source_config.stat().st_mode & 0o777, 0o444)
                prep.verify_prepared(output)
                for name, filename in [(models[1][0], 'chat_template.jinja'),
                                       (models[2][0], 'tokenizer_config.json'),
                                       (models[0][0], 'chat_template.jinja')]:
                    path = output/name/filename
                    data = path.read_bytes()
                    path.write_bytes(data + b'x')
                    with self.assertRaisesRegex(ValueError, filename):
                        prep.verify_prepared(output)
                    path.write_bytes(data)
                (output/models[1][0]/'untrusted.py').write_text('')
                with self.assertRaisesRegex(ValueError, 'unexpected files'):
                    prep.verify_prepared(output)


if __name__ == '__main__':
    unittest.main()
