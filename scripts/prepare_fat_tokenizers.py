#!/usr/bin/env python3
"""Prepare the pinned tokenizer snapshots for the fat image."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

MODELS = (
    ('deepseek-v4.1-flash-1017', 'deepseek', {
        'config.json': '8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879',
        'tokenizer.json': 'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b',
        'tokenizer_config.json': '6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547',
    }),
    ('qwen3.8-flash-next', 'qwen', {
        'config.json': '889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b',
        'tokenizer.json': '0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3',
        'tokenizer_config.json': '207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e',
        'chat_template.jinja': 'af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375',
    }),
    ('glm-5.3-flash', 'glm', {
        'config.json': 'bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f',
        'tokenizer.json': '19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d',
        'tokenizer_config.json': '98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc',
        'chat_template.jinja': '2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4',
    }),
)
PREPARED_OVERRIDES = {
    'deepseek-v4.1-flash-1017': {'chat_template.jinja': 'dce8843e9c2a42acf26e07ddd7ce74a19e3f127b5704a0be008e7d3d0d9ec1c6'},
    'glm-5.3-flash': {'tokenizer_config.json': 'd51ca06eaa65c6d4fdd61555be148e68de697734c72f190d1c3d3d29b2b19c68'},
}
# InstructCoder passes one text-only user message and asks for a generation prompt.
# This matches DeepSeek's official V4.1 encode_messages(..., thinking_mode='chat').
DEEPSEEK_TEMPLATE = """{%- if messages|length != 1 or messages[0]['role'] != 'user' or messages[0]['content'] is not string or not add_generation_prompt -%}
{{- raise_exception('DeepSeek V4.1 template supports one text user message with generation prompt only') -}}
{%- endif -%}
{{- '<｜begin▁of▁sentence｜><｜User｜>' + messages[0]['content'] + '<｜Assistant｜></think>' -}}
"""


def verify_files(source, expected):
    for filename, expected_digest in expected.items():
        file = source / filename
        if not file.is_file():
            raise ValueError(f'{source} is missing {filename}')
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != expected_digest:
            raise ValueError(f'{source}: {filename} does not match the pinned official version')


def verify_prepared(root):
    for name, _, hashes in MODELS:
        expected = {**hashes, **PREPARED_OVERRIDES.get(name, {})}
        verify_files(root / name, expected)
        actual = {p.name for p in (root / name).iterdir()}
        if actual != set(expected):
            raise ValueError(f'{name}: unexpected files in tokenizer directory')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for _, arg, _ in MODELS:
        parser.add_argument('--' + arg, type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify-prepared', type=Path)
    args = parser.parse_args()
    if args.verify_prepared:
        if args.output or any(getattr(args, arg) for _, arg, _ in MODELS):
            parser.error('--verify-prepared cannot be combined with preparation options')
        verify_prepared(args.verify_prepared)
        return
    if not args.output or any(getattr(args, arg) is None for _, arg, _ in MODELS):
        parser.error('--deepseek, --qwen, --glm and --output are required')
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    for _, arg, hashes in MODELS:
        verify_files(getattr(args, arg), hashes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.fat-tokenizers-', dir=args.output.parent) as temporary:
        work = Path(temporary) / 'prepared'
        work.mkdir()
        for name, arg, hashes in MODELS:
            source = getattr(args, arg)
            dest = work / name
            dest.mkdir()
            for filename in hashes:
                if arg == 'glm' and filename == 'tokenizer_config.json':
                    config = json.loads((source / filename).read_text())
                    config['tokenizer_class'] = 'PreTrainedTokenizerFast'
                    if isinstance(config.get('extra_special_tokens'), list):
                        config['additional_special_tokens'] = config.pop('extra_special_tokens')
                    (dest / filename).write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
                else:
                    shutil.copy2(source / filename, dest / filename)
            if arg == 'deepseek':
                (dest / 'chat_template.jinja').write_text(DEEPSEEK_TEMPLATE)
        verify_prepared(work)
        work.rename(args.output)


if __name__ == '__main__':
    main()
