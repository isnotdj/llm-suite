"""Run the pinned FollowBench scorer with explicit dataset and I/O exit codes."""
import ast
import os
import runpy
import sys
import traceback
from pathlib import Path


def official_judge(code):
    # This process runs one language. eval.py imports this same module to score.
    sys.path.insert(0, str(code))
    import gpt4_based_evaluation as official
    # The pinned parser evaluates a bracketed list from model-generated text.
    official.eval = ast.literal_eval
    return official


if __name__ == '__main__':
    script = Path(sys.argv.pop(1))
    sys.argv[0] = str(script)
    try:
        official_judge(script.parent)
        if sys.argv[1:2] == ['--category']:
            category, data, responses, metadata, outputs, results = sys.argv[2:]
            official = runpy.run_path(str(script))
            if category == 'example':
                for name in ('save_evaluate_example_constraint', 'save_csl_example_constraint'):
                    official[name](data, responses, ['target'], results)
            else:
                for name in ('save_discriminative_evaluation', 'save_csl_evaluation'):
                    official[name](data, responses, metadata, outputs, category, ['target'], results)
        else:
            runpy.run_path(str(script), run_name='__main__')
    except OSError:
        traceback.print_exc()
        sys.exit(os.EX_IOERR)
    except (ValueError, KeyError, IndexError, AssertionError):
        traceback.print_exc()
        sys.exit(1)
    except Exception:
        traceback.print_exc()
        sys.exit(os.EX_SOFTWARE)
