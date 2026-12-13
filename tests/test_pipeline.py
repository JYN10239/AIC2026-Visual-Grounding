import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fusion_compare'))
sys.path.insert(0, str(ROOT / "off_fullscene"))
from policy import build_plan, decide, parse_choice
from core import validate_predictions, read_records

A = [0.1, 0.1, 0.3, 0.3]
B = [0.6, 0.6, 0.8, 0.8]
C = [{'bbox': A}, {'bbox': B, 'sources': ['alternate_1']}]
Q = {'demo': {'visible': 'sample.jpg', 'query': 'the leftmost cup'}}
P = {'demo': dict(Q['demo'], bbox=A)}

class Pipeline(unittest.TestCase):
    def test_same_boxes(self):
        self.assertEqual(build_plan(Q, P, [P])['eligible'], 0)

    def test_disagreement(self):
        self.assertEqual(build_plan(Q, P, [dict(demo=C[1])])['eligible'], 1)

    def test_reverse_conflict(self):
        self.assertFalse(decide(C, 1, 0, B)['applied'])

    def test_blind_conflict(self):
        self.assertFalse(decide(C, 1, 1, A)['applied'])

    def test_supported(self):
        self.assertEqual(decide(C, 1, 1, B)['bbox'], B)

    def test_duplicate_choice(self):
        with self.assertRaises(ValueError):
            parse_choice('{"choice":"A","choice":"B"}', [0, 1], False)

    def test_invalid_box(self):
        with self.assertRaises(ValueError):
            validate_predictions(Q, dict(demo=dict(Q['demo'], bbox=[0,0,2,1])))

    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            q, p = Path(d)/'q.json', Path(d)/'p.json'
            q.write_text(json.dumps(Q))
            p.write_text(json.dumps(P))
            subprocess.run([sys.executable, ROOT/'tools/export_submission.py', '--queries', q,
                            '--predictions', p, '--output-dir', d], check=True, capture_output=True)
            self.assertEqual(read_records(Path(d)/'submission.zip'), P)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(['bash', '-ec', '''
                source ./resume.sh
                OUT="$1"
                RESUME=1
                mkdir "$OUT/v17"
                stage_args off
                [[ ${#RESUME_ARGS[@]} == 0 ]]
                echo '{}' > "$OUT/v17/state.json"
                if stage_args v17 2>/dev/null; then exit 1; fi
                echo '{}' > "$OUT/v17/manifest.json"
                stage_args v17
                [[ "${RESUME_ARGS[0]}" == --resume ]]
            ''', 'test', d], cwd=ROOT, check=True)
