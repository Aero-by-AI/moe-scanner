"""End to end test on a tiny MoE model created on the spot (no download). Usage: python test_moe_scanner.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import gguf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS, EXPERTS, D, M, VOCAB = 2, 8, 64, 128, 300


def tiny_model(path, seed=0):
    """Random weights, except one planted expert: layer 1, expert 5 writes mostly in one direction."""
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(path, 'tiny')
    w.add_name('Tiny MoE')
    w.add_block_count(LAYERS)
    w.add_embedding_length(D)
    w.add_expert_count(EXPERTS)
    w.add_tokenizer_model('gpt2')
    w.add_token_list([('t%d' % i).encode() for i in range(VOCAB)])
    q8 = gguf.GGMLQuantizationType.Q8_0
    for L in range(LAYERS):
        down = rng.standard_normal((EXPERTS, D, M)).astype(np.float32)
        if L == 1:
            down[5] += 5 * np.outer(rng.standard_normal(D), rng.standard_normal(M)).astype(np.float32)
        w.add_tensor('blk.%d.ffn_down_exps.weight' % L, gguf.quants.quantize(down, q8), raw_dtype=q8)
        w.add_tensor('blk.%d.ffn_down_shexp.weight' % L, rng.standard_normal((D, M)).astype(np.float32))
        w.add_tensor('blk.%d.ffn_gate_inp.weight' % L, rng.standard_normal((EXPERTS, D)).astype(np.float32))
    w.add_tensor('output.weight', rng.standard_normal((VOCAB, D)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class EndToEnd(unittest.TestCase):
    def run_cli(self, *args):
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        r = subprocess.run([sys.executable, os.path.join(HERE, 'moe_scanner.py'), *args], capture_output=True, encoding='utf-8', env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_all_commands(self):
        with tempfile.TemporaryDirectory() as d:
            model, out = os.path.join(d, 'tiny.gguf'), os.path.join(d, 'scan')
            tiny_model(model)
            self.run_cli('scan', model, '--out', out, '--processes', '2')
            with open(os.path.join(out, 'summary.json'), encoding='utf-8') as f:
                rows = json.load(f)
            self.assertEqual([x['experts'] for x in rows], [EXPERTS] * LAYERS)
            with np.load(os.path.join(out, 'write_01.npz')) as z:
                self.assertEqual(int(z['stable'].argmin()), 5)              # the planted expert has the lowest stable rank
            for extra in ([], ['--dist'], ['--quant'], ['--outliers'], ['--layer', '1', '--expert', '5']):
                self.assertTrue(self.run_cli('show', out, *extra).strip())
            with np.load(os.path.join(out, 'lexicon_01.npz')) as z:
                top = int(z['pos'][5][0][0])                                # what the planted expert writes most
            found = self.run_cli('show', out, '--word', 't%d' % top)
            self.assertIn('layer  1 expert   5 direction 1+ place  1', found)
            self.assertEqual(found, self.run_cli('show', out, '--word', str(top)))
            self.assertIn('panels in', self.run_cli('panel', out))
            checked = self.run_cli('check', out, '--n', '4')
            self.assertIn('worst share of different tokens 0%', checked)
            self.assertIn('same as in the scan', self.run_cli('check', out, '--hash'))
            self.run_cli('scan', model, '--out', out)                       # resumes: nothing left to do


class ZeroMatrix(unittest.TestCase):
    def test_a_matrix_with_no_energy_has_rank_zero_and_no_direction(self):
        import moe_scanner
        for d, m in ((2, 3), (3, 2), (3, 3)):
            z = moe_scanner.spectrum(np.zeros((1, d, m), np.float32), 1)
            self.assertEqual([float(z[q][0]) for q in ('norm', 'stable', 'effective')], [0.0, 0.0, 0.0])
            self.assertFalse(z['u'].any())
        x = np.random.default_rng(1).normal(size=(2, 5, 3)).astype(np.float32)
        x[1] = 0
        z = moe_scanner.spectrum(x, 1)
        self.assertGreater(float(z['stable'][0]), 1.0)
        self.assertEqual(float(z['stable'][1]), 0.0)


if __name__ == '__main__':
    unittest.main()
