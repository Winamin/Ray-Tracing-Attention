"""Deterministic contracts. Set RT_TEST_MODEL to run the resident Vulkan checks."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ray_tracing.runtime.settings import RT_OPERATORS, configure_environment, rt_operators


class OperatorContracts(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(rt_operators('none'), ())
        self.assertEqual(rt_operators('all'), RT_OPERATORS)
        self.assertEqual(rt_operators('rope,embedding'), ('embedding', 'rope'))
        for bad in ('', 'state,state', 'all,norm', 'pv,', 'unknown'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rt_operators(bad)
        with patch.dict(os.environ, {'RT_OPS': 'norm'}):
            configure_environment(rt_ops='none')
            self.assertFalse(rt_operators())

    def test_embedding_lattice(self):
        levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
        i, j = np.indices((8, 8))
        addresses = np.stack((8+2*i, 2*j), axis=-1).astype(np.float32)
        targets = np.stack((levels[i], levels[j]), axis=-1)
        origins = addresses - (1 + targets)/16
        uv = addresses - origins
        self.assertTrue(np.all((uv > 0) & (uv < .5)))
        np.testing.assert_array_equal(uv*16 - 1, targets)

    def test_normalization_mesh(self):
        # Endpoints, quarter-cells and powers of four through the FP32 normal range.
        m = np.arange(4096, 16384, dtype=np.float32)/4096
        left = np.floor(m*1024)/1024
        right = left + 1/1024
        z = 1/np.sqrt(left) + (1/np.sqrt(right) - 1/np.sqrt(left)) * ((m-left)*1024)
        z *= 1.5 - .5*m*z*z
        for k in (-63, -11, -1, 0, 1, 20, 63):
            np.testing.assert_allclose(np.ldexp(z, -k), 1/np.sqrt(np.ldexp(m.astype(float), 2*k)),
                                       rtol=3e-7, atol=0)

    def test_logit_bins(self):
        # Every adjacent comparison remains disjoint after adding the y offset.
        bins = (np.arange(65536, dtype=np.float32)+.5)/65536
        np.testing.assert_array_equal((8+bins)-8, bins)
        self.assertTrue(np.all(np.diff(bins) > 0))
        x = np.array([-1e38, -1, -1e-30, 0, 1e-30, 1, 1e38], dtype=np.float32)
        bits = x.view(np.uint32)
        ordered = bits ^ np.where(x < 0, 0xffffffff, 0x80000000).astype(np.uint32)
        self.assertTrue(np.all(ordered[1:] > ordered[:-1]))


@unittest.skipUnless(os.environ.get("RT_TEST_MODEL"), "needs a local tiled NVFP4 model")
class VulkanOperators(unittest.TestCase):
    def capture(self, tree, ops, ids=(42, 123), stats=True):
        from ray_tracing.runtime.resident_runtime import ResidentRuntime
        model = Path(os.environ["RT_TEST_MODEL"])
        with patch.dict(os.environ):
            configure_environment(mantissa='rt', rt_fusion='ray', rt_tree=tree, rt_ops=ops,
                                  shader_fp16=False, optimize=True, query_stats=stats)
            with ResidentRuntime(model/'optical_model.bin', backend='rt_function', cache=False,
                                 capacity=64, prefill_batch=32) as worker:
                self.assertEqual(worker.metadata['geometry_tree'], tree)
                self.assertEqual(worker.metadata['geometry_rt_operators'], list(rt_operators(ops)))
                start = worker.geometry_statistics()
                p = worker.prefill(ids, debug=True)
                d = worker.generate(1, debug=True)
                end = worker.geometry_statistics()
                self.assertEqual((p['control'][3], d['control'][3], end['error']), (0, 0, 0))
                self.assertEqual(end['arithmetic_queries'] > start['arithmetic_queries'], stats)
                if tree == 'geometric' and stats:
                    self.assertGreater(end['geometric_leaf_hits'], start['geometric_leaf_hits'])
                arrays = [p['layers'], p['state'], d['state'], d['ids']]
                self.assertTrue(all(np.isfinite(x).all() for x in arrays))
                return arrays

    def test_leaf_representation(self):
        cached = self.capture('cached', 'all')
        geometric = self.capture('geometric', 'all')
        for x, y in zip(cached, geometric):
            np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))

    def test_embedding_and_argmax(self):
        for x, y in zip(self.capture('cached', 'none'), self.capture('cached', 'embedding,argmax')):
            np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))

    def test_batch_boundary(self):
        ids = tuple(range(1, 34))
        ref = self.capture('cached', 'none', ids, False)
        new = self.capture('cached', 'all', ids, False)
        # This is a smoke-test guard against a partial dispatch, not an error bound.
        for x, y in zip(ref[:2], new[:2]):
            self.assertLess(np.linalg.norm(x-y)/np.linalg.norm(x), .05)


if __name__ == '__main__':
    unittest.main()
