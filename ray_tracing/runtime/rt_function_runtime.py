"""Independent rt_function arithmetic worker; no language-model assets required."""
from pathlib import Path
import os
import struct
import subprocess
import tempfile

import numpy as np


# rt_function_layout.hpp assigns one mask bit per plane in a TLAS bank.
PAIR_PLANES = 8 * 2 * 8 * 8  # Scale fractions, relative signs and two magnitudes.
PAIR_BANKS = PAIR_PLANES // 8


class RTFunctionRuntime:
    """Debug scalar arithmetic, MLP and single-head attention through RT queries.

    Generic matmul uses radix-4 mantissa products. The intersection_sum and
    intersection_projection diagnostics always use the FP32 pair-plane tree,
    independently of the generic mantissa backend and resident FP16 setting.
    """

    OPERATIONS = {
        'add': 0, 'multiply': 1, 'divide': 2, 'sum': 3, 'intersection_sum': 8,
        'exp': 4, 'softmax': 5, 'matmul': 6, 'swiglu': 7,
    }

    def __init__(self):
        from ..compiler.build import build
        from ..compiler.spec import ModelSpec
        from .settings import flag, fusion_mode, mantissa_backend

        # The existing build system supplies the worker and its SPIR-V. This
        # small specification is only a build configuration, not a loaded model.
        spec = ModelSpec('llama', 256, 256, 32, ('full',), 1, 1, 256, 256,
                         attention_gate=False, qk_norm=False)
        worker = build(spec)
        self.stderr = tempfile.TemporaryFile()
        options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
        self.process = subprocess.Popen(
            [str(worker), '--rt-function-worker'], cwd=worker.parent,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, **options)
        try:
            magic, version, segments, operators = struct.unpack('<4I', self._read(16))
            if magic != 0x52544741 or version != 1:
                raise RuntimeError('Geometry arithmetic protocol mismatch')
            self.metadata = {
                'worker': str(Path(worker).resolve()), 'protocol_version': version,
                'operators': operators, 'exponential_segments': segments,
                'exponential': 'piecewise_linear_rt_exp2',
                'arithmetic': 'triangle_intersection_distance',
                'operand_encoding': 'shader_integer_ieee754',
                'softmax_reference_selection': 'ieee754_comparison',
                'dot_product': 'triangle_mantissa_radix4', 'product_triangles': 1,
                'pair_planes': PAIR_PLANES, 'pair_templates': PAIR_PLANES, 'pair_instances': PAIR_PLANES,
                'intersection_projection': 'nvfp4_pair_planes', 'intersection_sum': 'rt_intersection',
                'model_loaded': False,
            }
            self.metadata["mantissa_backend"] = mantissa_backend()
            self.metadata["geometry_fusion"] = fusion_mode()
            if self.metadata["geometry_fusion"] != 'off':
                self.metadata['arithmetic'] = 'triangle_distance_and_barycentrics'
            self.metadata["shader_fp16"] = flag("RT_SHADER_FP16")
            if self.metadata["mantissa_backend"] == "shader":
                self.metadata.update(dot_product="shader_mantissa_radix4", product_triangles=0)
        except BaseException:
            self.close()
            raise

    def _read(self, count):
        parts = []
        while count:
            part = self.process.stdout.read(count)
            if not part:
                self.stderr.seek(0)
                message = self.stderr.read().decode('utf8', errors='replace')
                raise RuntimeError(message or 'Geometry worker closed its output')
            parts.append(part)
            count -= len(part)
        return b''.join(parts)

    @staticmethod
    def _array(value):
        result = np.ascontiguousarray(value, dtype='<f4')
        if not result.size or not np.isfinite(result).all():
            raise ValueError('Geometry operands must be nonempty and finite')
        return result

    @staticmethod
    def _matrix(value):
        result = RTFunctionRuntime._array(value)
        if result.ndim == 1:
            result = result.reshape(1, -1)
        if result.ndim != 2:
            raise ValueError('Expected a vector or matrix')
        return result

    def _request(self, operation, rows, mode, dimensions, arrays):
        header = struct.pack('<3I', operation, rows, mode)
        shape = struct.pack('<' + 'I' * len(dimensions), *dimensions)
        self.process.stdin.write(header + shape)
        for value in arrays:
            self.process.stdin.write(np.ascontiguousarray(value, dtype='<f4').tobytes())
        self.process.stdin.flush()
        status, count = struct.unpack('<2I', self._read(8))
        payload = self._read(count)
        if status:
            raise RuntimeError('Geometry arithmetic request failed')
        magic, segments, builds, output_count = struct.unpack_from('<4I', payload)
        if magic != 0x52474131 or len(payload) != 56 + output_count * 4:
            raise RuntimeError('Geometry arithmetic response mismatch')
        rays, resident_bytes = struct.unpack_from('<2Q', payload, 16)
        setup_ms, gpu_ms, wall_ms = struct.unpack_from('<3d', payload, 32)
        fields = {'off': 5, 'ray': 8, 'hybrid': 7}[self.metadata['geometry_fusion']]
        return {
            'values': np.frombuffer(payload, '<f4', count=output_count, offset=56).copy(),
            'rays': rays, 'space_builds': builds, 'blas_count': fields + PAIR_PLANES, 'tlas_count': 1 + PAIR_BANKS,
            'instance_count': fields + PAIR_PLANES, 'product_triangles': self.metadata['product_triangles'],
            'pair_planes': PAIR_PLANES,
            'space_bytes': resident_bytes, 'exponential_segments': segments,
            'setup_wall_ms': setup_ms, 'gpu_ms': gpu_ms, 'request_wall_ms': setup_ms + wall_ms,
            'exponential': 'piecewise_linear_rt_exp2',
        }

    def arithmetic(self, operation, left, right=None):
        """Run scalar/row operators; matmul takes weights as [output, input]."""
        if operation not in self.OPERATIONS:
            raise ValueError('Unknown geometry arithmetic operator')
        mode = self.OPERATIONS[operation]
        left = self._array(left)
        if operation in ('sum', 'softmax'):
            matrix = self._matrix(left)
            rows, columns = matrix.shape
            result_shape = (() if left.ndim == 1 else (rows,)) if operation == 'sum' else left.shape
            result = self._request(16, rows, mode, (columns, 1), [matrix])
        elif operation == 'intersection_sum':
            # Opcode 19 has a separate scalar/paired flag. The generic
            # operation number (8) is not a valid flag on the wire.
            result = self.intersection_sum(left)
            result_shape = () if left.ndim == 1 else (len(left),)
        elif operation == 'matmul':
            matrix = self._matrix(left)
            weights = self._matrix(right)
            if matrix.shape[1] != weights.shape[1]:
                raise ValueError('Input and weight column counts differ')
            rows, columns = matrix.shape
            result_shape = (rows, len(weights))
            result = self._request(16, rows, mode, (columns, len(weights)), [matrix, weights])
        else:
            arrays = [left]
            if operation != 'exp':
                right = self._array(right)
                if left.shape != right.shape:
                    raise ValueError('Scalar operator shapes differ')
                if operation == 'divide' and np.any(right == 0):
                    raise ValueError('Geometry divisor must be nonzero')
                arrays.append(right)
            result_shape = left.shape
            result = self._request(16, left.size, mode, (1, 1), arrays)
        result['values'] = result['values'].reshape(result_shape)
        return result

    def _paired_mode(self, paired):
        if paired and self.metadata['geometry_fusion'] == 'off':
            raise ValueError('Paired diagnostics require RT_FUSION=ray or hybrid')
        return int(bool(paired))

    def intersection_sum(self, values, *, paired=False):
        """Reduce rows, optionally using both barycentric coordinates per hit."""
        matrix = self._matrix(values)
        rows, columns = matrix.shape
        result = self._request(19, rows, self._paired_mode(paired), (columns, 1), [matrix])
        result['values'] = result['values'].reshape(rows)
        return result

    def intersection_projection(self, inputs, codes, scales, *, paired=False):
        """Project E2M1 codes [M,K] with UE4M3 scales [M,ceil(K/16)].

        paired=True exercises the fused tree's direct leaves and two-row sums.
        The normal-range diagnostic does not classify or cache model rows.
        """
        data = self._matrix(inputs)
        rows, width = data.shape
        codes, scales = np.asarray(codes), np.asarray(scales)
        if codes.ndim != 2 or not len(codes) or codes.shape[1] != width:
            raise ValueError('Expected an E2M1 matrix matching the input width')
        if scales.shape != (len(codes), (width + 15) // 16):
            raise ValueError('Expected one UE4M3 byte per group of 16 weights')
        for values, limit in ((codes, 16), (scales, 128)):
            if values.dtype.kind not in 'ui' or values.min() < 0 or values.max() >= limit:
                raise ValueError('Invalid integer NVFP4 coefficient or scale')
        padded = np.pad(codes.astype(np.uint16), ((0, 0), (0, width % 2)))
        routes = padded[:, ::2] | (padded[:, 1::2] << 4)
        routes |= scales.astype(np.uint16)[:, np.arange(routes.shape[1]) // 8] << 8
        result = self._request(20, rows, self._paired_mode(paired), (width, len(codes)), [data, routes])
        result['values'] = result['values'].reshape(rows, len(codes))
        return result

    def mlp(self, inputs, gate_weights, up_weights, down_weights):
        """Return W_down[SwiGLU(W_gate x, W_up x)] without adding a residual."""
        inputs = self._matrix(inputs)
        gate = self._matrix(gate_weights)
        up = self._matrix(up_weights)
        down = self._matrix(down_weights)
        rows, hidden = inputs.shape
        middle = len(gate)
        if gate.shape != up.shape or gate.shape[1] != hidden or down.shape[1] != middle:
            raise ValueError('MLP projection shapes are incompatible')
        result = self._request(17, rows, 0, (hidden, middle, len(down)), [inputs, gate, up, down])
        raw = result.pop('values')
        boundary = rows * middle
        result['activation'] = raw[:boundary].reshape(rows, middle)
        result['output'] = raw[boundary:].reshape(rows, len(down))
        return result

    def attention(self, queries, keys, values):
        """Single-head scaled QK, geometric softmax and PV; history is preselected.

        All supplied keys participate. This debug interface applies no causal
        mask, RoPE, GQA expansion or output gate; callers supply those operands.
        """
        queries = self._matrix(queries)
        keys = self._matrix(keys)
        values = self._matrix(values)
        if queries.shape[1] != keys.shape[1] or len(keys) != len(values):
            raise ValueError('Attention operand shapes are incompatible')
        rows, dimension = queries.shape
        history, value_width = values.shape
        result = self._request(18, rows, 0, (dimension, history, value_width),
                               [queries, keys, np.ascontiguousarray(values.T)])
        raw = result.pop('values')
        boundary = rows * history
        result['weights'] = raw[:boundary].reshape(rows, history)
        result['output'] = raw[boundary:].reshape(rows, value_width)
        return result

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write(struct.pack('<I', 0))
                self.process.stdin.flush()
                self.process.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        try:
            self.process.stdin.close()
        except OSError:
            # Preserve the original diagnostic if the worker exited on a bad ray.
            if self.process.poll() is None:
                raise
        self.process.stdout.close()
        self.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
