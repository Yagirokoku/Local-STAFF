# -*- coding: utf-8 -*-
""
from __future__ import annotations

import numpy as np
import onnxruntime as ort

class SileroVAD:
    SR = 16000
    WIN = 512
    CTX = 64

    def __init__(self, model_path):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(model_path), sess_options=opts,
            providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((self.CTX,), dtype=np.float32)

    def close(self) -> None:
        ""
        sess, self.sess = self.sess, None
        del sess

    def scan(self, chunks) -> list:
        ""
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((self.CTX,), dtype=np.float32)
        out = []
        if self.sess is None:
            return [0.0] * len(chunks)
        for chunk in chunks:
            x = np.concatenate([context, chunk]).astype(np.float32)
            feed = {self.input_names[0]: x[None, :], self.input_names[1]: state}
            if len(self.input_names) > 2 and "sr" in self.input_names[2].lower():
                feed[self.input_names[2]] = np.array(self.SR, dtype=np.int64)
            r, state = self.sess.run(None, feed)
            context = chunk[-self.CTX:].astype(np.float32).copy()
            out.append(float(np.squeeze(r)))
        return out

    def prob(self, chunk: np.ndarray) -> float:
        ""
        if len(chunk) != self.WIN:
            raise ValueError(f"chunk must be {self.WIN} samples")
        x = np.concatenate([self.context, chunk]).astype(np.float32)
        feed = {self.input_names[0]: x[None, :], self.input_names[1]: self.state}
        if len(self.input_names) > 2 and "sr" in self.input_names[2].lower():

            feed[self.input_names[2]] = np.array(self.SR, dtype=np.int64)
        out = self.sess.run(None, feed)
        prob, self.state = out[0], out[1]
        self.context = chunk[-self.CTX:].astype(np.float32).copy()
        return float(np.squeeze(prob))
