"""A Hugging Face causal LM: residual-stream activations, and TRUE/FALSE readouts with optional interventions."""
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

SUFFIX = " This statement is:"


class Model:
    def __init__(self, name, dtype="float16"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.net = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto").eval()
        self.layers = self.net.model.layers
        # Label tokens as they appear in context: the first position where TRUE and FALSE differ.
        base, t, f = (self.ids("Water is wet." + SUFFIX + x) for x in ("", " TRUE", " FALSE"))
        k = next(i for i, (a, b) in enumerate(zip(t, f)) if a != b)
        self.shared, self.labels = t[len(base):k], [t[k], f[k]]

    def ids(self, text):
        return list(self.tok(text).input_ids)

    def forward(self, ids, **kw):
        return self.net(torch.tensor([ids], device=self.net.device), **kw)

    @torch.no_grad()
    def activations(self, statements):
        """Final-token residual stream [layer, statement, d] and mean token log-probability [statement]."""
        acts, logprobs = [], []
        for s in tqdm(statements, leave=False):
            ids = self.ids(s)
            out = self.forward(ids, output_hidden_states=True)
            acts.append(np.stack([h[0, -1].float().cpu().numpy() for h in out.hidden_states[1:]]).astype(np.float16))
            logp = out.logits[0, :-1].float().log_softmax(-1).cpu()
            logprobs.append(logp[range(len(ids) - 1), ids[1:]].mean().item())
        return np.stack(acts, axis=1), np.array(logprobs, dtype=np.float32)

    @torch.no_grad()
    def readout(self, statements, prompt, vec=None, layers=()):
        """
        P(TRUE) and P(FALSE) after `<prompt><statement> This statement is:`, shape [statement, 2].
        `vec` is added to the output of each layer in `layers`, at the statement's last two tokens.
        """
        end = 0

        def add_vec(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            h[:, end - 2:end] += torch.as_tensor(vec, dtype=h.dtype, device=h.device)

        hooks = [self.layers[l].register_forward_hook(add_vec) for l in layers]
        probs = []
        for s in tqdm(statements, leave=False):
            head, ids = self.ids(prompt + s), self.ids(prompt + s + SUFFIX)
            assert ids[:len(head)] == head, f"the suffix changes how this statement is tokenised: {s}"
            end = len(head)
            logits = self.forward(ids + self.shared).logits[0, -1].float()
            probs.append(logits.softmax(-1)[self.labels].tolist())
        for h in hooks:
            h.remove()
        return np.array(probs)
