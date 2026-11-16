"""Independent check of the codebook degeneracy seen by mech_probe.py.

Bypasses the forward pass entirely: quantize the projected (frozen BERT) entity table
directly and print the codeword histogram.  If this agrees with mech_probe, the
degeneracy is a property of the released architecture and not of the accumulator.
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as M            # noqa: E402
sys.stdout = sys.__stdout__
import utils                # noqa: E402
from model import MyModel   # noqa: E402

CK = sys.argv[1] if len(sys.argv) > 1 else None
EMB = CK.replace('model_', 'embedding_', 1) if CK else None
DATASET = 'ICEWS14'

os.environ.setdefault('VQ_EMA_EVAL', '1')

data = utils.load_data(DATASET)
data = M.re_spilt(data, [0.5, 0.2, 0.3])
device = torch.device('cuda')
embedding_dict = M.get_init_embedding(
    f'data/{DATASET}/{DATASET}_Bert_Entity_Embedding.npy',
    data.num_nodes, data.num_rels, 768, device=device)
sd = torch.load(CK, map_location=device)
model = MyModel(data.num_nodes, data.num_rels, num_heads=8, entity_dim=768,
                relation_dim=768, num_layers=3, dropout=0.1, word_embedding=True,
                word_embedding_path=f'data/{DATASET}/{DATASET}_Bert_Entity_Embedding.npy',
                layer_norm=True, word_embedding_dim=768, num_code=50,
                ablation='None').to(device)
model.load_state_dict(sd, strict=False)
saved = torch.load(EMB, map_location=device)
for k in ('relation_embedding', 'cls_embedding', 'missing_embedding'):
    embedding_dict[k] = saved[k]
model.eval()

print('entity_embedding is nn.Parameter :', isinstance(model.entity_embedding, torch.nn.Parameter))
print('entity_embedding in state_dict  :', 'entity_embedding' in sd)
print('entity_embedding in parameters  :',
      any(p is model.entity_embedding for p in model.parameters()))

with torch.no_grad():
    static = model.project(model.entity_embedding)
    quant, idx, _, _ = model.VQDecoder.quantize(static) if False else (None, None, None, None)
    # quantize() is the 3-tuple version in this file
    out = model.VQDecoder.quantize(static)
    idx = out[1]
    h = torch.bincount(idx, minlength=model.num_code).cpu().numpy()

p = h / h.sum()
nz = p[p > 0]
ent = float(-(nz * np.log(nz)).sum())
print()
print('n entities          :', int(h.sum()))
print('codes used          :', int((h > 0).sum()), '/', model.num_code)
print('max share           : %.4f  (code %d)' % (p.max(), int(p.argmax())))
print('top-5 shares        :', np.round(np.sort(p)[::-1][:5], 4).tolist())
print('entropy (normalised): %.4f' % (ent / np.log(model.num_code)))
print('perplexity          : %.2f' % np.exp(ent))

out = {
    'checkpoint': os.path.basename(CK),
    'n_entities': int(h.sum()),
    'codes_total': int(model.num_code),
    'codes_used': int((h > 0).sum()),
    'max_share': float(p.max()),
    'max_share_code': int(p.argmax()),
    'top5_shares': [float(x) for x in np.round(np.sort(p)[::-1][:5], 4)],
    'entropy_normalised': float(ent / np.log(model.num_code)),
    'perplexity': float(np.exp(ent)),
    'entity_embedding_is_parameter': bool(isinstance(model.entity_embedding, torch.nn.Parameter)),
    'entity_embedding_in_state_dict': bool('entity_embedding' in sd),
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                       'mech_verify.json'), 'w') as f:
    json.dump(out, f, indent=2)
print('wrote ../mech_verify.json')
