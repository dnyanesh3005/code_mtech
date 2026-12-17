# Exp 6: Parameter-efficient fine-tuning (LoRA) of a BERT-style model for a text-classification task
# Modified run: seed=7, LoRA r=4 / alpha=8, lr=3e-3, 6 epochs (to get different results from the manual)
import random
import numpy as np, torch, torch.nn.functional as F
from transformers import BertConfig, BertForSequenceClassification
from peft import LoraConfig, get_peft_model


def seed(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.set_num_threads(2)


seed(7)  # changed from seed(0)

# --- synthetic sentiment corpus (offline). With internet use a real dataset (e.g. SST-2/IMDB) ---
pos = ['great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'superb', 'love', 'delightful']
neg = ['terrible', 'awful', 'horrible', 'poor', 'dreadful', 'hate', 'boring', 'disappointing']
subj = ['movie', 'film', 'story', 'acting', 'plot', 'soundtrack']
fill = ['the', 'this', 'was', 'really', 'quite', 'so', 'a', 'and', 'very']


def sample():
    y = random.randint(0, 1)
    w = ([random.choice(fill) for _ in range(4)]
         + [random.choice(subj), random.choice(pos if y else neg)]
         + [random.choice(fill) for _ in range(2)])
    random.shuffle(w)
    return w, y


vocab = {w: i + 2 for i, w in enumerate(sorted(set(pos + neg + subj + fill)))}


def enc(ws):
    ids = [vocab[w] for w in ws][:10]
    return ids + [0] * (10 - len(ids))


data = [sample() for _ in range(2400)]
X = torch.tensor([enc(w) for w, _ in data])
Y = torch.tensor([y for _, y in data])
M = (X != 0).long()
Xtr, Ytr, Mtr = X[:2000], Y[:2000], M[:2000]
Xte, Yte, Mte = X[2000:], Y[2000:], M[2000:]

cfg = BertConfig(vocab_size=len(vocab) + 2, hidden_size=64, num_hidden_layers=2,
                 num_attention_heads=4, intermediate_size=128,
                 max_position_embeddings=16, num_labels=2)
# With internet: model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
base = BertForSequenceClassification(cfg)

lcfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05,          # changed: r 8->4, alpha 16->8
                  target_modules=['query', 'value'],
                  modules_to_save=['classifier'], task_type='SEQ_CLS')
model = get_peft_model(base, lcfg)
model.print_trainable_parameters()

tot = sum(p.numel() for p in model.parameters())
tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable fraction = {100*tr/tot:.2f}%")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)  # changed: 5e-3 -> 3e-3
for ep in range(6):                                                                   # changed: 8 -> 6 epochs
    model.train()
    perm = torch.randperm(len(Xtr))
    for k in range(0, len(perm), 32):
        b = perm[k:k + 32]
        opt.zero_grad()
        out = model(input_ids=Xtr[b], attention_mask=Mtr[b], labels=Ytr[b])
        out.loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        a = (model(input_ids=Xte, attention_mask=Mte).logits.argmax(1) == Yte).float().mean().item()
    print(f"epoch {ep+1}: loss={out.loss.item():.3f} test acc={a:.3f}")