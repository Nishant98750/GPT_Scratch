import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
import math
import os

VOCAB_SIZE   = 50257
D_MODEL      = 256
N_LAYERS     = 6
N_HEADS      = 4
D_FF         = 1024
MAX_SEQ_LEN  = 256
DROPOUT      = 0.1
BATCH_SIZE   = 8
LR           = 3e-4
EPOCHS       = 200
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = tiktoken.get_encoding("gpt2")

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model//n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, C = x.shape

        q = self.w_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.w_o(out)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.gelu(self.w1(x))))

class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.ln1(x + self.dropout(self.attn(x, mask)))
        x = self.ln2(x + self.dropout(self.ff(x)))
        return x

class DecoderModel(nn.Module):
    """GPT-style decoder-only transformer"""
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, max_seq_len, dropout=0.1):
        super().__init__()
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device

        mask = torch.tril(torch.ones(T, T, device=device)).view(1, 1, T, T)

        pos = torch.arange(0, T, device=device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        """
        Autoregressive generation using torch.multinomial for sampling.

        Args:
            idx: (B, T) input token indices
            max_new_tokens: number of tokens to generate
            temperature: softmax temperature (higher = more random)
            top_k: keep only top-k logits
            top_p: nucleus sampling threshold
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')

            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_idx_to_remove = cumprobs > top_p
                sorted_idx_to_remove[..., 1:] = sorted_idx_to_remove[..., :-1].clone()
                sorted_idx_to_remove[..., 0] = 0
                idx_to_remove = sorted_idx_to_remove.scatter(1, sorted_idx, sorted_idx_to_remove)
                logits[idx_to_remove] = -float('inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)

        return idx

def get_batch(data, batch_size, seq_len, device):
    if len(data) <= seq_len:
        seq_len = len(data) - 1
    ix = torch.randint(len(data) - seq_len, (batch_size,))
    x = torch.stack([data[i:i+seq_len] for i in ix])
    y = torch.stack([data[i+1:i+seq_len+1] for i in ix])
    return x.to(device), y.to(device)

def load_training_data():
    """Load or generate training text"""

    data_files = ["input.txt", "data.txt", "train.txt", "corpus.txt"]
    for f in data_files:
        if os.path.exists(f):
            with open(f, 'r', encoding='utf-8') as fp:
                return fp.read()

    text = """The transformer architecture uses self-attention to process sequences in parallel.
    Attention mechanisms allow the model to focus on relevant parts of the input.
     Multi-head attention captures different types of relationships between tokens.
    Feedforward networks apply non-linear transformations at each position.
    Layer normalization stabilizes training in deep networks.
    Residual connections enable gradient flow through many layers.
    Positional embeddings provide sequence order information to the model.
    Causal masking prevents the decoder from attending to future tokens.
    The model learns to predict the next token given the previous context.
    Cross-entropy loss measures the quality of next-token predictions.
    Autoregressive generation samples tokens one at a time from the distribution.
    Temperature controls the randomness of the sampling process.
    Top-k sampling restricts choices to the most probable tokens.
    Nucleus sampling considers the smallest set of tokens with cumulative probability p.
    Weight tying shares parameters between input and output embeddings.
    Dropout regularizes the model by randomly dropping activations.
    The GELU activation function provides smooth non-linearity.
    Scaled dot-product attention divides scores by square root of dimension.
    Softmax normalizes attention weights to sum to one.
    Query, key, and value projections create the attention inputs.
    The output projection combines information from all attention heads.
    Each transformer block refines the token representations.
    Deeper networks can learn more complex patterns.
    Larger models with more parameters capture richer representations.
    Training on diverse text builds broad language understanding.
    Pre-training learns general linguistic knowledge from large corpora.
    Fine-tuning adapts the model to specific downstream tasks.
    In-context learning allows few-shot adaptation without weight updates.
    Prompt engineering guides model behavior through input design.
    Scaling laws predict performance from model size and compute.
    Emergent capabilities appear at sufficient model scale.
    Foundation models enable diverse applications through adaptation.
    Efficient training methods reduce computational requirements.
    Model compression techniques enable deployment on edge devices.
    Quantization reduces precision while maintaining performance.
    Knowledge distillation transfers capabilities to smaller models.
    Sparse attention reduces the quadratic complexity of attention.
    Retrieval augmentation grounds generation in external knowledge.
    Multilingual models bridge language barriers.
    Code generation assists software development workflows.
    Mathematical reasoning remains challenging for current models.
    Planning and reasoning require compositional generalization.
    World models simulate environment dynamics for decision making.
    The path to artificial general intelligence involves many breakthroughs.
    Language understanding requires grounding in real-world experience.
    Embodied intelligence integrates perception, action, and language.
    The journey of AI research continues toward more capable systems.
   """
    return text * 200

def train():
    print(f"Device: {DEVICE}")

    text = load_training_data()
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"Training tokens: {len(data):,}")

    model = DecoderModel(VOCAB_SIZE, D_MODEL, N_LAYERS, N_HEADS, D_FF, MAX_SEQ_LEN, DROPOUT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    start_epoch = 0
    if os.path.exists("checkpoint.pt"):
        ckpt = torch.load("checkpoint.pt", map_location=DEVICE)
        if 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
            start_epoch = ckpt['epoch'] + 1
            print(f"Resumed from epoch {start_epoch}")
        else:

            model.load_state_dict(ckpt)
            print("Loaded old checkpoint format")

    model.train()
    for epoch in range(start_epoch, EPOCHS):
        x, y = get_batch(data, BATCH_SIZE, MAX_SEQ_LEN, DEVICE)
        logits, loss = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | loss: {loss.item():.4f} | lr: {scheduler.get_last_lr()[0]:.2e}")

        if epoch % 50 == 0 and epoch > 0:
            torch.save({
                'epoch': epoch, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            }, "checkpoint.pt")

    torch.save(model.state_dict(), "final_model.pt")
    print("Training complete. Model saved to final_model.pt")
    return model

def demo(model):
    model.eval()
    prompts = [
        "The transformer architecture",
        "Attention mechanisms allow",
        "During training the model",
        "Generation uses sampling",
        "Self attention enables",
    ]

    print("\n" + "="*70)
    print("GENERATION DEMO (using torch.multinomial for sampling)")
    print("="*70)

    for prompt in prompts:
        print(f"\n>>> Prompt: '{prompt}'")
        ctx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)

        for value in [0.7, 0.9, 1.0]:
            out = model.generate(ctx, max_new_tokens=100, temperature=value, top_k=50, top_p=0.9)
            text = tokenizer.decode(out[0].tolist())
            gen = text[len(prompt):].strip()
            print(f"  value={value}: {gen[:180]}")

if __name__ == "__main__":
    m = train()
    demo(m)
