"""A small dual-task causal Transformer: language modeling + physical-state prediction."""
import torch
import torch.nn as nn

def resolve_device(name="auto"):
    """auto -> single NVIDIA GPU (cuda:0) if available, else CPU. Explicit cuda errors if absent."""
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no NVIDIA GPU is available")
        return torch.device("cuda:0")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device: {name}")


def ensure_fp32(model):
    """FP32 baseline: no autocast / half precision."""
    return model.float()


class TakeoAttention(nn.Module):
    def __init__(self, vocab_size, state_dim=4, d_model=128, nhead=4,
                 num_layers=3, max_len=512, dropout=0.1):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.max_len = max_len
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.state_embedding = nn.Linear(state_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, max_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu"
        )
        self.backbone = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.language_head = nn.Linear(d_model, vocab_size)
        self.physics_head = nn.Linear(d_model, state_dim)
        nn.init.normal_(self.position, std=0.02)

    def _encode(self, x, task):
        if x.size(1) > self.max_len:
            raise ValueError(f"sequence length exceeds max_len={self.max_len}")
        h = self.token_embedding(x) if task == "language" else self.state_embedding(x)
        h = h + self.position[:, :x.size(1)]
        # True entries are masked: each position can only attend to itself and the past.
        causal_mask = torch.triu(
            torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool),
            diagonal=1
        )
        h = self.backbone(h, mask=causal_mask)
        return self.final_norm(h)

    def forward(self, x, task="language"):
        if task == "physics":
            x = x.float()
        h = self._encode(x, task)
        return self.language_head(h) if task == "language" else self.physics_head(h)

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=100, temperature=0.8):
        self.eval()
        out = prompt.to(next(self.parameters()).device)
        for _ in range(max_new_tokens):
            context = out[:, -self.max_len:]
            logits = self(context, task="language")[:, -1, :]
            logits = logits / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, nxt], dim=1)
        return out

    @torch.no_grad()
    def predict_next_state(self, history):
        """Predict the state immediately after the final state in history."""
        self.eval()
        history = history.to(next(self.parameters()).device).float()
        return self(history[:, -self.max_len:], task="physics")[:, -1, :]
