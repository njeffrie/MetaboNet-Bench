from transformers import AutoModel, AutoConfig
from datetime import datetime
import torch
import pandas as pd
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


class Gluformer:

    def __init__(self, huggingface_model_name: str = 'anonymous-4FAD/Gluformer', device='cpu'):
        self.model = AutoModel.from_pretrained(huggingface_model_name,
                                               trust_remote_code=True, force_download=True)
        self.config = AutoConfig.from_pretrained(huggingface_model_name,
                                                 trust_remote_code=True, force_download=True)
        self.model.eval()
        self.device = device
        self.model.to(self.device)
        self.model.model.device = self.device

    def predict(self, timestamps, cgm, insulin, carbs):
        subject_id = 0
        assert(cgm.shape[1] >= self.config.len_seq)
        glucose = cgm[:, -self.config.len_seq:]
        with torch.no_grad():
            pred, log_var = self.model(subject_id, timestamps, glucose)
        return pred.squeeze(-1).cpu().numpy()


# Architecture ported from the Gluformer repository. Module and parameter
# names are unchanged, so state dicts are interchangeable with the Hub model.

def normalize_glucose(glucose):
    return (glucose - 38) / (402 - 38) * 10 - 5


def time_features(ts):
    """Timestamps -> [..., 5] calendar features scaled to about [-1, 1]."""
    d, y, m, h = (ts.astype(f'datetime64[{u}]') for u in 'DYMh')
    return np.stack((
        ((d - y).astype(np.int64) + 1) / 182.5 - 1,  # day of year
        ((d - m).astype(np.int64) + 1) / 15.5 - 1,   # day of month
        ((d.astype(np.int64) + 3) % 7) / 3.5 - 1,    # weekday, Monday = 0
        (h - d).astype(np.int64) / 12 - 1,           # hour
        (ts.astype('datetime64[m]') - h).astype(np.int64) / 30 - 1,  # minute
    ), axis=-1)


def gluformer_features(timestamps, cgm, pred_len=12):
    """[..., T, 11] float32: CGM, then the time features of each step and of
    the step `pred_len` ahead, so no window ever holds future glucose."""
    ts = np.asarray(timestamps)
    if ts.dtype.kind != 'M':  # the benchmark passes nanoseconds as numbers
        ts = ts.astype(np.int64)
    ts = ts.astype('datetime64[ns]')
    ahead = ts + np.timedelta64(5 * pred_len, 'm')
    return np.concatenate(
        [np.asarray(cgm)[..., None], time_features(ts), time_features(ahead)],
        axis=-1).astype(np.float32)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()
        pos_emb = torch.zeros(max_len, d_model)
        pos_emb[:, 0::2] = torch.sin(position * div_term)
        pos_emb[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pos_emb', pos_emb.unsqueeze(0))

    def forward(self, x):
        return self.pos_emb[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(1, d_model, kernel_size=3, padding=1,
                              padding_mode='circular')

    def forward(self, x):
        return self.conv(x.transpose(-1, 1)).transpose(-1, 1)


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, num_features):
        super().__init__()
        self.embed = nn.Linear(num_features, d_model)

    def forward(self, x):
        return self.embed(x)


class SubjectEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.id_embedding = nn.Linear(1, d_model)

    def forward(self, x):
        return self.id_embedding(x.unsqueeze(1))


class DataEmbedding(nn.Module):
    def __init__(self, d_model, r_drop, num_features):
        super().__init__()
        self.value_embedding = TokenEmbedding(d_model)
        self.time_embedding = TemporalEmbedding(d_model, num_features)
        self.positional_embedding = PositionalEmbedding(d_model)
        self.subject_embedding = SubjectEmbedding(d_model)
        self.dropout = nn.Dropout(r_drop)

    def forward(self, x_id, x, x_mark):
        x = (self.value_embedding(x) + self.positional_embedding(x)
             + self.time_embedding(x_mark))
        subject = self.subject_embedding(x_id).unsqueeze(1)
        return self.dropout(torch.cat((subject, x), dim=1))


class MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, mask_flag, r_drop):
        super().__init__()
        self.h, self.d, self.mask_flag = n_heads, d_model // n_heads, mask_flag
        self.proj_q = nn.Linear(d_model, self.h * self.d)
        self.proj_k = nn.Linear(d_model, self.h * self.d)
        self.proj_v = nn.Linear(d_model, self.h * self.d)
        self.proj_out = nn.Linear(self.h * self.d, d_model)
        self.dropout = nn.Dropout(r_drop)

    def forward(self, q, k, v):
        b, n_q, h, d = q.size(0), q.size(1), self.h, self.d
        q = self.proj_q(q).reshape(b, -1, h, d)
        k = self.proj_k(k).reshape(b, -1, h, d)
        v = self.proj_v(v).reshape(b, -1, h, d)
        scores = torch.einsum('bnhd,bmhd->bhnm', q, k)
        if self.mask_flag:
            future = torch.ones(n_q, n_q, dtype=torch.bool,
                                device=q.device).triu(1)
            scores = scores.masked_fill(future, -torch.inf)
        att = self.dropout(F.softmax(scores / d ** .5, dim=-1))
        out = torch.einsum('bhnm,bmhd->bnhd', att, v).reshape(b, -1, h * d)
        return self.proj_out(out)


class ConvLayer(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.downConv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1,
                                  padding_mode='circular')
        self.norm = nn.BatchNorm1d(d_model)
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = F.elu(self.norm(self.downConv(x.transpose(-1, 1))))
        return self.maxPool(x).transpose(-1, 1)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_fcn, r_drop, activ):
        super().__init__()
        self.att = MultiheadAttention(d_model, n_heads, False, r_drop)
        self.conv1 = nn.Conv1d(d_model, d_fcn, kernel_size=1)
        self.conv2 = nn.Conv1d(d_fcn, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(r_drop)
        self.activ = F.relu if activ == 'relu' else F.gelu

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.att(x, x, x)))
        res = self.dropout(self.activ(self.conv1(x.transpose(-1, 1))))
        res = self.dropout(self.conv2(res).transpose(-1, 1))
        return self.norm2(x + res)


class Encoder(nn.Module):
    def __init__(self, enc_layers, conv_layers, d_model):
        super().__init__()
        self.enc_layers = nn.ModuleList(enc_layers)
        self.conv_layers = nn.ModuleList(conv_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for i, enc_layer in enumerate(self.enc_layers):
            x = enc_layer(x)
            if i < len(self.conv_layers):
                x = self.conv_layers[i](x)
        return self.norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_fcn, r_drop, activ):
        super().__init__()
        self.self_att = MultiheadAttention(d_model, n_heads, True, r_drop)
        self.cross_att = MultiheadAttention(d_model, n_heads, False, r_drop)
        self.conv1 = nn.Conv1d(d_model, d_fcn, kernel_size=1)
        self.conv2 = nn.Conv1d(d_fcn, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(r_drop)
        self.activ = F.relu if activ == 'relu' else F.gelu

    def forward(self, x_dec, x_enc):
        x_dec = self.norm1(x_dec + self.self_att(x_dec, x_dec, x_dec))
        x_dec = self.norm2(x_dec + self.cross_att(x_dec, x_enc, x_enc))
        res = self.dropout(self.activ(self.conv1(x_dec.transpose(-1, 1))))
        res = self.dropout(self.conv2(res).transpose(-1, 1))
        return self.norm3(x_dec + res)


class Decoder(nn.Module):
    def __init__(self, layers, d_model):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_dec, x_enc):
        for layer in self.layers:
            x_dec = layer(x_dec, x_enc)
        return self.norm(x_dec)


class Variance(nn.Module):
    def __init__(self, d_model, r_drop, len_seq):
        super().__init__()
        self.proj1 = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(r_drop)
        self.proj2 = nn.Linear(len_seq + 1, 1)  # + 1 for the subject token

    def forward(self, x):
        x = self.dropout(F.relu(self.proj1(x)))
        return 10 * torch.tanh(self.proj2(x.transpose(-1, 1)))


class GluformerNet(nn.Module):
    def __init__(self, d_model, n_heads, d_fcn, r_drop, activ, num_enc_layers,
                 num_dec_layers, distil, len_seq, len_pred, num_features=5):
        super().__init__()
        self.len_pred = len_pred
        layer = (d_model, n_heads, d_fcn, r_drop, activ)
        self.enc_embedding = DataEmbedding(d_model, r_drop, num_features)
        self.dec_embedding = DataEmbedding(d_model, r_drop, num_features)
        self.encoder = Encoder(
            [EncoderLayer(*layer) for _ in range(num_enc_layers)],
            [ConvLayer(d_model) for _ in range(distil * (num_enc_layers - 1))],
            d_model)
        self.decoder = Decoder(
            [DecoderLayer(*layer) for _ in range(num_dec_layers)], d_model)
        self.projection = nn.Linear(d_model, 1)
        self.var = Variance(d_model, r_drop, len_seq)

    def forward(self, x_id, x_enc, x_mark_enc, x_dec, x_mark_dec):
        enc_out = self.enc_embedding(x_id, x_enc, x_mark_enc)
        var_out = self.var(enc_out)
        enc_out = self.encoder(enc_out)
        dec_out = self.dec_embedding(x_id, x_dec, x_mark_dec)
        dec_out = self.projection(self.decoder(dec_out, enc_out))
        return dec_out[:, -self.len_pred:, :], var_out


class GluformerModel(nn.Module):
    """GluformerNet on `gluformer_features` windows, with subject ID 0 as in
    the benchmark. Returns normalised glucose and the log variance."""

    def __init__(self, len_seq=180, len_pred=12, len_label=60, **hparams):
        super().__init__()
        self.len_pred, self.len_label = len_pred, len_label
        self.model = GluformerNet(len_seq=len_seq, len_pred=len_pred,
                                  **hparams)

    def forward(self, x):
        cgm, mark = normalize_glucose(x[..., :1]), x[..., 1:6]
        x_dec = torch.cat([cgm[:, -self.len_label:],
                           torch.zeros_like(cgm[:, :self.len_pred])], dim=1)
        mark_dec = torch.cat([mark[:, -self.len_label:],
                              x[:, -self.len_pred:, 6:]], dim=1)
        pred, log_var = self.model(
            x.new_zeros(x.size(0)), cgm, mark, x_dec, mark_dec)
        return pred.squeeze(-1), log_var.reshape(-1)

    def loss(self, output, target):
        """Gluformer's Gaussian likelihood loss; `target` is in mg/dL."""
        pred, log_var = output
        sq_err = ((normalize_glucose(target) - pred) ** 2).sum(dim=1)
        return (pred.size(1) / 2 * log_var
                + sq_err / (2 * log_var.exp())).mean()


class GluformerLocal:
    """Benchmark-compatible wrapper for local Gluformer checkpoints."""

    def __init__(self, checkpoint_path, device='cpu'):
        ckpt = torch.load(checkpoint_path, map_location=device,
                          weights_only=True)
        self.model = GluformerModel(**ckpt['gluformer_hparams'])
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.to(device).eval()
        self.device = device

    def predict(self, timestamps, cgm, insulin, carbs):
        x = torch.from_numpy(gluformer_features(timestamps, cgm))
        with torch.no_grad():
            pred, _ = self.model(x.to(self.device))
        return ((pred + 5) / 10 * (402 - 38) + 38).cpu().numpy()
