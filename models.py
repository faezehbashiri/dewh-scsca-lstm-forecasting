# ===================== models.py (SCSCA_LSTM) =====================
from tensorflow.keras import layers as KL, models as KM, regularizers as KR
import tensorflow as tf

class CosineCausalCrossAttentionLastDayPerStepQKVProj(KL.Layer):
    def __init__(self, gamma: float, last_day_h: int, return_attention: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.gamma = float(gamma)
        self.last_day_h = int(last_day_h)
        self.return_attention = bool(return_attention)
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None

    def build(self, input_shape):
        D = int(input_shape[-1])                  # hidden size
        self.q_proj = KL.Dense(D, use_bias=False, name="q_proj")
        self.k_proj = KL.Dense(D, use_bias=False, name="k_proj")
        self.v_proj = KL.Dense(D, use_bias=False, name="v_proj")
        super().build(input_shape)

    def call(self, H):
        # H: (B, T, D)
        T = tf.shape(H)[1]
        Hq = tf.minimum(self.last_day_h, T)

        Q_raw = H[:, -Hq:, :]                    # (B, Hq, D)
        K_raw = H                                # (B, T,  D)
        V_raw = H                                # (B, T,  D)

        Q = self.q_proj(Q_raw)
        K = self.k_proj(K_raw)
        V = self.v_proj(V_raw)

        Qn = tf.math.l2_normalize(Q, axis=-1)
        Kn = tf.math.l2_normalize(K, axis=-1)
        S  = tf.einsum("bid,bjd->bij", Qn, Kn)   # (B, Hq, T)
        S  = self.gamma * S

        A = tf.nn.softmax(S, axis=-1)            # (B, Hq, T)
        C = tf.einsum("bij,bjd->bid", A, V)      # (B, Hq, D)
        h_final = tf.reduce_mean(C, axis=1)      # (B, D)

        return (h_final, A) if self.return_attention else h_final

    def get_config(self):
        base = super().get_config()
        base.update({"gamma": self.gamma, "last_day_h": self.last_day_h,
                     "return_attention": self.return_attention})
        return base


def build_SCSCA_LSTM_one_shot(
    lookback_h,
    n_features,
    horizon_h,
    units,
    layers,
    dropout,
    gamma,        # HPO controls this
    lr=None,     
    l2=1e-6,
    return_attention: bool = False, 
):
    """
    LSTM encoder (return_sequences=True) -> per-query cosine cross-attention with
    projected Q/K/V (no bias) -> global average pooling -> Dense(H) forecast.

    If return_attention=True, the Keras model outputs [forecast, attention].
    """
    inp = KL.Input(shape=(int(lookback_h), int(n_features)), name="seq")
    x = inp

    L = int(layers)
    for i in range(L):
        x = KL.LSTM(
            int(units),
            return_sequences=True,
            dropout=float(dropout),
            kernel_regularizer=(KR.l2(float(l2)) if float(l2) > 0.0 else None),
            name=f"lstm_{i+1}",
        )(x)

    attn_layer = CosineCausalCrossAttentionLastDayPerStepQKVProj(
        gamma=float(gamma), last_day_h=int(horizon_h),
        return_attention=bool(return_attention),
        name="SCSCA_lastday_perquery_qkvproj"
    )
    attn_out = attn_layer(x)  # h_final or (h_final, A)

    if return_attention:
        h_final, A = attn_out
    else:
        h_final = attn_out

    out = KL.Dense(int(horizon_h), name="forecast")(h_final)

    if return_attention:
        model = KM.Model(inp, [out, A], name="SCSCA-LSTM_one_shot_qkvproj")
    else:
        model = KM.Model(inp, out, name="SCSCA-LSTM_one_shot_qkvproj")

    return model
# =================== end models.py =====================
