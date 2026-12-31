import numpy as np


def softmax(x, axis):
    x = x - np.max(x, axis=axis, keepdims=True)

    exp_x = np.exp(x)

    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def scaled_dot_product_attention(Q, K, V, seq_len):

    d_k = K.shape[-1]

    scores = Q @ K.T

    scaled_score = scores / np.sqrt(d_k)

    #Implement causal masking
    mask = np.tril(np.ones((seq_len, seq_len)))
    masked_score = np.where(mask == 1, scaled_score, -np.inf)

    attention_scores = softmax(masked_score, axis=-1)

    output = attention_scores @ V

    return output, attention_scores



#QKV projections
X = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
])

Wq = np.array([
    [1, 0],
    [0, 1]
])

Wk = np.array([
    [1, 1],
    [0, 1]
])

Wv = np.array([
    [2, 0],
    [0, 2]
])

Q = X @ Wq
K = X @ Wk
V = X @ Wv

print(scaled_dot_product_attention(Q,K,V, X.shape[0]))
    