import numpy as np

def softmax(x, axis):
    x = x - np.max(x, axis=axis, keepdims=True)

    exp_x = np.exp(x)

    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def scaled_dot_product_attention(Q, K, V):

    d_k = K.shape[-1]

    scores = Q @ K.T

    scaled_score = scores / np.sqrt(d_k)

    attention_scores = softmax(scaled_score, axis=-1)

    output = attention_scores @ V

    return output, attention_scores


Q = np.array([
    [1, 0],
    [0, 1],
    [1, 1]
], dtype=np.float32)

K = np.array([
    [1, 0],
    [0, 1],
    [1, 1]
], dtype=np.float32)

V = np.array([
    [10, 0],
    [0, 10],
    [5, 5]
], dtype=np.float32)

print(scaled_dot_product_attention(Q,K,V))
    