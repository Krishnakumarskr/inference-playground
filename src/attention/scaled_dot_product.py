import numpy as np

PADDING_ID = 111

def softmax(x, axis):
    x = x - np.max(x, axis=axis, keepdims=True)

    exp_x = np.exp(x)

    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def scaled_dot_product_attention(Q, K, V, seq_len, input_mask):

    d_k = K.shape[-1]

    k_T = K.swapaxes(-2, -1)
    print(f"Shape of k_T {k_T.shape}")
    scores = Q @ k_T

    scaled_score = scores / np.sqrt(d_k)

    print(f"Scaled score shape: {scaled_score.shape}")

    padding_mask = input_mask[:, None, :]
    print(f"\nShape of padding mask: {padding_mask.shape} \n{padding_mask}")
    masked_score = np.where(padding_mask, scaled_score, -np.inf)

    print(f"masked score after padding: \n {masked_score}")

    #Implement causal masking
    causal_mask = np.tril(np.ones((seq_len, seq_len)))
    print(f"Causal mask: {causal_mask}")
    masked_score = np.where(causal_mask == 1, masked_score, -np.inf)

    attention_scores = softmax(masked_score, axis=-1)

    output = attention_scores @ V

    return output, attention_scores

#Input token ids (2 sentences, padded)
tokenId = np.array([
    [121,122,123],
    [154, 155, PADDING_ID]
])

input_mask = tokenId != PADDING_ID

#Embeddings (batch, seq_len, d_model)
X = np.array([
    [
    [1, 2],
    [3, 4],
    [5, 6]
],[
    [9, 10],
    [11, 12],
    [9, 12]
]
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

print(f"Shape of input_mask before product: {input_mask.shape}")
print(f"Shape of Q, K, V: {Q.shape}, {K.shape}, {V.shape}")

output, attention = scaled_dot_product_attention(Q,K,V, X.shape[1], input_mask)
print(f"final input mask: {input_mask[:, :, None]}")
print(f"Output: {output * input_mask[:, :, None]}")
print(f"\n Attention: {attention}")
    