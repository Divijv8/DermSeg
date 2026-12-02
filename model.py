"""
FCT + ResNet-50 model definition for inference.

This is a faithful copy of `build_fct_resnet50` from fct-resnet50-isic.ipynb.
The layer creation order MUST stay identical to the notebook, because the
.weights.h5 file maps weights onto layers by their (auto-generated) names.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import (
    Conv2D, UpSampling2D, Dropout, concatenate, DepthwiseConv2D, MultiHeadAttention
)
from tensorflow.keras.models import Sequential

INPUT_SIZE = 224
NUM_CLASSES = 2

# Decoder block 9 runs attention over 112x112 = 12,544 positions: the full
# attention matrix is 12544^2 x 2 heads x 4 B ~= 1.26 GB (plus softmax copies),
# which crashes small servers. Chunking over query rows gives the identical
# result with a tiny fraction of the memory.
CHUNKED_ATTENTION = True
QUERY_CHUNK = 512


def chunked_mha(mha, query, key, value):
    """Same math as keras MultiHeadAttention(query, value, key=key) with no mask
    and no dropout (attention over all spatial axes), computed in query chunks."""
    q = mha._query_dense(query)   # (B, H, W, heads, dk)
    k = mha._key_dense(key)
    v = mha._value_dense(value)   # (B, H, W, heads, dv)
    shp = tf.shape(q)
    b, h, w, nh = shp[0], shp[1], shp[2], shp[3]
    dk, dv = q.shape[-1], v.shape[-1]
    q = tf.reshape(q, [b, h * w, nh, dk]) * (1.0 / float(np.sqrt(dk)))
    k = tf.reshape(k, [b, h * w, nh, dk])
    v = tf.reshape(v, [b, h * w, nh, dv])
    n = q.shape[1] if q.shape[1] is not None else int(h * w)
    outs = []
    for s in range(0, n, QUERY_CHUNK):
        scores = tf.einsum('bqhd,bkhd->bhqk', q[:, s:s + QUERY_CHUNK], k)
        probs = tf.nn.softmax(scores, axis=-1)
        outs.append(tf.einsum('bhqk,bkhd->bqhd', probs, v))
    o = tf.reshape(tf.concat(outs, axis=1), [b, h, w, nh, dv])
    return mha._output_dense(o)


def build_fct_resnet50(input_size=INPUT_SIZE, num_classes=NUM_CLASSES):
    training = True  # kept identical to training code; all drop rates are 0 so it is a no-op

    class StochasticDepth(layers.Layer):
        def __init__(self, drop_prop, **kwargs):
            super().__init__(**kwargs)
            self.drop_prob = drop_prop

        def call(self, x, training=training):
            if training and self.drop_prob > 0.0:
                keep_prob = 1 - self.drop_prob
                shape = (tf.shape(x)[0],) + (1,) * (len(tf.shape(x)) - 1)
                r = keep_prob + tf.random.uniform(shape, 0, 1)
                return (x / keep_prob) * tf.floor(r)
            return x

    def wide_focus(x, f):
        x1 = layers.Conv2D(f, 3, padding='same', activation=tf.nn.gelu)(x)
        x1 = layers.Dropout(0.1)(x1)
        x2 = layers.Conv2D(f, 3, padding='same', dilation_rate=2, activation=tf.nn.gelu)(x)
        x2 = layers.Dropout(0.1)(x2)
        added = layers.Add()([x1, x2])
        out = layers.Conv2D(f, 3, padding='same', activation=tf.nn.gelu)(added)
        out = layers.Dropout(0.1)(out)
        return out

    class ConvAttention(layers.Layer):
        def __init__(self, dim_out, num_heads, proj_drop=0.0,
                     kernel_size=3, stride_kv=1, stride_q=1,
                     padding_kv='same', padding_q='same',
                     attention_bias=True, **kwargs):
            super().__init__(**kwargs)
            self.dim = dim_out
            self.num_heads = num_heads

            def _proj(k, s, p):
                return Sequential([
                    DepthwiseConv2D(k, padding=p, strides=s, use_bias=False),
                    layers.LayerNormalization(),
                ])

            self.proj_q = _proj(kernel_size, stride_q, padding_q)
            self.proj_k = _proj(kernel_size, stride_kv, padding_kv)
            self.proj_v = _proj(kernel_size, stride_kv, padding_kv)
            self.attn = MultiHeadAttention(num_heads, dim_out, use_bias=attention_bias)
            self.drop = layers.Dropout(proj_drop)

        def call(self, x, training=training, **kwargs):
            q = self.proj_q(x)
            k = self.proj_k(x)
            v = self.proj_v(x)
            if not self.attn.built or not CHUNKED_ATTENTION:
                out = self.attn(q, v, key=k)   # first (symbolic) call builds the weights
            else:
                out = chunked_mha(self.attn, q, k, v)
            if training:
                out = self.drop(out)
            return out

    def att_block(x_in, num_heads, dpr=0.0):
        c = x_in.shape[-1]
        attn_out = ConvAttention(dim_out=c, num_heads=num_heads)(x_in, training=training)
        attn_out = StochasticDepth(dpr)(attn_out)
        attn_out = Conv2D(c, 3, 1, padding='same', activation='relu')(attn_out)
        x2 = layers.Add()([attn_out, x_in])
        x3 = layers.LayerNormalization(epsilon=1e-5)(x2)
        x3 = wide_focus(x3, c)
        x3 = StochasticDepth(dpr)(x3)
        x3 = layers.Add()([x3, x2])
        return x3

    enc_filters = [16, 32, 64, 128, 384]
    dec_filters = [128, 64, 32, 16]
    att_heads = [2, 2, 2, 2, 2]
    initializer = 'he_normal'
    drp_out = 0.3
    act = 'relu'

    inputs = layers.Input((input_size, input_size, 3), name='input_image')

    # weights=None: the trained .weights.h5 overwrites the backbone anyway,
    # so we skip downloading the ImageNet weights.
    backbone = tf.keras.applications.ResNet50(
        include_top=False, weights=None, input_tensor=inputs,
    )

    r1 = backbone.get_layer('conv1_relu').output
    r2 = backbone.get_layer('conv2_block3_out').output
    r3 = backbone.get_layer('conv3_block4_out').output
    r4 = backbone.get_layer('conv4_block6_out').output
    r5 = backbone.get_layer('conv5_block3_out').output

    def project(x, out_channels, name):
        x = Conv2D(out_channels, 1, padding='same',
                   kernel_initializer=initializer, name=name + '_proj')(x)
        x = layers.BatchNormalization(name=name + '_bn')(x)
        x = layers.Activation('relu', name=name + '_relu')(x)
        return x

    skip1 = project(r1, enc_filters[0], 'skip1')
    skip2 = project(r2, enc_filters[1], 'skip2')
    skip3 = project(r3, enc_filters[2], 'skip3')
    skip4 = project(r4, enc_filters[3], 'skip4')

    bottleneck = project(r5, enc_filters[4], 'bottleneck')
    bottleneck = layers.LayerNormalization(epsilon=1e-5)(bottleneck)
    bottleneck = att_block(bottleneck, num_heads=att_heads[0], dpr=0.0)

    def up_block(x, skip, f, heads):
        x = layers.LayerNormalization(epsilon=1e-5)(x)
        x = Conv2D(f, 2, padding='same', activation=act,
                   kernel_initializer=initializer)(UpSampling2D((2, 2))(x))
        x = concatenate([skip, x], axis=3)
        x = Conv2D(f, 3, 1, padding='same', activation=act, kernel_initializer=initializer)(x)
        x = Conv2D(f, 3, 1, padding='same', activation=act, kernel_initializer=initializer)(x)
        x = Dropout(drp_out)(x)
        return att_block(x, num_heads=heads, dpr=0.0)

    x = up_block(bottleneck, skip4, dec_filters[0], att_heads[1])   # block 6
    x = up_block(x, skip3, dec_filters[1], att_heads[2])            # block 7
    skip7 = x
    x = up_block(x, skip2, dec_filters[2], att_heads[3])            # block 8
    skip8 = x
    x = up_block(x, skip1, dec_filters[3], att_heads[4])            # block 9
    skip9 = x

    def head(x, n_up, f, name):
        x = layers.LayerNormalization(epsilon=1e-5)(x)
        for _ in range(n_up):
            x = UpSampling2D((2, 2))(x)
        x = Conv2D(f, 3, padding='same', activation=act, kernel_initializer=initializer)(x)
        x = Conv2D(f, 3, padding='same', activation=act, kernel_initializer=initializer)(x)
        return Conv2D(num_classes, (1, 1), activation='softmax', name=name)(x)

    out1 = head(skip7, 3, dec_filters[1], 'pred1')
    out2 = head(skip8, 2, dec_filters[2], 'pred2')
    out3 = head(skip9, 1, dec_filters[3], 'final')

    return keras.Model(inputs=inputs, outputs=[out1, out2, out3], name='FCT_ResNet50')


def load_model(weights_path):
    """Load either the original Keras .weights.h5 or the compact float16 .npz
    (model weights only, in model.get_weights() order — see kaggle_shrink_weights.py)."""
    keras.backend.clear_session()  # reset auto layer-name counters so names match the checkpoint
    model = build_fct_resnet50()
    if weights_path.endswith(".npz"):
        with np.load(weights_path) as z:
            weights = [z[f"w{i}"].astype(np.float32) for i in range(len(z.files))]
        model.set_weights(weights)
        del weights
    else:
        model.load_weights(weights_path)
    return model


def preprocess(rgb_uint8):
    """HxWx3 uint8 RGB -> (1,224,224,3) float32, same as the training pipeline."""
    img = tf.image.resize(rgb_uint8, [INPUT_SIZE, INPUT_SIZE], method='bilinear')
    img = tf.cast(img, tf.float32)
    img = tf.keras.applications.resnet50.preprocess_input(img)
    return img[tf.newaxis, ...]


def predict_mask(model, rgb_uint8):
    """Returns (lesion probability map 224x224 float32, binary mask 224x224 uint8)."""
    preds = model(preprocess(rgb_uint8), training=False)
    final = preds[2][0].numpy()          # (224, 224, 2) softmax
    prob = final[..., 1]
    mask = (np.argmax(final, axis=-1)).astype(np.uint8)
    return prob, mask
