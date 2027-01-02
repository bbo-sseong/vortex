extern void device_step(unsigned pos, const float* embedding,
                        const float* const* weights, float* out);
float* forward(Transformer* t, int token, int pos) {
    TransformerWeights* w=&t->weights;
    const float* weights[]={
        w->rms_att_weight, w->wq, w->wk, w->wv, w->wo, w->rms_ffn_weight,
        w->w1, w->w3, w->w2, w->rms_final_weight, w->wcls
    };
    device_step(pos, w->token_embedding_table + token*t->config.dim,
                weights, t->state.logits);
    return t->state.logits;
}
