# M3 verified PTQ1_0 CPU transcoder

The implementation lives in `ternarypeft.ptq_codec` so installed packages do
not depend on a checkout-local helper or external runtime directory. This
compatibility module re-exports that package implementation for archived
Colab scripts. It converts the documented PTQ1_0/PQ2_0 blocks into packed
uint32 values and affine FP16 group scales; it does not modify GGUF files or
perform model inference. This is not a general GGUF transcoder.
