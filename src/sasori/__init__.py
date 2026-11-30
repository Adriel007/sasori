

_LAZY = {
    "collect_hessians": (".calibrate", "collect_hessians"),
    "quantize_model_data_aware_": (".calibrate", "quantize_model_data_aware_"),
    "GGML_TYPES": (".ggml_types", "ALL"),
    "TQ2P": (".ggml_types", "TQ2P"),
    "TQ3P": (".ggml_types", "TQ3P"),
    "DualTernaryLinear": (".linear", "DualTernaryLinear"),
    "bytes_per_block": (".pack", "bytes_per_block"),
    "bytes_per_block_k": (".pack", "bytes_per_block_k"),
    "pack_dualplane": (".pack", "pack_dualplane"),
    "pack_kplane": (".pack", "pack_kplane"),
    "pack_kplane_full": (".pack", "pack_kplane_full"),
    "pack_outliers": (".pack", "pack_outliers"),
    "unpack_dualplane": (".pack", "unpack_dualplane"),
    "unpack_kplane": (".pack", "unpack_kplane"),
    "unpack_kplane_full": (".pack", "unpack_kplane_full"),
    "unpack_outliers": (".pack", "unpack_outliers"),
    "predict_from_sqnr": (".predict_k", "predict_from_sqnr"),
    "probit_retention": (".predict_k", "probit_retention"),
    "suggest_k": (".predict_k", "suggest_k"),
    "QuantStats": (".quantize", "QuantStats"),
    "materialize_model_": (".quantize", "materialize_model_"),
    "quantize_model_": (".quantize", "quantize_model_"),
    "DualPlane": (".reconstruct", "DualPlane"),
    "KPlane": (".reconstruct", "KPlane"),
    "quantize_matrix": (".reconstruct", "quantize_matrix"),
    "quantize_matrix_k": (".reconstruct", "quantize_matrix_k"),
    "quantize_k_prefix_constrained": (".reconstruct", "quantize_k_prefix_constrained"),
    "RECIPES": (".rotate", "RECIPES"),
    "Recipe": (".rotate", "Recipe"),
    "fuse_rotation_": (".rotate", "fuse_rotation_"),
    "fuse_rotation_gated_": (".rotate", "fuse_rotation_gated_"),
    "get_recipe": (".rotate", "get_recipe"),
    "quantize_model_with_recipe_": (".rotate", "quantize_model_with_recipe_"),

    "iter_tasks": (".stream", "iter_tasks"),
    "QuantTask": (".stream", "QuantTask"),
    "PassThrough": (".stream", "PassThrough"),
    "quantize_stream": (".pipeline", "quantize_stream"),
    "quantize_checkpoint": (".pipeline", "quantize_checkpoint"),
    "write_gguf": (".gguf_writer", "write_gguf"),
    "register_tq2p": (".gguf_writer", "register_tq2p"),
    
    "analyze": (".analyze", None),
    "calibrate": (".calibrate", None),
    "ggml_types": (".ggml_types", None),
    "gguf_writer": (".gguf_writer", None),
    "linear": (".linear", None),
    "pack": (".pack", None),
    "pipeline": (".pipeline", None),
    "predict_k": (".predict_k", None),
    "quantize": (".quantize", None),
    "reconstruct": (".reconstruct", None),
    "rotate": (".rotate", None),
    "stream": (".stream", None),
}

__all__ = sorted(n for n, (_, attr) in _LAZY.items() if attr is not None)

def __getattr__(name: str):
    try:
        mod_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    from importlib import import_module

    module = import_module(mod_name, __name__)
    obj = module if attr is None else getattr(module, attr)
    globals()[name] = obj
    return obj

def __dir__():
    return sorted(set(globals()) | set(_LAZY))
