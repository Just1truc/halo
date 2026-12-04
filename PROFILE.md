# Worker profile

## CPU
```
CPU(s):                                  16
Model name:                              AMD Ryzen 7 7700X 8-Core Processor
Thread(s) per core:                      2
Core(s) per socket:                      8
Socket(s):                               1
L3 cache:                                32 MiB (1 instance)
```

## Scaling (tokenize_dataset, cold, 16 CPUs pinned)

| workers | mode | tokens/s | total s | map s | filter s | cache-key s | other s | ids sha |
|---|---|---|---|---|---|---|---|---|
| 1 | row | 716,119 | 140.583 | 110.034 | 30.549 | 0.528 | 0.0 | 123dbd402e10682f |
| 1 | batched | 763,656 | 131.832 | 101.265 | 30.567 | 0.532 | 0.0 | 123dbd402e10682f |
| 2 | row | 1,267,299 | 79.44 | 63.542 | 15.898 | 0.526 | 0.0 | 123dbd402e10682f |
| 2 | batched | 1,358,366 | 74.114 | 58.189 | 15.925 | 0.514 | 0.0 | 123dbd402e10682f |
| 4 | row | 2,192,472 | 45.918 | 37.364 | 8.554 | 0.508 | 0.0 | 123dbd402e10682f |
| 4 | batched | 2,314,851 | 43.491 | 35.02 | 8.47 | 0.524 | 0.0 | 123dbd402e10682f |
| 8 | row | 3,316,044 | 30.36 | 25.435 | 4.925 | 0.526 | 0.0 | 123dbd402e10682f |
| 8 | batched | 3,506,383 | 28.712 | 23.731 | 4.981 | 0.519 | 0.0 | 123dbd402e10682f |
| 16 | row | 3,499,856 | 28.765 | 24.206 | 4.559 | 0.505 | 0.0 | 123dbd402e10682f |
| 16 | batched | 3,722,785 | 27.043 | 22.462 | 4.581 | 0.507 | 0.0 | 123dbd402e10682f |

## py-spy, 16 workers (share of samples)
```json
{
 "row": {
  "samples": 57710,
  "share": {
   "tokenizer call": 0.591,
   "other": 0.171,
   "arrow read/format": 0.135,
   "pickling": 0.05,
   "arrow write": 0.026,
   "halo row/batch python": 0.022,
   "fingerprint/cache key": 0.004,
   "rejection filter": 0.0
  },
  "top_leaves": [
   [
    "_encode_plus (transformers/tokenization_utils_tokenizers.py:1099)",
    0.529
   ],
   [
    "extract_column (datasets/formatting/formatting.py:147)",
    0.134
   ],
   [
    "_recv (multiprocess/connection.py:398)",
    0.127
   ],
   [
    "load (dill/_dill.py:453)",
    0.043
   ],
   [
    "_convert_encoding (transformers/tokenization_utils_tokenizers.py:816)",
    0.033
   ],
   [
    "_arrow_array (datasets/arrow_writer.py:340)",
    0.016
   ],
   [
    "convert_to_tensors (transformers/tokenization_utils_base.py:680)",
    0.015
   ],
   [
    "process_row (halo/data/pipeline/text_rows.py:216)",
    0.013
   ],
   [
    "_send (multiprocess/connection.py:387)",
    0.007
   ],
   [
    "<genexpr> (datasets/utils/json.py:87)",
    0.005
   ],
   [
    "_call_with_frames_removed (<frozen importlib._bootstrap>:488)",
    0.005
   ],
   [
    "accept (socket.py:295)",
    0.004
   ],
   [
    "_finish_text_ids (halo/data/pipeline/text_rows.py:161)",
    0.003
   ],
   [
    "worker (multiprocess/pool.py:138)",
    0.003
   ],
   [
    "iter_outputs (datasets/arrow_dataset.py:3951)",
    0.002
   ],
   [
    "write (datasets/arrow_writer.py:682)",
    0.002
   ],
   [
    "prepare_outputs (datasets/arrow_dataset.py:3843)",
    0.002
   ],
   [
    "process 1156:\"\"",
    0.001
   ],
   [
    "one (prof_workers.py:114)",
    0.001
   ],
   [
    "_convert_encoding (transformers/tokenization_utils_tokenizers.py:821)",
    0.001
   ],
   [
    "__init__ (datasets/formatting/formatting.py:292)",
    0.001
   ],
   [
    "__iter__ (datasets/arrow_dataset.py:2764)",
    0.001
   ],
   [
    "__instancecheck__ (<frozen abc>:119)",
    0.001
   ],
   [
    "find_mixed_struct_types_field_paths (datasets/utils/json.py:83)",
    0.001
   ],
   [
    "__init__ (dill/_dill.py:448)",
    0.001
   ]
  ]
 },
 "batched": {
  "samples": 50877,
  "share": {
   "tokenizer call": 0.672,
   "arrow read/format": 0.146,
   "other": 0.059,
   "pickling": 0.052,
   "halo row/batch python": 0.044,
   "arrow write": 0.023,
   "fingerprint/cache key": 0.005,
   "rejection filter": 0.0
  },
  "top_leaves": [
   [
    "_encode_plus (transformers/tokenization_utils_tokenizers.py:1099)",
    0.66
   ],
   [
    "extract_column (datasets/formatting/formatting.py:147)",
    0.148
   ],
   [
    "load (dill/_dill.py:453)",
    0.05
   ],
   [
    "_recv (multiprocess/connection.py:398)",
    0.029
   ],
   [
    "process_batch (halo/data/pipeline/text_rows.py:189)",
    0.028
   ],
   [
    "_arrow_array (datasets/arrow_writer.py:340)",
    0.018
   ],
   [
    "_finish_text_ids (halo/data/pipeline/text_rows.py:161)",
    0.007
   ],
   [
    "_call_with_frames_removed (<frozen importlib._bootstrap>:488)",
    0.005
   ],
   [
    "_finish_text_ids (halo/data/pipeline/text_rows.py:162)",
    0.005
   ],
   [
    "_convert_encoding (transformers/tokenization_utils_tokenizers.py:816)",
    0.004
   ],
   [
    "_convert_encoding (transformers/tokenization_utils_tokenizers.py:826)",
    0.004
   ],
   [
    "iter_outputs (datasets/arrow_dataset.py:3951)",
    0.003
   ],
   [
    "worker (multiprocess/pool.py:138)",
    0.002
   ],
   [
    "_map_single (datasets/arrow_dataset.py:3998)",
    0.002
   ],
   [
    "accept (socket.py:295)",
    0.002
   ],
   [
    "one (prof_workers.py:114)",
    0.002
   ],
   [
    "process 1378:\"\"",
    0.002
   ],
   [
    "_convert_encoding (transformers/tokenization_utils_tokenizers.py:821)",
    0.002
   ],
   [
    "<genexpr> (datasets/utils/json.py:87)",
    0.001
   ],
   [
    "_launch (multiprocess/popen_fork.py:66)",
    0.001
   ],
   [
    "cast (pyarrow/compute.py:414)",
    0.001
   ],
   [
    "apply_function (datasets/arrow_dataset.py:3872)",
    0.001
   ],
   [
    "__init__ (transformers/tokenization_utils_tokenizers.py:402)",
    0.001
   ],
   [
    "_recv (multiprocess/connection.py:405)",
    0.001
   ],
   [
    "write (fsspec/implementations/local.py:472)",
    0.001
   ]
  ]
 }
}
```

## cProfile row, 1 worker (tottime)
```
         5830578 function calls (5826295 primitive calls) in 15.376 seconds

   Ordered by: internal time
   List reduced from 868 to 30 due to restriction <30>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
    10000    9.336    0.001    9.336    0.001 {method 'encode_batch' of 'tokenizers.Tokenizer' objects}
    10020    3.024    0.000    3.024    0.000 /usr/local/lib/python3.12/dist-packages/datasets/formatting/formatting.py:146(extract_column)
       30    0.471    0.016    0.880    0.029 /usr/local/lib/python3.12/dist-packages/datasets/arrow_writer.py:296(_arrow_array)
    20000    0.250    0.000    0.250    0.000 /usr/local/lib/python3.12/dist-packages/transformers/tokenization_utils_base.py:680(convert_to_tensors)
       13    0.213    0.016    0.213    0.016 /usr/lib/python3.12/json/encoder.py:205(iterencode)
    10000    0.198    0.000    0.200    0.000 /usr/local/lib/python3.12/dist-packages/transformers/tokenization_utils_tokenizers.py:784(_convert_encoding)
    10000    0.186    0.000   10.415    0.001 /home/ostentatoire/halo-private/halo/data/pipeline/text_rows.py:212(process_row)
  2053974    0.173    0.000    0.291    0.000 /usr/local/lib/python3.12/dist-packages/datasets/utils/json.py:87(<genexpr>)
  2362497    0.152    0.000    0.190    0.000 {built-in method builtins.isinstance}
        9    0.123    0.014    0.123    0.014 /usr/lib/python3.12/json/decoder.py:343(raw_decode)
        1    0.120    0.120    0.120    0.120 {method 'to_str' of 'tokenizers.Tokenizer' objects}
      139    0.108    0.001    0.108    0.001 {method '__reduce_ex__' of 'object' objects}
    10000    0.082    0.000    9.965    0.001 /usr/local/lib/python3.12/dist-packages/transformers/tokenization_utils_tokenizers.py:980(_encode_plus)
    10063    0.080    0.000    0.372    0.000 {built-in method builtins.any}
    10012    0.070    0.000   13.721    0.001 /usr/local/lib/python3.12/dist-packages/datasets/arrow_dataset.py:3927(iter_outputs)
    10000    0.069    0.000    0.070    0.000 /home/ostentatoire/halo-private/halo/data/pipeline/text_rows.py:155(_finish_text_ids)
    10000    0.065    0.000    0.965    0.000 /usr/local/lib/python3.12/dist-packages/datasets/arrow_writer.py:666(write)
    10010    0.047    0.000    0.077    0.000 /usr/local/lib/python3.12/dist-packages/datasets/arrow_dataset.py:3826(prepare_outputs)
    10000    0.045    0.000   10.054    0.001 /usr/local/lib/python3.12/dist-packages/transformers/tokenization_utils_base.py:2458(__call__)
        3    0.030    0.010    0.030    0.010 {method 'get_vocab_size' of 'tokenizers.Tokenizer' objects}
    10010    0.025    0.000   13.578    0.001 /usr/local/lib/python3.12/dist-packages/datasets/arrow_dataset.py:3869(apply_function)
    20020    0.023    0.000    0.109    0.000 /usr/local/lib/python3.12/dist-packages/datasets/formatting/formatting.py:637(format_table)
        2    0.021    0.010    0.527    0.264 /home/ostentatoire/halo-private/halo/data/pipeline/map_cache_key.py:114(_leaf_tokenizer_identity)
    10004    0.020    0.000    0.027    0.000 /usr/local/lib/python3.12/dist-packages/transformers/tokenization_utils_base.py:1317(__getattr__)
    20000    0.020    0.000    0.312    0.000 /usr/local/lib/python3.12/dist-packages/transformers/tokenization_utils_base.py:237(__init__)
    10010    0.019    0.000    0.023    0.000 /usr/local/lib/python3.12/dist-packages/datasets/formatting/formatting.py:288(__init__)
        2    0.019    0.009    0.389    0.195 /usr/local/lib/python3.12/dist-packages/datasets/utils/json.py:65(find_mixed_struct_types_field_paths)
    90243    0.019    0.000    0.027    0.000 {built-in method _abc._abc_instancecheck}
       14    0.019    0.001    0.019    0.001 {built-in method _hashlib.openssl_md5}
    10001    0.018    0.000    0.073    0.000 /usr/local/lib/python3.12/dist-packages/datasets/arrow_dataset.py:2750(__iter__)



```

## cProfile batched, 1 worker (tottime)
```
         1259264 function calls (1254169 primitive calls) in 14.039 seconds

   Ordered by: internal time
   List reduced from 862 to 30 due to restriction <30>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       40    8.533    0.213    8.533    0.213 {method 'encode_batch' of 'tokenizers.Tokenizer' objects}
      100    2.936    0.029    2.936    0.029 /usr/local/lib/python3.12/dist-packages/datasets/formatting/formatting.py:146(extract_column)
       90    0.458    0.005    0.565    0.006 /usr/local/lib/python3.12/dist-packages/datasets/arrow_writer.py:296(_arrow_array)
    10000    0.384    0.000    0.385    0.000 /usr/local/lib/python3.12/dist-packages/transformers/tokenization_utils_tokenizers.py:784(_convert_encoding)
       40    0.355    0.009    9.243    0.231 /home/ostentatoire/halo-private/halo/data/pipeline/text_rows.py:178(process_batch)
       55    0.297    0.005   13.157    0.239 /usr/local/lib/python3.12/dist-packages/datasets/arrow_dataset.py:3668(_map_single)
       13    0.200    0.015    0.200    0.015 /usr/lib/python3.12/json/encoder.py:205(iterencode)
        1    0.122    0.122    0.122    0.122 {method 'to_str' of 'tokenizers.Tokenizer' objects}
        9    0.120    0.013    0.120    0.013 /usr/lib/python3.12/json/decoder.py:343(raw_decode)
      141    0.114    0.001    0.114    0.001 {method '__reduce_ex__' of 'object' objects}
    10000    0.085    0.000    0.086    0.000 /home/ostentatoire/halo-private/halo/data/pipeline/text_rows.py:155(_finish_text_ids)
       40    0.083    0.002    9.003    0.225 /usr/local/lib/python3.12/dist-packages/transformers/tokenization_utils_tokenizers.py:980(_encode_plus)
       52    0.060    0.001   12.266    0.236 /usr/local/lib/python3.12/dist-packages/datasets/arrow_dataset.py:3927(iter_outputs)
   449890    0.036    0.000    0.061    0.000 /usr/local/lib/python3.12/dist-packages/datasets/utils/json.py:87(<genexpr>)
        3    0.030    0.010    0.030    0.010 {method 'get_vocab_size' of 'tokenizers.Tokenizer' objects}
   513147    0.029    0.000    0.030    0.000 {built-in method builtins.isinstance}
        4    0.020    0.005    0.513    0.128 /home/ostentatoire/halo-private/halo/data/pipeline/map_cache_key.py:114(_leaf_tokenizer_identity)
       14    0.018    0.001    0.018    0.001 {built-in method _hashlib.openssl_md5}
    10066    0.018    0.000    0.080    0.000 {built-in method builtins.any}
       50    0.016    0.000   12.203    0.244 /usr/local/lib/python3.12/dist-packages/datasets/arrow_dataset.py:3869(apply_function)
       90    0.016    0.000    0.016    0.000 /usr/local/lib/python3.12/dist-packages/pyarrow/compute.py:348(cast)
      465    0.010    0.000    0.010    0.000 {method 'write' of '_io.BufferedWriter' objects}
       10    0.007    0.001    2.941    0.294 /usr/local/lib/python3.12/dist-packages/datasets/arrow_dataset.py:7303(get_indices_from_mask_function)
    10000    0.006    0.000    0.014    0.000 /home/ostentatoire/halo-private/halo/data/pipeline/rejected_rows.py:42(is_content_bearing)
        2    0.004    0.002    0.083    0.041 /usr/local/lib/python3.12/dist-packages/datasets/utils/json.py:65(find_mixed_struct_types_field_paths)
    10000    0.004    0.000    0.021    0.000 /home/ostentatoire/halo-private/halo/data/pipeline/rejected_rows.py:58(is_valid_example)
    10000    0.003    0.000    0.004    0.000 /home/ostentatoire/halo-private/halo/data/pipeline/rejected_rows.py:51(<genexpr>)
     1152    0.003    0.000    0.003    0.000 {method 'write' of '_io.BytesIO' objects}
        4    0.003    0.001    0.003    0.001 {method 'close' of '_io.BufferedWriter' objects}
       50    0.003    0.000    0.014    0.000 /usr/local/lib/python3.12/dist-packages/datasets/arrow_writer.py:767(_write_table)



```
