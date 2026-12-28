# Eval script dependencies

Train scripts are self-contained in this repo.

Some `scripts/eval_*.py` still import shared morph/info helpers from TokenGraph
(`evaluate_lines`, CoNLL-U loaders, MBA). Options when you run eval:

1. Install sibling `monolith_tokengraph` editable and keep `src` on `PYTHONPATH`, or
2. Later vendor `metrics` / `morph_eval` / `info_metrics` / `conllu` into `src/evalkit/`.
