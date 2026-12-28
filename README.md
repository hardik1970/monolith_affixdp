# monolith_affixdp

**AffixDP** — mine affix evidence, then encode with morphology-biased dynamic programming on a frozen NPMI vocab (typically beta `1.2`).

## Package

`src/affix_dp/` — `AffixDPTokenizer`, `mine_affix_bundle`.

## Install / train

```bash
pip install -e ".[dev]"
python scripts/train_affixdp.py
```

Config: `configs/train.yaml`. Notes: `docs/research.md`.

## License

MIT