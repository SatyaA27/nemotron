# safe_mix_preview

Deterministic data-only preview mix (NOT wired into any trainer).

- total rows: 1600
- selection seed: 20260611
- row counts: {"bit_manipulation": 160, "cryptarithm_guess": 320, "cryptarithm_deduce": 320, "replay_other": 800}
- realized row fractions: {"bit_manipulation": 0.1, "cryptarithm_guess": 0.2, "cryptarithm_deduce": 0.2, "replay_other": 0.5}
- realized token fractions: {"bit_manipulation": 0.309401, "cryptarithm_guess": 0.042616, "cryptarithm_deduce": 0.045706, "replay_other": 0.602276}
- realized supervised-token fractions: {"bit_manipulation": 0.315227, "cryptarithm_guess": 0.039095, "cryptarithm_deduce": 0.042134, "replay_other": 0.603544}
- replay breakdown: {"cipher": 183, "equation_numeric_deduce": 62, "equation_numeric_guess": 2, "gravity": 185, "numeral": 183, "unit_conversion": 185}

Built by scripts/build_verified_safe_mix.py; see manifest.json for full reporting including token-level composition.
