"""Verify constant 0 does not fit CH test outputs."""
import sys
sys.path.insert(0, '.')
from reasoners.bit_manipulation import _composite_apply_byte
# CH test: output = 0000000X, X = bit 0 of input
for x in range(8):
    inp = f'{x:08b}'
    out = f'0000000{inp[0]}'
    out_int = int(out, 2)
    pred = _composite_apply_byte('0', ())
    print(f'  {inp} -> {out}  const_0_pred={pred}  match={pred == out_int}')
