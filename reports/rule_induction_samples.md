## arithmetic

### db8e3478798e (easy)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. (62, 30) -> 1860
2. (15, 25) -> 375
3. (11, 13) -> 143
4. (89, 3) -> 267

Query:
(98, 23) -> ?
```

Completion:

```text
Observations:
- Outputs vary across 4 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. mod.
2. multiply.

Testing:
- Candidate 1 fails: (62, 30) would map to 2, but the demonstration output is 1860.
- Candidate 2 checks:
  - (62, 30): 62 * 30 = 1860; output 1860.
  - (15, 25): 15 * 25 = 375; output 375.
  - (11, 13): 11 * 13 = 143; output 143.
  - Matches every demonstration.

Apply:
- 98 * 23 = 2254.
- Therefore (98, 23) maps to 2254.

Verify:
- Independent stage check: 98 * 23 = 2254.
- The boxed answer is 2254.

\boxed{2254}
```

### a6db45caac80 (medium)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. (48, 16) -> 12
2. (10, 14) -> 3
3. (26, 14) -> 7
4. (61, 21) -> 15
5. (89, 30) -> 23
6. (23, 23) -> 5

Query:
(82, 40) -> ?
```

Completion:

```text
Observations:
- Outputs vary across 6 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. or -> right shift shift=2.
2. multiply -> right shift shift=2.
3. xor -> right shift shift=2.
4. or -> mask bits mask=7.
5. abs diff -> right shift shift=2.

Testing:
- Candidate 1 checks:
  - (48, 16): 48 or 16 = 48; 48 >> 2 = 12; output 12.
  - (10, 14): 10 or 14 = 14; 14 >> 2 = 3; output 3.
  - (26, 14): 26 or 14 = 30; 30 >> 2 = 7; output 7.
  - Matches every demonstration.
- Candidate 2 fails: (48, 16) would map to 192, but the demonstration output is 12.
- Candidate 3 fails: (48, 16) would map to 8, but the demonstration output is 12.
- Candidate 4 fails: (48, 16) would map to 0, but the demonstration output is 12.
- Candidate 5 fails: (48, 16) would map to 8, but the demonstration output is 12.

Apply:
- 82 or 40 = 122.
- 122 >> 2 = 30.
- Therefore (82, 40) maps to 30.

Verify:
- Independent stage check: 82 or 40 = 122; 122 >> 2 = 30.
- The boxed answer is 30.

\boxed{30}
```

### c2683a720ca1 (medium)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. (54, 7) -> 12
2. (36, 31) -> 16
3. (9, 12) -> 2
4. (29, 17) -> 9
5. (17, 34) -> 10
6. (74, 20) -> 23
7. (64, 8) -> 15

Query:
(65, 4) -> ?
```

Completion:

```text
Observations:
- Outputs vary across 7 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. or -> right shift shift=2.
2. digit sum pair -> right shift shift=2.

Testing:
- Candidate 1 fails: (54, 7) would map to 13, but the demonstration output is 12.
- Candidate 2 checks:
  - (54, 7): 54 digit_sum_pair 7 = 51; 51 >> 2 = 12; output 12.
  - (36, 31): 36 digit_sum_pair 31 = 67; 67 >> 2 = 16; output 16.
  - (9, 12): 9 digit_sum_pair 12 = 11; 11 >> 2 = 2; output 2.
  - Matches every demonstration.

Apply:
- 65 digit_sum_pair 4 = 69.
- 69 >> 2 = 17.
- Therefore (65, 4) maps to 17.

Verify:
- Independent stage check: 65 digit_sum_pair 4 = 69; 69 >> 2 = 17.
- The boxed answer is 17.

\boxed{17}
```

## bit_style

### 2d813863db12 (easy)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. (55, 12) -> 59
2. (69, 53) -> 112
3. (57, 32) -> 25
4. (64, 5) -> 69
5. (123, 46) -> 85
6. (47, 30) -> 49

Query:
(24, 56) -> ?
```

Completion:

```text
Observations:
- Outputs vary across 6 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. and.
2. multiply.
3. xor.

Testing:
- Candidate 1 fails: (55, 12) would map to 4, but the demonstration output is 59.
- Candidate 2 fails: (55, 12) would map to 660, but the demonstration output is 59.
- Candidate 3 checks:
  - (55, 12): 55 xor 12 = 59; output 59.
  - (69, 53): 69 xor 53 = 112; output 112.
  - (57, 32): 57 xor 32 = 25; output 25.
  - Matches every demonstration.

Apply:
- 24 xor 56 = 32.
- Therefore (24, 56) maps to 32.

Verify:
- Independent stage check: 24 xor 56 = 32.
- The boxed answer is 32.

\boxed{32}
```

### 3691644487c9 (easy)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 6 -> 6
2. 75 -> 3
3. 111 -> 7
4. 33 -> 1
5. 24 -> 0

Query:
82 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 5 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. digit product.
2. swap digits.
3. mask bits mask=7.
4. digit sum.

Testing:
- Candidate 1 fails: 75 would map to 35, but the demonstration output is 3.
- Candidate 2 fails: 75 would map to 57, but the demonstration output is 3.
- Candidate 3 checks:
  - 6: 6 & 7 = 6; output 6.
  - 75: 75 & 7 = 3; output 3.
  - 111: 111 & 7 = 7; output 7.
  - Matches every demonstration.
- Candidate 4 fails: 75 would map to 12, but the demonstration output is 3.

Apply:
- 82 & 7 = 2.
- Therefore 82 maps to 2.

Verify:
- Independent stage check: 82 & 7 = 2.
- The boxed answer is 2.

\boxed{2}
```

### e3a77dbf0c06 (easy)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 2 -> 1
2. 75 -> 4
3. 6 -> 2
4. 94 -> 5
5. 74 -> 3

Query:
119 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 5 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. mask bits mask=7.
2. count set bits width=8.

Testing:
- Candidate 1 fails: 2 would map to 2, but the demonstration output is 1.
- Candidate 2 checks:
  - 2: count set bits(2) = 1; output 1.
  - 75: count set bits(75) = 4; output 4.
  - 6: count set bits(6) = 2; output 2.
  - Matches every demonstration.

Apply:
- count set bits(119) = 6.
- Therefore 119 maps to 6.

Verify:
- Independent stage check: count set bits(119) = 6.
- The boxed answer is 6.

\boxed{6}
```

## composition

### 280865f4e4dc (medium)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. (19, 47) -> 4
2. (94, 17) -> 7
3. (45, 5) -> 0
4. (40, 1) -> 1
5. (26, 39) -> 5
6. (9, 10) -> 3
7. (21, 15) -> 2

Query:
(38, 16) -> ?
```

Completion:

```text
Observations:
- Outputs vary across 7 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. xor -> digit sum.
2. xor -> mask bits mask=7.
3. xor -> count set bits width=8.

Testing:
- Candidate 1 fails: (19, 47) would map to 6, but the demonstration output is 4.
- Candidate 2 checks:
  - (19, 47): 19 xor 47 = 60; 60 & 7 = 4; output 4.
  - (94, 17): 94 xor 17 = 79; 79 & 7 = 7; output 7.
  - (45, 5): 45 xor 5 = 40; 40 & 7 = 0; output 0.
  - Matches every demonstration.
- Candidate 3 fails: (94, 17) would map to 5, but the demonstration output is 7.

Apply:
- 38 xor 16 = 54.
- 54 & 7 = 6.
- Therefore (38, 16) maps to 6.

Verify:
- Independent stage check: 38 xor 16 = 54; 54 & 7 = 6.
- The boxed answer is 6.

\boxed{6}
```

### 11fe63673ade (medium)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 32 -> 0
2. 83 -> 2
3. 27 -> 2
4. 6 -> 1
5. 68 -> 0
6. 5 -> 1

Query:
94 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 3 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. mask bits mask=3 -> mask bits mask=7.
2. mask bits mask=3 -> affine a=2, b=1.
3. mask bits mask=3 -> count set bits.
4. affine a=2, b=1 -> count set bits.
5. digit sum -> count set bits.

Testing:
- Candidate 1 fails: 83 would map to 3, but the demonstration output is 2.
- Candidate 2 fails: 32 would map to 1, but the demonstration output is 0.
- Candidate 3 checks:
  - 32: 32 & 3 = 0; count set bits(0) = 0; output 0.
  - 83: 83 & 3 = 3; count set bits(3) = 2; output 2.
  - 27: 27 & 3 = 3; count set bits(3) = 2; output 2.
  - Matches every demonstration.
- Candidate 4 fails: 32 would map to 2, but the demonstration output is 0.
- Candidate 5 fails: 32 would map to 2, but the demonstration output is 0.

Apply:
- 94 & 3 = 2.
- count set bits(2) = 1.
- Therefore 94 maps to 1.

Verify:
- Independent stage check: 94 & 3 = 2; count set bits(2) = 1.
- The boxed answer is 1.

\boxed{1}
```

### 289b0ae84979 (medium)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 70 -> 56
2. 15 -> 2608
3. 74 -> 2216
4. 76 -> 4496
5. 63 -> 1303

Query:
40 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 5 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. reverse digits -> square offset b=7.
2. affine a=2, b=1 -> square offset b=7.

Testing:
- Candidate 1 checks:
  - 70: reverse digits(70) = 7; 7^2 + 7 = 56; output 56.
  - 15: reverse digits(15) = 51; 51^2 + 7 = 2608; output 2608.
  - 74: reverse digits(74) = 47; 47^2 + 7 = 2216; output 2216.
  - Matches every demonstration.
- Candidate 2 fails: 70 would map to 19888, but the demonstration output is 56.

Apply:
- reverse digits(40) = 4.
- 4^2 + 7 = 23.
- Therefore 40 maps to 23.

Verify:
- Independent stage check: reverse digits(40) = 4; 4^2 + 7 = 23.
- The boxed answer is 23.

\boxed{23}
```

## conditional

### 7ebc8a99e44c (medium)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 21 -> 3
2. -38 -> 24
3. 50 -> 5
4. -45 -> 20

Query:
-36 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 4 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. if a and b have the same digit length then digit sum; otherwise digit product.
2. if x has at least 2 digits then digit sum; otherwise digit product.
3. if x is odd then digit sum; otherwise digit product.
4. if x is nonnegative then digit sum; otherwise digit product.
5. if x is nonnegative then digit product; otherwise digit sum.

Testing:
- Candidate 1 fails: 21 would map to <invalid>, but the demonstration output is 3.
- Candidate 2 fails: -38 would map to 11, but the demonstration output is 24.
- Candidate 3 fails: 50 would map to 0, but the demonstration output is 5.
- Candidate 4 checks:
  - 21: 21: x is nonnegative is True; use digit sum; digit sum(21) = 3; output 3.
  - -38: -38: x is nonnegative is False; use digit product; digit product(-38) = 24; output 24.
  - 50: 50: x is nonnegative is True; use digit sum; digit sum(50) = 5; output 5.
  - Matches every demonstration.
- Candidate 5 fails: 21 would map to 2, but the demonstration output is 3.

Apply:
- -36: x is nonnegative is False; use digit product.
- digit product(-36) = 18.
- Therefore -36 maps to 18.

Verify:
- Independent stage check: -36: x is nonnegative is False; use digit product; digit product(-36) = 18.
- The boxed answer is 18.

\boxed{18}
```

### 76886af594af (medium)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 44 -> 88
2. 5 -> 10
3. -29 -> -15
4. -20 -> -10

Query:
-42 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 4 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. if x is nonnegative then left shift shift=1; otherwise right shift shift=1.
2. if a is greater than b then left shift shift=1; otherwise right shift shift=1.

Testing:
- Candidate 1 checks:
  - 44: 44: x is nonnegative is True; use left shift shift=1; 44 << 1 = 88; output 88.
  - 5: 5: x is nonnegative is True; use left shift shift=1; 5 << 1 = 10; output 10.
  - -29: -29: x is nonnegative is False; use right shift shift=1; -29 >> 1 = -15; output -15.
  - Matches every demonstration.
- Candidate 2 fails: 44 would map to <invalid>, but the demonstration output is 88.

Apply:
- -42: x is nonnegative is False; use right shift shift=1.
- -42 >> 1 = -21.
- Therefore -42 maps to -21.

Verify:
- Independent stage check: -42: x is nonnegative is False; use right shift shift=1; -42 >> 1 = -21.
- The boxed answer is -21.

\boxed{-21}
```

### 119749b28208 (hard)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 56 -> 8
2. 99 -> 18
3. -6 -> 12
4. 74 -> 17
5. -36 -> 21
6. -13 -> 10

Query:
-17 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 6 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. if x is nonnegative then left shift shift=2; otherwise square offset b=3 -> swap digits.
2. if x is nonnegative then square offset b=3; otherwise left shift shift=2 -> digit sum.
3. if x is nonnegative then left shift shift=2; otherwise square offset b=3 -> affine a=2, b=1.
4. if x has at least 2 digits then left shift shift=2; otherwise square offset b=3 -> digit sum.
5. if x is nonnegative then left shift shift=2; otherwise square offset b=3 -> digit sum.

Testing:
- Candidate 1 fails: 56 would map to 422, but the demonstration output is 8.
- Candidate 2 fails: 56 would map to 16, but the demonstration output is 8.
- Candidate 3 fails: 56 would map to 449, but the demonstration output is 8.
- Candidate 4 fails: -36 would map to 9, but the demonstration output is 21.
- Candidate 5 checks:
  - 56: 56 << 2 = 224; digit sum(224) = 8; output 8.
  - 99: 99 << 2 = 396; digit sum(396) = 18; output 18.
  - -6: -6^2 + 3 = 39; digit sum(39) = 12; output 12.
  - Matches every demonstration.

Apply:
- -17: x is nonnegative is False; use square offset b=3.
- -17^2 + 3 = 292.
- digit sum(292) = 13.
- Therefore -17 maps to 13.

Verify:
- Independent stage check: -17^2 + 3 = 292; digit sum(292) = 13.
- The boxed answer is 13.

\boxed{13}
```

## digit_wise

### a6d16f4ac589 (easy)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 4828 -> 8284
2. 2731 -> 1372
3. 1998 -> 8991
4. 9059 -> 9509
5. 7074 -> 4707
6. 6980 -> 896
7. 3145 -> 5413

Query:
8092 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 7 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. reverse digits.
2. swap digits.

Testing:
- Candidate 1 checks:
  - 4828: reverse digits(4828) = 8284; output 8284.
  - 2731: reverse digits(2731) = 1372; output 1372.
  - 1998: reverse digits(1998) = 8991; output 8991.
  - Matches every demonstration.
- Candidate 2 fails: 4828 would map to 8824, but the demonstration output is 8284.

Apply:
- reverse digits(8092) = 2908.
- Therefore 8092 maps to 2908.

Verify:
- Independent stage check: reverse digits(8092) = 2908.
- The boxed answer is 2908.

\boxed{2908}
```

### cc03734aac1d (easy)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 9791 -> 26
2. 7604 -> 17
3. 7594 -> 25
4. 2318 -> 14
5. 9031 -> 13

Query:
8363 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 5 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. count set bits width=8.
2. swap digits.
3. digit sum.

Testing:
- Candidate 1 fails: 9791 would map to 6, but the demonstration output is 26.
- Candidate 2 fails: 9791 would map to 1799, but the demonstration output is 26.
- Candidate 3 checks:
  - 9791: digit sum(9791) = 26; output 26.
  - 7604: digit sum(7604) = 17; output 17.
  - 7594: digit sum(7594) = 25; output 25.
  - Matches every demonstration.

Apply:
- digit sum(8363) = 20.
- Therefore 8363 maps to 20.

Verify:
- Independent stage check: digit sum(8363) = 20.
- The boxed answer is 20.

\boxed{20}
```

### dc7c9cedd8ef (easy)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.

Demonstrations:
1. 9249 -> 648
2. 6287 -> 672
3. 7658 -> 1680
4. 6698 -> 2592
5. 7112 -> 14

Query:
6442 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 5 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. reverse digits.
2. digit sum.
3. digit product.
4. mask bits mask=7.

Testing:
- Candidate 1 fails: 9249 would map to 9429, but the demonstration output is 648.
- Candidate 2 fails: 9249 would map to 24, but the demonstration output is 648.
- Candidate 3 checks:
  - 9249: digit product(9249) = 648; output 648.
  - 6287: digit product(6287) = 672; output 672.
  - 7658: digit product(7658) = 1680; output 1680.
  - Matches every demonstration.
- Candidate 4 fails: 9249 would map to 1, but the demonstration output is 648.

Apply:
- digit product(6442) = 192.
- Therefore 6442 maps to 192.

Verify:
- Independent stage check: digit product(6442) = 192.
- The boxed answer is 192.

\boxed{192}
```

## symbolic_mapping

### fd8d11a29708 (easy)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.
Opaque symbols may stand for operations; infer their meaning from the examples.

Demonstrations:
1. 76 $ 28 -> 104
2. 34 $ 15 -> 49
3. 44 $ 3 -> 47
4. 64 $ 19 -> 83
5. 27 $ 8 -> 35
6. 21 $ 38 -> 59
7. 57 $ 32 -> 89

Query:
15 $ 14 -> ?
```

Completion:

```text
Observations:
- Outputs vary across 7 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. mod.
2. or.
3. xor.
4. add.
5. multiply.

Testing:
- Candidate 1 fails: (76, 28) would map to 20, but the demonstration output is 104.
- Candidate 2 fails: (76, 28) would map to 92, but the demonstration output is 104.
- Candidate 3 fails: (76, 28) would map to 80, but the demonstration output is 104.
- Candidate 4 checks:
  - (76, 28): 76 + 28 = 104; output 104.
  - (34, 15): 34 + 15 = 49; output 49.
  - (44, 3): 44 + 3 = 47; output 47.
  - Matches every demonstration.
- Candidate 5 fails: (76, 28) would map to 2128, but the demonstration output is 104.

Apply:
- 15 + 14 = 29.
- Therefore 15 $ 14 maps to 29.

Verify:
- Independent stage check: 15 + 14 = 29.
- The boxed answer is 29.

\boxed{29}
```

### ccd779f6da67 (hard)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.
Opaque symbols may stand for operations; infer their meaning from the examples.

Demonstrations:
1. 57 # @ -> 6
2. 2 # @ -> 3
3. 75 # @ -> 0
4. 61 # @ -> 2

Query:
38 # @ -> ?
```

Completion:

```text
Observations:
- Outputs vary across 4 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. affine a=5, b=9 -> mask bits mask=7.
2. affine a=5, b=9 -> mask bits mask=4.
3. affine a=5, b=9 -> count set bits width=8.
4. digit product -> mask bits mask=7.
5. affine a=5, b=9 -> digit product.

Testing:
- Candidate 1 checks:
  - 57: 5*57 + 9 = 294; 294 & 7 = 6; output 6.
  - 2: 5*2 + 9 = 19; 19 & 7 = 3; output 3.
  - 75: 5*75 + 9 = 384; 384 & 7 = 0; output 0.
  - Matches every demonstration.
- Candidate 2 fails: 57 would map to 4, but the demonstration output is 6.
- Candidate 3 fails: 57 would map to 3, but the demonstration output is 6.
- Candidate 4 fails: 57 would map to 3, but the demonstration output is 6.
- Candidate 5 fails: 57 would map to 72, but the demonstration output is 6.

Apply:
- 5*38 + 9 = 199.
- 199 & 7 = 7.
- Therefore 38 # @ maps to 7.

Verify:
- Independent stage check: 5*38 + 9 = 199; 199 & 7 = 7.
- The boxed answer is 7.

\boxed{7}
```

### b1dcef849737 (hard)

Prompt:

```text
Infer the hidden deterministic rule from the demonstrations.
Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.
Opaque symbols may stand for operations; infer their meaning from the examples.

Demonstrations:
1. 76 & ? -> 1
2. 35 & ? -> 0
3. 70 & ? -> 3
4. 5 & ? -> 1
5. 6 & ? -> 2
6. 97 & ? -> 0

Query:
74 & ? -> ?
```

Completion:

```text
Observations:
- Outputs vary across 4 values, so a constant shortcut is not enough.
- A rule must match every demonstration before it is used on the query.

Candidate rules:
1. digit sum -> mask bits mask=3.
2. digit product -> mask bits mask=3.

Testing:
- Candidate 1 checks:
  - 76: digit sum(76) = 13; 13 & 3 = 1; output 1.
  - 35: digit sum(35) = 8; 8 & 3 = 0; output 0.
  - 70: digit sum(70) = 7; 7 & 3 = 3; output 3.
  - Matches every demonstration.
- Candidate 2 fails: 76 would map to 2, but the demonstration output is 1.

Apply:
- digit sum(74) = 11.
- 11 & 3 = 3.
- Therefore 74 & ? maps to 3.

Verify:
- Independent stage check: digit sum(74) = 11; 11 & 3 = 3.
- The boxed answer is 3.

\boxed{3}
```
