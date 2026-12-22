# How the receiver finds the grid

[Project overview](../README.md) · [Experiment guide](../benchmarks/README.md)

I wanted to answer two different questions. Does JPEG preserve enough evidence for each bit? If it does, can the receiver still tell which bit each observation belongs to?

## A pair of coefficients carries one vote

I split a grayscale image into complete 8 × 8 blocks and compute an orthonormal DCT. For a block with coefficients $a = T_{2,3}$ and $b = T_{3,2}$, the vote comes from their difference $d = a-b$. Both frequencies have the same radial distance from DC. I chose this pair after comparing low, middle and high frequency bands on the 24 hosts.

The key gives each block a coded slot $j$ and a polarity $s$ in $\{-1,+1\}$. For coded bit $c_j$, the desired sign is $t=s(2c_j-1)$. At the initial embedding step I require $t(a'-b')\geq\tau$. The smallest symmetric change that reaches the bound is

$$
\delta=\frac{\max(0,\tau-td)}{2},\qquad
a'=a+t\delta,\qquad b'=b-t\delta.
$$

If the original signed gap is large enough, the update is zero. Otherwise the gap moves by twice the update. The two coefficient changes contribute $2\delta^2$ of squared error before clipping and rounding. I use $\tau=4/255$ with pixels normalized to $[0,1]$.

[Block transforms](../watermarking/transforms.py) · [Embedding and layout](../watermarking/watermark.py) · [Measured band shares](../benchmarks/data/transform_bands.csv)

## JPEG changes the decision

The two carriers are quantized separately. Moving them both by the same amount leaves the floating-point gap unchanged, but changes where each falls relative to a quantization boundary. I search for a shared offset using the quality-75 luminance steps, 12 and 11 in 8-bit DCT units.

Some images needed large updates. If the marked image exceeds an RMS error of 2.55 gray levels, I shrink the updates by slot with a pair budget of 2.30. I then restore the original updates for slots misread in trial encodes at qualities 34, 35 or 36 and recompute the offset.

The receiver also has a specialized scoring rule for a detected JPEG 35 quantization grid. It checks the raw aligned pixels before choosing the scoring rule. This matters when interpreting the quality sweep. JPEG 35 sometimes performed better than JPEG 40 because the receiver was tuned to that particular table.

[Channel models](../watermarking/attacks.py) · [Receiver implementations](../watermarking/channels.py) · [Sensitivity data](../benchmarks/data/design_sensitivity.csv)

## A crop can preserve all the bits and still change their labels

With a 256-bit repetition code and a 16 × 16 block tile, every position in a tile has its own slot. A shift by a full block can permute the slots. A score that only adds up vote magnitudes cannot tell all these permutations apart.

The final tile uses 32 × 32 blocks. The 256 information bits become 64 Hamming (7, 4) words, or 448 coded slots. Each slot occurs two or three times per tile. Those repetitions make the agreement between votes informative.

For a candidate origin $h$, let $d_i(h)$ be the carrier gap in block $i$, $s_i(h)$ its keyed polarity and $j_i(h)$ the slot. I score a central 32 × 32 patch of blocks using

$$
Q(h) = \frac{\sum_j \left|\sum_{i:\,j_i(h)=j} s_i(h)d_i(h)\right|}{\sum_i |d_i(h)|}.
$$

The numerator rewards votes that agree within the same slot. The absolute value lets each slot choose either sign, so the receiver can estimate the origin without knowing the message. For a nearly flat patch I set the score to zero. I test 100 candidates and reuse the projections for the 64 possible within-block alignments. A tie goes to the first candidate in row-major order.

After alignment, I trim incomplete leading blocks and combine evidence over the entire remaining crop. For each group of seven scores, the soft decoder picks the best match among all 16 valid Hamming codewords.

[Registration search](../watermarking/registration.py) · [Full offset map](offsets.svg) · [Matched results](../benchmarks/data/registration_summary.csv)

## Where it breaks

I tested three pure-crop origins just outside the search window. With the first key, none of the 18 messages was recovered at any of them. The search cannot select a location it never considers.

| Crop origin (top, left) | Exact origins | Exact messages | Registered bit error rate |
|---|---:|---:|---:|
| (8, 8) | 18 / 18 | 18 / 18 | 0.000% |
| (0, 10) | 0 / 18 | 0 / 18 | 58.529% |
| (10, 0) | 0 / 18 | 0 / 18 | 67.405% |
| (10, 10) | 0 / 18 | 0 / 18 | 42.079% |

All benchmarks use a deterministic research layout. Someone who knows that layout can reproduce it. The experiment measures robustness to specific image edits and makes no claim of resistance to deliberate removal or forgery.
