# Reported ONNX issue triage

This inventory tracks reports by `cuiliaomei-beep` in `pytorch/pytorch` against
the standalone exporter. Validation used PyTorch 2.15.0, ONNX 1.23.2,
ONNX IR 1.1.0, ONNX Script 0.7.2 and ONNX Runtime 1.32.0. A report against a
PyTorch nightly does not necessarily reproduce here. Links identify the original
report; this document does not claim that the upstream PyTorch issue is closed.

Directed regressions live in `tests/exporter/test_reported_core_issues.py`,
`test_reported_neural_issues.py` and `test_reported_optimizer_issues.py`.
Additional fixtures live beside their operator domains in `tests/torchlib/`
(pooling, reductions, interpolation, stochastic, math, special functions, and
windows), with attention in `tests/compatibility/test_sdpa_input_ranks.py`.
Graph naming and nested control-flow cases live in the exporter function-scope
and control-flow suites. Shared execution comparisons are in
`tests/_common/export_checks.py`.
Tests check ONNX legality and eager execution, with optimization enabled and
disabled. ONNX ReferenceEvaluator covers BF16 kernels and DOUBLE Atan that the
local CPU runtime does not implement.

The FP16-logits/DOUBLE-target CE case with 2049 classes also checks reference
execution exactly. ORT retains a small intermediate FP16 LogSoftmax rounding
deviation even with runtime optimization disabled, so its comparison uses a
half-precision tolerance that still detects the original incorrect class count.

## December 11 reports

The author-filtered search includes all 19 reports created after December 3,
including closed reports. Regressions remain in their existing operator,
recurrent, attention, optimizer, naming, and verification suites.

| PyTorch issue | Standalone result |
| --- | --- |
| [208951](https://github.com/pytorch/pytorch/issues/208951), mixed integer/float power | Already correct: operator-owned promotion preserves fractional results and the promoted output dtype. |
| [208949](https://github.com/pytorch/pytorch/issues/208949), noncontiguous `as_strided` | Recover dense storage order and the visible storage offset from capture metadata before gathering. Reject input storage holes and statically known reads outside the visible tensor; ONNX inputs do not contain hidden backing storage. |
| [208609](https://github.com/pytorch/pytorch/issues/208609), negative indexing | Indexing assumes valid inputs and emits no runtime index-validation guards. Gather, index-select, scatter, index-add, and index-copy preserve valid-input results, but do not guarantee PyTorch's rejection of invalid negative or out-of-range indices; ONNX may wrap negative indices. This report's runtime error contract is not claimed fixed. Native index-fill and take retain their intentional negative-index support. |
| [208608](https://github.com/pytorch/pytorch/issues/208608), one-sided clamp infinity | Use Min/Max for one-sided bounds, avoiding Clip's omitted-bound finite dtype extrema. Cover scalar and tensor bounds, infinities, and NaNs. |
| [208568](https://github.com/pytorch/pytorch/issues/208568), trunc/fix/frac signed zero | Preserve zero and NaN inputs in trunc/fix; frac subtracts the same truncation, retaining eager's zero signs and nonfinite behavior. Reference execution checks signs because ORT can lose them in Where. |
| [208567](https://github.com/pytorch/pytorch/issues/208567), fully masked SDPA | Already correct for Boolean and additive masks: fully masked rows produce zero without changing partially masked rows. Cover native and math paths with optimization enabled and disabled. |
| [208565](https://github.com/pytorch/pytorch/issues/208565), softmax compute dtype | Cast before Softmax rather than after it. Direct native-IR fixtures verify computation dtype independently of frontend decompositions. |
| [208520](https://github.com/pytorch/pytorch/issues/208520), SDPA dropout in eval mode | Reuse the training-aware math attention helper at opset 23, including probability one. Fractional dropout is checked against reference execution and an explicit true training input. ORT 1.32's inference optimization removes even correctly specified training Dropout; no runtime-specific graph workaround is introduced. |
| [208519](https://github.com/pytorch/pytorch/issues/208519), negative integer scalar exponent | Reject negative integer scalar exponents on integer bases with an actionable translation error. This does not claim portable runtime assertions for arbitrary tensor-valued integer exponents. |
| [208516](https://github.com/pytorch/pytorch/issues/208516), probability BCE cancellation | Already correct via compensated log1p. Protect small positive probabilities, target endpoints, weights, reductions, and native opset 29. |
| [208446](https://github.com/pytorch/pytorch/issues/208446), RNN sequence unrolling | Add native Tanh/Relu RNN lowering, including directions, layers, biases, initial states, and batch-first layout. Retain the tensor decomposition for dtypes absent from the ONNX RNN schema, such as BF16, without overriding custom translations. Direct IR supports symbolic sequence lengths. Current torch.export still specializes nn.RNN's sequence axis; explicit named dynamic constraints now fail rather than silently exporting a static model. No frontend dynamic-RNN repair is claimed. |
| [208445](https://github.com/pytorch/pytorch/issues/208445), Python shape control flow | Do not automatically narrow or specialize caller-supplied named Dim contracts after a capture constraint error. Surface torch.export's diagnostic and suggested fixes; use tensor control flow or an intentionally static/hinted shape contract where appropriate. |
| [208444](https://github.com/pytorch/pytorch/issues/208444), padded ceil pooling | MaxPool is already correct. AveragePool retains a spec-valid graph and agrees with eager and reference/ORT execution on the reported 4x4 output. ONNX 1.23.2's full shape checker incorrectly counts an excluded final AveragePool window; its metadata-inference issue is not repaired by changing pooling semantics. |
| [208431](https://github.com/pytorch/pytorch/issues/208431), empty mean | Retain native ReduceMean and reference NaN evidence. ONNX does not specify empty-reduction values; ORT 1.32 returns zero. No runtime-only decomposition or cross-runtime NaN guarantee is claimed for general mean. |
| [208430](https://github.com/pytorch/pytorch/issues/208430), projected LSTM | Already rejected with an actionable suggestion to use proj_size=0, rather than emitting incompatible native LSTM dimensions. Native ONNX LSTM has no projection input. |
| [208429](https://github.com/pytorch/pytorch/issues/208429), covering accumulation | Constrain the static covering-ScatterND rewrite to reduction=none; additive/multiplicative/min/max reductions must retain the base. Cover export-time and repeated explicit optimization, permutations, and duplicate indices. |
| [208225](https://github.com/pytorch/pytorch/issues/208225), soft-margin tails (closed) | Float32/64 tails already correct via log1p. Native soft-margin also preserves input-dtype exponential overflow and output dtype lost by decomposition, including half precision; reference execution covers ORT's automatic half-Exp widening difference. Empty reduction handling is local to this loss, not a general ReduceMean rewrite. |
| [208224](https://github.com/pytorch/pytorch/issues/208224), empty input/output names (closed) | Reject empty caller-supplied graph input/output names before renaming. |
| [208223](https://github.com/pytorch/pytorch/issues/208223), verify falsely accepts NaN (closed) | Matching infinities/NaNs have zero differences; mismatched nonfinite values have infinite differences instead of NaN statistics. End-to-end verification now reports an accuracy failure for an intentionally incorrect NaN-producing translation. |

## Earlier reports

| PyTorch issue | Standalone result |
| --- | --- |
| [207669](https://github.com/pytorch/pytorch/issues/207669), conditional inside a loop | Function domain imports already agree. The native fixture exposed a separate nested-scope SSA name collision; run the existing IR name-fix pass after final renaming, including unoptimized exports. |
| [207668](https://github.com/pytorch/pytorch/issues/207668), input/parameter name collision | Already correct: input renaming disambiguates the initializer. Same-shaped input/weight numerical comparisons cover both optimization modes. |
| [207667](https://github.com/pytorch/pytorch/issues/207667), omitted reduction dimensions | Already correct for `amax`/`amin`; directed full-reduction fixtures retain this spelling. |
| [207666](https://github.com/pytorch/pytorch/issues/207666), pooling divisor override | Explicitly zero-pad complete windows, use native AveragePool, and rescale sums by the requested divisor. Cover 2D/3D, padding, ceil-mode boundary windows and dynamic spatial dimensions. |
| [207487](https://github.com/pytorch/pytorch/issues/207487), legacy empty reduction rank | Retired frontend report; native empty sum/prod have scalar outputs and execute correctly. Empty mean has the correct scalar ONNX contract and reference NaN result; ORT 1.32 instead returns zero, a separate runtime limitation. |
| [207085](https://github.com/pytorch/pytorch/issues/207085), repeated graph names | Named-input identity/no-op output fixtures already pass checker and execution. Final name normalization also protects nested graphs and caller-renamed outputs. |
| [207084](https://github.com/pytorch/pytorch/issues/207084), sampling without replacement | Weighted Gumbel TopK replaces ONNX Multinomial only when replacement is false. Complete draws are permutations; with-replacement sampling retains the native operator. |
| [207039](https://github.com/pytorch/pytorch/issues/207039), nonpositive SDPA scale | Absorb nonpositive scale into Q for native Attention and use a positive unit scale. Math SDPA retains the scale sign rather than taking the square root of a negative number. |
| [207038](https://github.com/pytorch/pytorch/issues/207038), legacy Softplus threshold | Retired frontend report; the native beta=2/threshold=1 fixture already matches eager, including the branch boundary. |
| [207037](https://github.com/pytorch/pytorch/issues/207037), legacy mixed circular padding | Retired frontend report; native crop-left/wrap-right fixture already preserves the original length and eager values. |
| [207036](https://github.com/pytorch/pytorch/issues/207036), equal-head GQA | Accept equal positive head counts as the degenerate GQA case; retain divisibility and key/value consistency checks. |
| [206989](https://github.com/pytorch/pytorch/issues/206989), explicit stable sort overload | Already registered for both stable spellings; directed numerical fixtures cover repeated floating values and both keyword values. |
| [206988](https://github.com/pytorch/pytorch/issues/206988), old-opset reductions | Reported opsets 11-17 are outside the native exporter's declared 18+ support; no legacy version-conversion fix claimed. |
| [206987](https://github.com/pytorch/pytorch/issues/206987), antialias resize scales | Preserve explicitly supplied spatial scale factors instead of reconstructing them from rounded output sizes. Retain native Resize and the antialias-specific boundary and cubic coefficients. |
| [206932](https://github.com/pytorch/pytorch/issues/206932), legacy Boolean attention mask | Retired frontend/TensorRT report. Native mask dtype behavior is covered separately; no TensorRT or CUDA parser validation is claimed. |
| [206916](https://github.com/pytorch/pytorch/issues/206916), tiny log1p/expm1 | Cancellation-safe lower-opset formulas preserve tiny inputs, signed zero, and domain boundaries. Native opset 29 operators remain preferred. Float32/64 lower-opset cases execute in ORT. |
| [206883](https://github.com/pytorch/pytorch/issues/206883), flattened unique-consecutive metadata | Integer rank-1/2/3 fixtures already preserve dtype. Remove an obsolete integer-only guard so the same adjacent-equality algorithm also supports floating values. |
| [206830](https://github.com/pytorch/pytorch/issues/206830), half output dtype | All eight reported float16 operations already retain eager dtype and execute correctly at opset 18. |
| [206829](https://github.com/pytorch/pytorch/issues/206829), Boolean extrema | Reduce integer representations, then restore Boolean results. Dimensioned min/max retain correct first-occurrence indices. |
| [206938](https://github.com/pytorch/pytorch/issues/206938), window factories | Default/periodic overloads already cover Hann, Hamming, Blackman, Bartlett and Kaiser. Add native HammingWindow-29 with configurable coefficients and precision-safe fallback for older schemas, double, half, and BF16; preserve PyTorch's 0.54/0.46 defaults. Cover zero/singleton lengths and dynamic native IR lengths. |
| [206939](https://github.com/pytorch/pytorch/issues/206939), special functions | Native arithmetic lowerings cover all 14 reported ATen/prims functions at opset 18+, including incomplete gamma and Hurwitz zeta with tensor Loop state. Directed tests cover poles, tails, broadcasting and empty inputs. DOUBLE gamma/digamma use reference execution where ORT lacks Erf/Tan kernels; nextafter zero signs are checked against reference because ORT can fold signed zero away. |
| [206940](https://github.com/pytorch/pytorch/issues/206940), Boolean operations | Boolean sort/argsort cast to INT64 for TopK and restore Boolean values. Stable ordering and non-stable permutations are covered. Boolean pow already promotes correctly; unsupported Boolean operators fail schema validation before writing a model. |
| [206882](https://github.com/pytorch/pytorch/issues/206882), non-4D SDPA | Native math lowering accepts rank-2 and higher inputs, including 3D self/cross-attention, broadcast masks, dynamic shapes, and GQA on axis -3. Rank-4 inputs retain the fused Attention path at opset 23+. Regressions are in `tests/compatibility/test_sdpa_input_ranks.py`, also run by the PyTorch compatibility matrix. |
| [206285](https://github.com/pytorch/pytorch/issues/206285), integer division | Integer `div` with floor/trunc rounding now uses integer arithmetic, including values beyond floating-point exact-integer ranges. |
| [206286](https://github.com/pytorch/pytorch/issues/206286), CE smoothing | Implemented label smoothing, weighted/ignored targets, reductions and probability targets. Keep class counts as integers until converting directly to the computation dtype. |
| [206288](https://github.com/pytorch/pytorch/issues/206288), old Softmax | Original opset 11/12 report is outside the native exporter's opset 18+ domain; no old-opset fix claimed. |
| [206401](https://github.com/pytorch/pytorch/issues/206401), RMS epsilon | Export optimization now preserves nonzero epsilon rather than matching it approximately to zero. Default epsilon also follows input dtype. |
| [206402](https://github.com/pytorch/pytorch/issues/206402), SDPA mask | Broadcast the sequence dimension required by Attention while retaining singleton batch/head dimensions. Dynamic sequence lengths are covered. |
| [206403](https://github.com/pytorch/pytorch/issues/206403), old Split | Original opset 12/13 report is outside the native opset 18+ domain; no old-opset fix claimed. |
| [206455](https://github.com/pytorch/pytorch/issues/206455), DOUBLE constants | `full`, `full_like` and `fill` now materialize constants directly in the target dtype. Scalar and linspace cases already preserve DOUBLE precision and have regressions. |
| [206456](https://github.com/pytorch/pytorch/issues/206456), Add zero | Floating Add-zero is retained because it changes negative zero. Exact integer identity rewrites remain available. |
| [206457](https://github.com/pytorch/pytorch/issues/206457), signbit | Exact floating signbit uses BitCast at opset 26+. Older opsets reject clearly rather than returning incorrect negative-zero/negative-NaN results. |
| [206459](https://github.com/pytorch/pytorch/issues/206459), log_ndtr | Confirmed, remains open: float32 inputs -8/-10 produce negative infinity, and -20 produces NaN instead of a finite log probability. A stable tail approximation is still needed. |
| [206460](https://github.com/pytorch/pytorch/issues/206460), BCE logits | Stable native lowering avoids saturated Sigmoid and infinite finite-input losses, preserving mixed-dtype rounding stages. Very small tail losses can still round to zero; avoid a larger compensation graph on the default path. |
| [206462](https://github.com/pytorch/pytorch/issues/206462), mixed stack | Already promotes input dtypes correctly; regression added. |
| [206472](https://github.com/pytorch/pytorch/issues/206472), integer Conv | Already rejected during translation when the target schema does not permit the dtype; regression prevents invalid model emission. |
| [206486](https://github.com/pytorch/pytorch/issues/206486), 8-bit MatMul | Already rejected for invalid schema types; valid int32 MatMul remains supported. |
| [206539](https://github.com/pytorch/pytorch/issues/206539), erfc | Stable erfc/erfcx tail formulas avoid subtracting Erf from one. Half, float, and double reference regressions retain nonzero tails; finite float32 cases execute in ORT. PyTorch CPU has no half erfcx kernel, so that comparison remains unavailable. |
| [206626](https://github.com/pytorch/pytorch/issues/206626), atan2 | Explicit IEEE special-value handling preserves NaNs, signed zeros, and infinite quadrants. Reference execution checks signs without weakening the oracle; finite float32 cases execute in ORT. ORT Where loses zero signs and CPU lacks double Atan. |
| [206627](https://github.com/pytorch/pytorch/issues/206627), BatchNorm training | Training behavior already correct; directed regressions added. |
| [206790](https://github.com/pytorch/pytorch/issues/206790), squeeze | Known non-unit axes return Identity; symbolic dimensions use a runtime condition. |
| [206791](https://github.com/pytorch/pytorch/issues/206791), BF16 pool | Already rejected for target schemas lacking BF16; regression prevents invalid models. |
| [206813](https://github.com/pytorch/pytorch/issues/206813), einsum ellipsis | Insert singleton dimensions for operands with different ellipsis widths. Cross-review also fixed single-operand BOOL reductions to return INT64 while retaining BOOL for diagonal/permutation operations. |
| [206814](https://github.com/pytorch/pytorch/issues/206814), circular pad | Opset 18 uses modular Gather instead of invalid Pad wrap. Negative padding and empty cropped dimensions are covered. |
| [206815](https://github.com/pytorch/pytorch/issues/206815), unary dtypes | Integer rounding avoids lossy casts; unsigned Neg wraps; unsigned Relu is Identity. BF16 unary lowering consults the target IR schema and computes in float32 when needed. |

## Optimization scope

The export pipeline replaces ONNX Script's approximate arithmetic identity
matching with exact, dtype-aware rules. It reuses the other upstream rules
without changing their process-global configuration. This also preserves scales
such as DOUBLE `1.0000000001`.

`torch_onnx.ONNXProgram` subclasses the PyTorch class and overrides `optimize()`
to use the same standalone optimization pipeline as
`torch_onnx.export(..., optimize=True)`. Existing inference sessions are released
before optimization so subsequent execution uses the updated model. Other
PyTorch program methods are inherited without modifying the upstream class.

## Fuzzing and remaining work

[The differential harness](fuzzing.md) adds bounded, deterministic graph
composition checks and complete replay artifacts. Its initial domain targets
the dtype, scalar precision and signed-zero issues above. It now also includes
constrained CE/BCE/SDPA templates, additional dynamic input instances, multiple
opsets and final-output-only graphs. Stateful training and special-function
tail approximations still require directed tests or additional generators.

The expanded cases found another pinned-PyTorch issue: retracing dynamic
unreduced CE can corrupt metadata and rewrite a following flatten to a scalar
view. An independent strict expected failure records the raw PyTorch problem;
long campaigns still report it normally and retain the complete replay.

The independent ORT Where signed-zero observation is documented separately in
the fuzzing guide. Runtime discrepancies remain failures in differential runs;
reference evaluation supplies attribution rather than silently accepting them.

The compact floating `trunc` lowering also retains known negative-zero and
negative-NaN sign limitations, recorded as strict expected failures. Integer
`trunc` still uses Identity to preserve integer precision and avoid unnecessary
work. Special-value fixes must account for execution cost before expanding the
default floating-point graph.

## Special-function numerical scope

The new lowerings use PyTorch/Cephes/Boost-derived approximations, with source
attribution and distributed license notices. They introduce no SciPy dependency.
Incomplete gamma uses series/continued fractions capped at 2000 iterations and
an asymptotic expansion for large shape parameters near the transition. Hurwitz
zeta sums to convergence before its Euler–Maclaurin tail. These algorithms have
input-dependent execution cost; they are newly supported operators, not a claim
of faster execution than eager PyTorch. Large gamma tail fixtures use independent
80-digit quadrature because the eager implementation loses accuracy there.

Window length capture remains subject to PyTorch's integer factory schemas;
dynamic native-IR tests do not imply that capture preserves arbitrary symbolic
window lengths. Existing standard Hann/Blackman nodes remain in use when their
schemas support the dtype. No runtime-only semantic workaround is added.
