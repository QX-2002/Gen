# dna_mvp

Independent, torch-free MVP DNA coding primitives. The protocol uses deterministic
largest-remainder integer frequency quantization (`TOTAL_FREQUENCY = 2**16`),
base-4 fixed 2-bit helpers, uniform and order-k Markov predictors, and an exact
integer source-lattice arithmetic body. `DNAEncoder` prepends a fixed-2bit DNA
packet header carrying source bit length and body length; `DNADecoder` rejects
truncation, trailing symbols, illegal bases, unsupported versions, and constraint
dead ends. Hard constraints apply to the range body, not the outer header.

The package is importable either as `dna_mvp` from the repository root or from
`src` directly. It does not import or modify `dna_image`.
