// SPDX-FileCopyrightText: 2025 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

package simdops

import (
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/tphakala/simd/cpu"
)

func TestSIMDInfo(t *testing.T) {
	cases := []struct {
		name       string
		x86, arm64 cpu.Features
		want       string
	}{
		{name: "no features", want: ""},
		{name: "sse2", x86: cpu.Features{SSE2: true}, want: "AMD64 SSE2"},
		{name: "avx without fma", x86: cpu.Features{SSE2: true, AVX: true}, want: "AMD64 SSE2"},
		{name: "avx+fma", x86: cpu.Features{SSE2: true, AVX: true, FMA: true}, want: "AMD64 AVX+FMA"},
		{name: "avx-512f without vl", x86: cpu.Features{SSE2: true, AVX: true, FMA: true, AVX512F: true}, want: "AMD64 AVX+FMA"},
		{name: "avx-512", x86: cpu.Features{SSE2: true, AVX: true, FMA: true, AVX512F: true, AVX512VL: true}, want: "AMD64 AVX-512"},
		{name: "neon", arm64: cpu.Features{NEON: true}, want: "ARM64 NEON"},
		{name: "neon+fp16", arm64: cpu.Features{NEON: true, FP16: true}, want: "ARM64 NEON"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, simdInfo(tc.x86, tc.arm64))
		})
	}
}

func TestSIMDInfoUsesHostFeatures(t *testing.T) {
	assert.Equal(t, simdInfo(cpu.X86, cpu.ARM64), SIMDInfo())
}

func TestOpsFor(t *testing.T) {
	ops32 := For[float32]()
	assert.NotNil(t, ops32)
	assert.Same(t, Float32Ops(), ops32)

	ops64 := For[float64]()
	assert.NotNil(t, ops64)
	assert.Same(t, Float64Ops(), ops64)

	testOps(t, ops32)
	testOps(t, ops64)
}

func testOps[F Float](t *testing.T, ops *Ops[F]) {
	t.Helper()
	// DotProductUnsafe
	a := []F{1, 2, 3}
	b := []F{4, 5, 6}
	dp := ops.DotProductUnsafe(a, b)
	assert.InDelta(t, float64(1*4+2*5+3*6), float64(dp), 1e-5)

	// ConvolveValid
	// signal: [1, 2, 3, 4], kernel: [1, 0.5]
	sig := []F{1, 2, 3, 4}
	kern := []F{1, 0.5}
	dst := make([]F, 3)
	ops.ConvolveValid(dst, sig, kern)
	assert.InDeltaSlice(t, []float64{2, 3.5, 5}, toFloat64Slice(dst), 1e-5)

	// ConvolveValidMulti
	dsts := [][]F{make([]F, 3), make([]F, 3)}
	kernels := [][]F{{1, 0.5}, {0, 2}}
	ops.ConvolveValidMulti(dsts, sig, kernels)
	assert.InDeltaSlice(t, []float64{2, 3.5, 5}, toFloat64Slice(dsts[0]), 1e-5)
	assert.InDeltaSlice(t, []float64{4, 6, 8}, toFloat64Slice(dsts[1]), 1e-5)

	// Interleave2
	dstInter := make([]F, 6)
	ops.Interleave2(dstInter, a, b)
	assert.InDeltaSlice(t, []float64{1, 4, 2, 5, 3, 6}, toFloat64Slice(dstInter), 1e-5)

	// Sum
	s := ops.Sum(a)
	assert.InDelta(t, float64(6), float64(s), 1e-5)

	// Scale
	dstScale := make([]F, 3)
	ops.Scale(dstScale, a, 2)
	assert.InDeltaSlice(t, []float64{2, 4, 6}, toFloat64Slice(dstScale), 1e-5)

	// CubicInterpDot
	hist := []F{0.5, 0.5}
	ca := []F{1, 2}
	cb := []F{3, 4}
	cc := []F{5, 6}
	cd := []F{7, 8}
	cid := ops.CubicInterpDot(hist, ca, cb, cc, cd, 0.5)
	assert.InDelta(t, 5.5625, float64(cid), 1e-5)
}

func toFloat64Slice[F Float](s []F) []float64 {
	r := make([]float64, len(s))
	for i, v := range s {
		r[i] = float64(v)
	}
	return r
}

func TestOpsKernels_MatchScalarReference(t *testing.T) {
	t.Run("float32", func(t *testing.T) {
		checkFIRKernelsAgainstScalar(t, Float32Ops(), 2e-5)
	})
	t.Run("float64", func(t *testing.T) {
		checkFIRKernelsAgainstScalar(t, Float64Ops(), 2e-12)
	})
}

func checkFIRKernelsAgainstScalar[F Float](t *testing.T, ops *Ops[F], tolerance float64) {
	t.Helper()
	lengths := []int{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33}

	for _, n := range lengths {
		t.Run(fmt.Sprintf("dot/%d", n), func(t *testing.T) {
			a := scalarInput[F](n, 1)
			b := scalarInput[F](n, 2)
			assertKernelClose(t, "dot product", float64(ops.DotProductUnsafe(a, b)), scalarDot(a, b), tolerance)
		})
	}

	for _, taps := range lengths {
		for _, outputs := range lengths {
			name := fmt.Sprintf("fir/taps-%d/outputs-%d", taps, outputs)
			t.Run(name, func(t *testing.T) {
				signal := scalarInput[F](taps+outputs-1, taps+outputs)
				kernelA := scalarInput[F](taps, 3)
				kernelB := scalarInput[F](taps, 7)

				dst := make([]F, outputs)
				ops.ConvolveValid(dst, signal, kernelA)
				for i, got := range dst {
					want := scalarDot(signal[i:i+taps], kernelA)
					assertKernelClose(t, fmt.Sprintf("ConvolveValid output %d", i), float64(got), want, tolerance)
				}

				multi := [][]F{make([]F, outputs), make([]F, outputs)}
				ops.ConvolveValidMulti(multi, signal, [][]F{kernelA, kernelB})
				for i := 0; i < outputs; i++ {
					assertKernelClose(t, fmt.Sprintf("ConvolveValidMulti kernel A output %d", i),
						float64(multi[0][i]), scalarDot(signal[i:i+taps], kernelA), tolerance)
					assertKernelClose(t, fmt.Sprintf("ConvolveValidMulti kernel B output %d", i),
						float64(multi[1][i]), scalarDot(signal[i:i+taps], kernelB), tolerance)
				}
			})
		}
	}
}

func scalarDot[F Float](a, b []F) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i]) * float64(b[i])
	}
	return sum
}

func scalarInput[F Float](n, salt int) []F {
	out := make([]F, n)
	for i := range out {
		out[i] = F(float64((i*17+salt*11)%29-14) / 16)
	}
	return out
}

func assertKernelClose(t *testing.T, label string, got, want, tolerance float64) {
	t.Helper()
	limit := tolerance * math.Max(1, math.Abs(want))
	if math.IsNaN(got) || math.Abs(got-want) > limit {
		t.Errorf("%s = %.9g, scalar loop %.9g, tolerance %.3g", label, got, want, limit)
	}
}
