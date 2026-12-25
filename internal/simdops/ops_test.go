// SPDX-FileCopyrightText: 2025 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

package simdops

import (
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/tphakala/simd/cpu"
)

func TestSIMDInfo(t *testing.T) {
	sse2 := cpu.Features{SSE2: true}
	avx := cpu.Features{SSE2: true, AVX: true}
	avx512FWithoutVL := cpu.Features{SSE2: true, AVX: true, FMA: true, AVX512F: true}
	avx512 := cpu.Features{SSE2: true, AVX: true, FMA: true, AVX512F: true, AVX512VL: true}

	cases := []struct {
		name  string
		arch  string
		x86   cpu.Features
		arm64 cpu.Features
		want  string
	}{
		{"amd64 scalar", "amd64", cpu.Features{}, cpu.Features{}, ""},
		{"amd64 sse2", "amd64", sse2, cpu.Features{}, "AMD64 SSE2"},
		{"amd64 avx without fma", "amd64", avx, cpu.Features{}, "AMD64 AVX"},
		{"amd64 avx+fma", "amd64", cpu.Features{SSE2: true, AVX: true, FMA: true}, cpu.Features{}, "AMD64 AVX+FMA"},
		{"amd64 avx-512", "amd64", avx512, cpu.Features{}, "AMD64 AVX-512"},
		{"amd64 avx-512f without vl uses avx+fma", "amd64", avx512FWithoutVL, cpu.Features{}, "AMD64 AVX+FMA"},
		{"arm64 generic", "arm64", cpu.Features{}, cpu.Features{}, ""},
		{"arm64 neon", "arm64", cpu.Features{}, cpu.Features{NEON: true}, "ARM64 NEON"},
		{"arm64 neon+fp16", "arm64", cpu.Features{}, cpu.Features{NEON: true, FP16: true}, "ARM64 NEON+FP16"},
		// ARMv6 integer kernels (cpu.ARM.ARMv6) are not consulted: the float
		// operations are pure Go on 32-bit ARM even where simd reports them.
		{"arm has no float kernels", "arm", cpu.Features{ARMv6: true}, cpu.Features{NEON: true}, ""},
		{"386 generic", "386", sse2, cpu.Features{}, ""},
		{"riscv64 generic", "riscv64", cpu.Features{}, cpu.Features{}, ""},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, simdInfo(tc.arch, tc.x86, tc.arm64))
		})
	}
}

func TestSIMDInfoMatchesRuntimeKernels(t *testing.T) {
	info := SIMDInfo()
	switch runtime.GOARCH {
	case "amd64":
		active := (cpu.X86.AVX512F && cpu.X86.AVX512VL) || cpu.X86.AVX || cpu.X86.SSE2
		assert.Equal(t, active, info != "")
	case "arm64":
		assert.Equal(t, cpu.ARM64.NEON, info != "")
	default:
		assert.Empty(t, info)
	}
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
