// SPDX-FileCopyrightText: 2025 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

// Package simdops provides generic SIMD operations for float32 and float64 types.
// This enables a single codebase to support both precision levels without duplication.
//
// With Profile-Guided Optimization (Go 1.22+), function pointer calls in hot paths
// can be devirtualized and inlined, achieving near-zero overhead.
package simdops

import (
	"github.com/tphakala/simd/cpu"
	"github.com/tphakala/simd/f32"
	"github.com/tphakala/simd/f64"
)

// Float is the type constraint for supported floating-point types.
type Float interface {
	float32 | float64
}

// Ops provides SIMD-accelerated operations for type F.
// Function pointers allow type-safe generic code while delegating
// to optimized type-specific implementations.
//
// With PGO, these indirect calls can be devirtualized in hot paths.
type Ops[F Float] struct {
	// DotProductUnsafe computes the dot product without bounds checking.
	// Use only when slices are guaranteed to have equal length.
	DotProductUnsafe func(a, b []F) F

	// ConvolveValid computes valid convolution of signal with kernel.
	ConvolveValid func(dst, signal, kernel []F)

	// ConvolveValidMulti computes valid convolution for multiple kernels.
	ConvolveValidMulti func(dsts [][]F, signal []F, kernels [][]F)

	// Interleave2 interleaves two slices: dst[0]=a[0], dst[1]=b[0], dst[2]=a[1], ...
	Interleave2 func(dst, a, b []F)

	// Sum returns the sum of all elements.
	Sum func(a []F) F

	// Scale multiplies each element by scalar s: dst[i] = a[i] * s
	Scale func(dst, a []F, s F)

	// CubicInterpDot computes the fused cubic interpolation dot product:
	//   Σ hist[i] * (a[i] + x*(b[i] + x*(c[i] + x*d[i])))
	// Used for polyphase resampling with cubic coefficient interpolation.
	CubicInterpDot func(hist, a, b, c, d []F, x F) F

	// ResampleCubic runs a whole block of polyphase cubic resampling in one call:
	// the fused, block form of a per-output CubicInterpDot loop. For each output it
	// steps a fixed-point phase accumulator (at, step) to select the input window
	// and per-phase coefficient banks a, b, c, d, evaluates the cubic-interpolated
	// dot, and advances. It returns the number of outputs written and the
	// accumulator after them (atOut == at + n*step), and is bit-identical to the
	// per-output CubicInterpDot form on every CPU.
	ResampleCubic func(out, hist []F, a, b, c, d [][]F, at, step int64, numPhases, tapsPerPhase, fracBits int) (int, int64)
}

// Pre-instantiated operations for each float type.
// These are package-level variables to avoid repeated allocation.
var (
	ops32 = Ops[float32]{
		DotProductUnsafe:   f32.DotProductUnsafe,
		ConvolveValid:      f32.ConvolveValid,
		ConvolveValidMulti: f32.ConvolveValidMulti,
		Interleave2:        f32.Interleave2,
		Sum:                f32.Sum,
		Scale:              f32.Scale,
		CubicInterpDot:     f32.CubicInterpDot,
		ResampleCubic:      ResampleCubic32,
	}
	ops64 = Ops[float64]{
		DotProductUnsafe:   f64.DotProductUnsafe,
		ConvolveValid:      f64.ConvolveValid,
		ConvolveValidMulti: f64.ConvolveValidMulti,
		Interleave2:        f64.Interleave2,
		Sum:                f64.Sum,
		Scale:              f64.Scale,
		CubicInterpDot:     f64.CubicInterpDot,
		ResampleCubic:      ResampleCubic64,
	}
)

// For returns the Ops instance for type F.
// The type switch happens at instantiation time, not in hot paths.
//
// The Float constraint guarantees F is float32 or float64, so the type
// assertions below cannot fail. A non-comma-ok assertion is used so there is
// no unreachable error branch; an impossible mismatch would panic anyway.
func For[F Float]() *Ops[F] {
	var zero F
	switch any(zero).(type) {
	case float32:
		return any(&ops32).(*Ops[F]) //nolint:forcetypeassert // Float constraint guarantees F is float32 here
	default:
		return any(&ops64).(*Ops[F]) //nolint:forcetypeassert // Float constraint guarantees F is float64 here
	}
}

// Kernel tiers SIMDInfo reports.
const (
	TierAVX512 = "AMD64 AVX-512"
	TierAVXFMA = "AMD64 AVX+FMA"
	TierSSE2   = "AMD64 SSE2"
	TierNEON   = "ARM64 NEON"
)

// SIMDInfo names the SIMD tier of the float32 and float64 dot product and
// convolution kernels, or returns "" when they run in pure Go. simd's cpu.Info
// does not fit here: it also reports features these kernels never use (the ARMv6
// integer kernels on linux/arm, FP16 on arm64) and describes scalar hosts in
// words.
func SIMDInfo() string {
	return simdInfo(cpu.X86, cpu.ARM64)
}

// simdInfo maps detected features to that tier. simd fills x86 only on amd64 and
// arm64 only on arm64, so the features alone identify the architecture. simd does
// not export the tier it selected, so this copies the dispatch conditions of f32
// and f64; check it against them when simd is bumped. AVX without FMA is SSE2
// here because both packages run their SSE2 dot product on such hosts.
func simdInfo(x86, arm64 cpu.Features) string {
	switch {
	case x86.AVX512F && x86.AVX512VL:
		return TierAVX512
	case x86.AVX && x86.FMA:
		return TierAVXFMA
	case x86.SSE2:
		return TierSSE2
	case arm64.NEON:
		return TierNEON
	}
	return ""
}

// Type aliases for common configurations (Go 1.24 feature).
type (
	Ops32 = Ops[float32]
	Ops64 = Ops[float64]
)

// Float32Ops returns the float32 SIMD operations.
// Convenience function for non-generic code.
func Float32Ops() *Ops[float32] {
	return &ops32
}

// Float64Ops returns the float64 SIMD operations.
// Convenience function for non-generic code.
func Float64Ops() *Ops[float64] {
	return &ops64
}
