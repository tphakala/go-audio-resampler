// SPDX-FileCopyrightText: 2025 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

// Package filter provides filter design functions for audio resampling.
package filter

import (
	"fmt"
	"math"

	"github.com/tphakala/go-audio-resampler/internal/mathutil"
	"github.com/tphakala/simd/f64"
)

const (
	// Filter design constants
	minFilterTaps  = 3
	maxFilterTaps  = 8191
	maxAttenuation = 500 // dB; beyond this BesselI0 overflows in Kaiser window

	// Window normalization
	windowNormalizationFactor = 2.0

	// halfFactor halves a band or a period.
	halfFactor = 0.5
	// soxrNyquistScale converts cycles per sample (Nyquist 0.5) to libsoxr's
	// scale (Nyquist 1).
	soxrNyquistScale = 2.0

	// soxrWindowRho widens the Kaiser window by half a sample at each end, as
	// libsoxr does for single-phase filters (rho in lsx_design_lpf). Its beta
	// and length formulas assume it.
	soxrWindowRho = 0.5
	// soxrLengthModulo makes the length 1 mod 4, as libsoxr's dft_stage_init
	// asks for (k = 4).
	soxrLengthModulo = 4
	// soxrMaxTaps is the longest length that is 1 mod 4 within maxFilterTaps.
	soxrMaxTaps = (maxFilterTaps-1)/soxrLengthModulo*soxrLengthModulo + 1
	// capAttenuationStep and minCapAttenuation drive the fallback for filters
	// longer than the cap. Below 21 dB the window is already rectangular, so a
	// lower target would only shorten the filter.
	capAttenuationStep = 0.5
	minCapAttenuation  = 21.0

	// Sinc function constants
	sincCenterTap     = 1.0
	sincPiMultiplier  = math.Pi
	sincZeroThreshold = 1e-10
)

// KaiserWindow generates a Kaiser window of the specified length and β parameter.
//
// The Kaiser window provides excellent control over the trade-off between
// main lobe width and sidelobe level in frequency domain.
//
// Parameters:
//
//	length: Number of samples in the window (should be odd for symmetric FIR)
//	beta: Kaiser β parameter (controls sidelobe attenuation)
//	      Typically 0-15, where higher values = more attenuation but wider main lobe
//
// Returns:
//
//	Window coefficients normalized so that sum = 1.0
//
// The window is symmetric: w[i] = w[length-1-i]
func KaiserWindow(length int, beta float64) []float64 {
	return kaiserWindow(length, beta, 0)
}

// kaiserWindow is [KaiserWindow] with its edges rho samples beyond the first
// and last tap.
func kaiserWindow(length int, beta, rho float64) []float64 {
	if length < 1 {
		return []float64{}
	}

	window := make([]float64, length)

	// Special case for length 1
	if length == 1 {
		window[0] = sincCenterTap
		return window
	}

	// Calculate window using Kaiser formula:
	// w[n] = I₀(β * sqrt(1 - ((n - α)/α)²)) / I₀(β)
	// where α = (N-1)/2 and N is the window length

	// Use absolute value: I₀(x) = I₀(-x), so negative beta is equivalent
	beta = math.Abs(beta)

	alpha := float64(length-1) / windowNormalizationFactor
	i0Beta := mathutil.BesselI0(beta)

	for n := range length {
		// Calculate position relative to center: [-1, 1]
		x := (float64(n) - alpha) / (alpha + rho)

		// Kaiser window formula
		arg := beta * math.Sqrt(1.0-x*x)
		i0Arg := mathutil.BesselI0(arg)

		// Handle overflow: when both BesselI0 values are +Inf (extreme beta),
		// use the ratio of the arguments as a fallback. At center (arg==beta)
		// the window value should be 1.0, at edges (arg==0) it should be 1/I₀(β).
		if math.IsInf(i0Arg, 1) && math.IsInf(i0Beta, 1) {
			// For extreme beta, the window concentrates sharply at center.
			// Approximate: w[n] ≈ exp(arg - beta) which is exp(β*(sqrt(1-x²)-1))
			window[n] = math.Exp(arg - beta)
		} else {
			window[n] = i0Arg / i0Beta
		}
	}

	return window
}

// FilterParams holds parameters for filter design.
type FilterParams struct {
	// NumTaps is the filter length (number of coefficients)
	// Should be odd for symmetric linear-phase FIR
	NumTaps int

	// CutoffFreq is the normalized cutoff frequency (0 to 0.5)
	// 0.5 represents Nyquist frequency (half the sample rate)
	CutoffFreq float64

	// Attenuation is the desired stopband attenuation in dB
	// Typical values: 60-150 dB
	Attenuation float64

	// Gain is the passband gain (typically 1.0)
	Gain float64
}

// Validate checks if filter parameters are valid.
func (fp *FilterParams) Validate() error {
	if fp.NumTaps < minFilterTaps {
		return fmt.Errorf("filter too short: %d taps (minimum %d)", fp.NumTaps, minFilterTaps)
	}

	if fp.NumTaps > maxFilterTaps {
		return fmt.Errorf("filter too long: %d taps (maximum %d)", fp.NumTaps, maxFilterTaps)
	}

	if fp.CutoffFreq <= 0 || fp.CutoffFreq >= 0.5 {
		return fmt.Errorf("invalid cutoff frequency: %f (must be in (0, 0.5))", fp.CutoffFreq)
	}

	if fp.Attenuation < 0 {
		return fmt.Errorf("invalid attenuation: %f dB (must be positive)", fp.Attenuation)
	}

	if fp.Attenuation > maxAttenuation {
		return fmt.Errorf("invalid attenuation: %f dB (maximum %d)", fp.Attenuation, maxAttenuation)
	}

	if fp.Gain <= 0 {
		return fmt.Errorf("invalid gain: %f (must be positive)", fp.Gain)
	}

	return nil
}

// DesignLowPassFilter designs a windowed-sinc lowpass FIR filter.
//
// This uses the Kaiser window method:
// 1. Generate ideal sinc function (infinite impulse response)
// 2. Truncate to finite length
// 3. Apply Kaiser window to reduce Gibbs phenomenon
// 4. Normalize for desired gain
//
// The resulting filter has linear phase (symmetric impulse response)
// and excellent stopband attenuation.
//
// Parameters:
//
//	params: Filter design parameters
//
// Returns:
//
//	Filter coefficients (length = params.NumTaps)
//	Error if parameters are invalid
func DesignLowPassFilter(params FilterParams) ([]float64, error) {
	if err := params.Validate(); err != nil {
		return nil, err
	}

	// Calculate Kaiser β from desired attenuation
	beta := mathutil.KaiserBeta(params.Attenuation)

	return windowedSinc(KaiserWindow(params.NumTaps, beta), params.CutoffFreq, params.Gain), nil
}

// windowedSinc applies window to the ideal lowpass at cutoff (cycles per
// sample) and scales the result to gain at DC.
func windowedSinc(window []float64, cutoff, gain float64) []float64 {
	filter := make([]float64, len(window))
	center := float64(len(window)-1) / windowNormalizationFactor

	for n := range window {
		// Calculate position relative to center
		x := float64(n) - center

		// Generate sinc function: sin(2πfc·x) / (πx)
		// At x=0: limit is 2*fc (by L'Hôpital's rule)
		var sincValue float64
		if math.Abs(x) < sincZeroThreshold {
			// Center tap value: 2 * cutoff frequency
			sincValue = windowNormalizationFactor * cutoff
		} else {
			arg := windowNormalizationFactor * sincPiMultiplier * cutoff * x
			sincValue = math.Sin(arg) / (sincPiMultiplier * x)
		}

		// Apply Kaiser window
		filter[n] = sincValue * window[n]
	}

	// Normalize filter for desired gain at DC
	// Uses SIMD-accelerated sum and scale operations
	sum := f64.Sum(filter)

	if math.Abs(sum) > sincZeroThreshold {
		scale := gain / sum
		f64.Scale(filter, filter, scale)
	}

	return filter
}

// DesignLowPassFilterBands designs a linear-phase lowpass from its band edges,
// as libsoxr does (lsx_design_lpf in filter.c): flat up to passbandEnd and
// stopped from stopbandBegin on, both in cycles per sample (0 to 0.5), with
// unity gain at DC. The length is chosen from the edges and is always odd.
//
// attenuation is the stopband target in dB, from minCapAttenuation to
// maxAttenuation. It is not a guaranteed minimum: the length comes from a fitted
// formula, which can miss the target by several dB when stopbandBegin is close
// to 0.5 or the transition is wide, and float64 rounding keeps the stopband
// above about -290 dB.
//
// When the edges need more than soxrMaxTaps taps, the target is lowered, down to
// minCapAttenuation, until the filter fits. That keeps both band edges, at the
// cost of a shallower stopband and more passband ripple. Edges that do not fit
// even then get a filter of soxrMaxTaps taps, whose transition reaches past
// stopbandBegin.
func DesignLowPassFilterBands(passbandEnd, stopbandBegin, attenuation float64) ([]float64, error) {
	// Between adjacent floats the cutoff rounds onto one of the edges.
	cutoff := halfFactor * (passbandEnd + stopbandBegin)
	if !(passbandEnd > 0 && passbandEnd < cutoff && cutoff < stopbandBegin && stopbandBegin <= 0.5) {
		return nil, fmt.Errorf("invalid band edges: passband end %g, stopband begin %g", passbandEnd, stopbandBegin)
	}
	if !(attenuation >= minCapAttenuation && attenuation <= maxAttenuation) {
		return nil, fmt.Errorf("invalid attenuation: %g dB (must be in [%g, %d])", attenuation, minCapAttenuation, maxAttenuation)
	}

	trBw := soxrNyquistScale * (stopbandBegin - cutoff) // -6 dB point to stopband, Nyquist = 1
	fc := soxrNyquistScale * cutoff

	design := func(att float64) (taps int, beta float64) {
		beta = mathutil.KaiserBetaWithTrBw(att, trBw*halfFactor/fc)
		n := mathutil.SoxrFilterLength(att, beta, trBw)
		// Round n-1 up to a multiple of the modulo.
		return (n-1+soxrLengthModulo-1)/soxrLengthModulo*soxrLengthModulo + 1, beta
	}
	taps, beta := design(attenuation)
	for taps > soxrMaxTaps && attenuation > minCapAttenuation {
		attenuation = max(attenuation-capAttenuationStep, minCapAttenuation)
		taps, beta = design(attenuation)
	}

	taps = min(max(taps, minFilterTaps), soxrMaxTaps)
	return windowedSinc(kaiserWindow(taps, beta, soxrWindowRho), cutoff, 1.0), nil
}

// DesignLowPassFilterAuto designs a lowpass filter with automatic length calculation.
//
// This is a convenience function that automatically calculates the required
// filter length based on the attenuation and transition bandwidth requirements.
//
// Parameters:
//
//	cutoffFreq: Normalized cutoff frequency (0 to 0.5)
//	transitionBW: Normalized transition bandwidth (0 to 0.5): the full width,
//	              from the passband end to the stopband begin
//	attenuation: Desired stopband attenuation in dB
//	gain: Passband gain (typically 1.0)
//
// Returns:
//
//	Filter coefficients
//	Error if parameters are invalid
func DesignLowPassFilterAuto(cutoffFreq, transitionBW, attenuation, gain float64) ([]float64, error) {
	// Calculate required filter length
	numTaps := mathutil.EstimateFilterLength(attenuation, transitionBW)

	params := FilterParams{
		NumTaps:     numTaps,
		CutoffFreq:  cutoffFreq,
		Attenuation: attenuation,
		Gain:        gain,
	}

	return DesignLowPassFilter(params)
}

// FilterResponse holds the frequency response of a filter.
type FilterResponse struct {
	// Frequencies at which response was calculated (normalized, 0 to 0.5)
	Frequencies []float64

	// Magnitude response at each frequency (linear scale)
	Magnitude []float64

	// Phase response at each frequency (radians)
	Phase []float64
}

// ComputeFrequencyResponse calculates the frequency response of a FIR filter.
//
// Uses the discrete-time Fourier transform (DTFT) to evaluate the filter's
// frequency response at the specified number of points.
//
// Parameters:
//
//	coeffs: Filter coefficients
//	numPoints: Number of frequency points to evaluate (default: 512)
//
// Returns:
//
//	Frequency response data
func ComputeFrequencyResponse(coeffs []float64, numPoints int) FilterResponse {
	if numPoints <= 0 {
		numPoints = 512
	}

	response := FilterResponse{
		Frequencies: make([]float64, numPoints),
		Magnitude:   make([]float64, numPoints),
		Phase:       make([]float64, numPoints),
	}

	// Evaluate frequency response at numPoints frequencies from 0 to Nyquist
	for k := range numPoints {
		// Normalized frequency (0 to 0.5)
		freq := float64(k) / float64(windowNormalizationFactor*numPoints)
		response.Frequencies[k] = freq

		// Compute H(e^jω) = Σ h[n]·e^(-jωn)
		// Split into real and imaginary parts
		var realPart, imagPart float64
		omega := windowNormalizationFactor * sincPiMultiplier * freq

		for n, h := range coeffs {
			angle := omega * float64(n)
			realPart += h * math.Cos(angle)
			imagPart -= h * math.Sin(angle)
		}

		// Calculate magnitude and phase
		response.Magnitude[k] = math.Sqrt(realPart*realPart + imagPart*imagPart)
		response.Phase[k] = math.Atan2(imagPart, realPart)
	}

	return response
}

// MagnitudeDB converts linear magnitude to decibels.
func MagnitudeDB(magnitude float64) float64 {
	const (
		minMagnitude = 1e-10 // Avoid log(0)
		dbMultiplier = 20.0  // 20*log10 for magnitude
	)

	if magnitude < minMagnitude {
		magnitude = minMagnitude
	}
	return dbMultiplier * math.Log10(magnitude)
}
