// SPDX-FileCopyrightText: 2026 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

package engine

import (
	"fmt"
	"math"
	"testing"
)

// responseDB returns the response in dB of the symmetric, odd-length lowpass
// coeffs at f (cycles per sample, Nyquist 0.5).
func responseDB(coeffs []float64, f float64) float64 {
	center := len(coeffs) / 2
	amp := coeffs[center]
	for k := 1; k <= center; k++ {
		amp += 2 * coeffs[center+k] * math.Cos(2*math.Pi*f*float64(k))
	}
	return 20 * math.Log10(math.Abs(amp))
}

// worstStopbandDB returns the highest response in dB of coeffs from
// stopbandBegin to 1.25 times it.
func worstStopbandDB(coeffs []float64, stopbandBegin float64) float64 {
	const (
		span   = 0.25 // scanned width, relative to stopbandBegin
		points = 2000
	)
	worst := math.Inf(-1)
	for p := range points {
		worst = math.Max(worst, responseDB(coeffs, stopbandBegin*(1+span*float64(p)/(points-1))))
	}
	return worst
}

// TestNyquistLowpass_MeetsStopband checks the decimation filter itself: its
// response must be down by the quality's attenuation from the output Nyquist
// on. The scan is dense because the worst point is a narrow sidelobe next to
// the band edge, which the tones of the alias tests can step over.
func TestNyquistLowpass_MeetsStopband(t *testing.T) {
	for _, qq := range aaQualities {
		for _, factor := range []int{2, 3, 4, 8} {
			t.Run(fmt.Sprintf("%s/%d_to_1", qq.name, factor), func(t *testing.T) {
				t.Parallel()
				st, err := NewDFTDecimationStage[float64](factor, qq.q)
				if err != nil {
					t.Fatal(err)
				}
				worst := worstStopbandDB(st.coeffs, nyquistFraction/float64(factor))
				if want := -qualityToAttenuation(qq.q); !(worst <= want) || math.IsInf(worst, 0) {
					t.Errorf("stopband response %.2f dB, want <= %.2f dB", worst, want)
				}
			})
		}
	}
}

// TestNyquistLowpass_SoxrTapCounts pins the filter lengths to the ones
// libsoxr's lsx_design_lpf gives for the same band edges and attenuation. Too
// many taps for the attenuation means a transition narrower than asked for.
func TestNyquistLowpass_SoxrTapCounts(t *testing.T) {
	want := map[Quality]struct{ decimation, preStage int }{
		QualityLow:      {85, 97},
		QualityMedium:   {297, 341},
		QualityHigh:     {381, 433},
		Quality24Bit:    {465, 525},
		QualityVeryHigh: {541, 613},
		Quality32Bit:    {621, 697},
	}
	for _, qq := range aaQualities {
		dec, err := NewDFTDecimationStage[float64](2, qq.q) // 48000 to 24000
		if err != nil {
			t.Fatal(err)
		}
		if got := dec.numTaps; got != want[qq.q].decimation {
			t.Errorf("%s 2:1 decimation: %d taps, want %d", qq.name, got, want[qq.q].decimation)
		}
		pre, err := NewDFTAntiAliasStage[float64](2, 2*48000.0/44100.0, qq.q)
		if err != nil {
			t.Fatal(err)
		}
		// The stage keeps only the polyphase split; its group delay is (N-1)/2.
		if got := 2*pre.groupDelay + 1; got != want[qq.q].preStage {
			t.Errorf("%s 48000 to 44100 pre-stage: %d taps, want %d", qq.name, got, want[qq.q].preStage)
		}
	}
}

// TestNyquistLowpass_PastCap pins the fallback for filters that would exceed
// the tap cap. fn 100 and 239.4 need targets in the range of Kaiser's
// low-attenuation length formula (below 60 dB), and fn 478 does not fit even at
// the 21 dB floor. The stopband limits sit 2 to 5 dB above the measured levels.
func TestNyquistLowpass_PastCap(t *testing.T) {
	const maxTaps = 8189
	for _, c := range []struct {
		fn       float64
		stopband float64 // dB
		passband float64 // lowest gain in dB at the passband end
	}{
		{100, -55, -0.02},
		{239.4, -27, -0.4},
		{478, -14, -1.6},
	} {
		t.Run(fmt.Sprintf("fn_%g", c.fn), func(t *testing.T) {
			coeffs, err := designNyquistLowpass(c.fn, QualityHigh, 0)
			if err != nil {
				t.Fatal(err)
			}
			if n := len(coeffs); n%2 == 0 || n > maxTaps {
				t.Errorf("%d taps, want an odd length of at most %d", n, maxTaps)
			}
			stop := nyquistFraction / c.fn
			if got := worstStopbandDB(coeffs, stop); !(got <= c.stopband) {
				t.Errorf("stopband response %.1f dB, want <= %.1f dB", got, c.stopband)
			}
			pass := qualityToPassbandEnd(QualityHigh) * stop
			if got := responseDB(coeffs, pass); !(got >= c.passband) {
				t.Errorf("gain at the passband end %.2f dB, want >= %.2f dB", got, c.passband)
			}
		})
	}
}
