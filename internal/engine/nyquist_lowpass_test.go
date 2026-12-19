// SPDX-FileCopyrightText: 2026 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

package engine

import (
	"fmt"
	"math"
	"testing"
)

// worstStopbandDB returns the highest response in dB of the symmetric,
// odd-length lowpass coeffs over points frequencies from stopbandBegin to span
// times it (cycles per sample, Nyquist 0.5).
func worstStopbandDB(coeffs []float64, stopbandBegin, span float64, points int) float64 {
	center := len(coeffs) / 2
	worst := 0.0
	for p := range points {
		f := stopbandBegin * (1 + (span-1)*float64(p)/float64(points-1))
		amp := coeffs[center]
		for k := 1; k <= center; k++ {
			amp += 2 * coeffs[center+k] * math.Cos(2*math.Pi*f*float64(k))
		}
		worst = math.Max(worst, math.Abs(amp))
	}
	return 20 * math.Log10(worst)
}

// TestNyquistLowpass_MeetsStopband checks the decimation filter itself: its
// response must be down by the quality's attenuation from the output Nyquist
// on. The scan is dense because the worst point is a narrow sidelobe next to
// the band edge, which the tones of the alias tests can step over.
func TestNyquistLowpass_MeetsStopband(t *testing.T) {
	const (
		span   = 1.25 // scanned band end, relative to the output Nyquist
		points = 2000
	)
	for _, qq := range aaQualities {
		for _, factor := range []int{2, 3, 4, 8} {
			t.Run(fmt.Sprintf("%s/%d_to_1", qq.name, factor), func(t *testing.T) {
				t.Parallel()
				st, err := NewDFTDecimationStage[float64](factor, qq.q)
				if err != nil {
					t.Fatal(err)
				}
				worst := worstStopbandDB(st.coeffs, nyquistFraction/float64(factor), span, points)
				if want := -qualityToAttenuation(qq.q); worst > want {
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
