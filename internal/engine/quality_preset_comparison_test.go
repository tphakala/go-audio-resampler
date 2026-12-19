// SPDX-FileCopyrightText: 2025 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

package engine

import (
	"bufio"
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tphakala/go-audio-resampler/internal/testutil"
)

// =============================================================================
// Quality Preset Comparison Tests
// =============================================================================
//
// These tests compare each Go quality preset against its corresponding SOXR
// quality preset to verify that performance is aligned.
//
// Quality Preset Mapping:
//   Go QualityQuick    <-> SOXR_QQ  (quick)
//   Go QualityLow      <-> SOXR_LQ  (low)
//   Go QualityMedium   <-> SOXR_MQ  (medium)
//   Go QualityHigh     <-> SOXR_HQ  (high)
//   Go QualityVeryHigh <-> SOXR_VHQ (veryhigh)
// =============================================================================

// qualityPresetPair maps Go quality to SOXR quality string
type qualityPresetPair struct {
	goQuality   Quality
	soxrQuality string // "quick", "low", "medium", "high", "veryhigh"
	name        string
	bits        int // expected bit precision
}

var qualityPresets = []qualityPresetPair{
	{QualityQuick, "quick", "Quick", 8},
	{QualityLow, "low", "Low", 16},
	{QualityMedium, "medium", "Medium", 16},
	{QualityHigh, "high", "High", 20},
	{QualityVeryHigh, "veryhigh", "VeryHigh", 28},
}

// runSoxrQualityTestWithPreset runs the soxr quality test tool with a specific preset
func runSoxrQualityTestWithPreset(ctx context.Context, inputRate, outputRate float64, testType, quality string) (map[string]float64, error) {
	_, currentFile, _, ok := runtime.Caller(0)
	if !ok {
		return nil, fmt.Errorf("failed to get current file path")
	}

	projectRoot := filepath.Dir(filepath.Dir(filepath.Dir(currentFile)))
	toolPath := filepath.Join(projectRoot, "test-reference", "test_quality")

	if _, err := os.Stat(toolPath); os.IsNotExist(err) {
		return nil, fmt.Errorf("soxr quality tool not found at %s (run 'make test_quality' in test-reference/)", toolPath)
	}

	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, toolPath,
		fmt.Sprintf("%.0f", inputRate),
		fmt.Sprintf("%.0f", outputRate),
		testType,
		quality)

	output, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("failed to run soxr quality tool: %w", err)
	}

	// Parse output (format: key = value lines starting with #)
	result := make(map[string]float64)
	scanner := bufio.NewScanner(strings.NewReader(string(output)))
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "# ") && strings.Contains(line, "=") {
			line = strings.TrimPrefix(line, "# ")
			parts := strings.SplitN(line, "=", 2)
			if len(parts) == 2 {
				key := strings.TrimSpace(parts[0])
				valStr := strings.TrimSpace(parts[1])
				// Remove any units suffix
				valStr = strings.Fields(valStr)[0]
				val, err := strconv.ParseFloat(valStr, 64)
				if err == nil {
					result[key] = val
				}
			}
		}
	}

	return result, nil
}

// =============================================================================
// TEST: THD across all quality presets
// =============================================================================

func TestTHD_AllQualityPresets(t *testing.T) {
	testCases := []struct {
		inputRate  float64
		outputRate float64
		testFreq   float64
		name       string
	}{
		{44100, 48000, 1000, "44.1kHz_to_48kHz"},
		{48000, 44100, 1000, "48kHz_to_44.1kHz"},
		{48000, 96000, 1000, "48kHz_to_96kHz"},
		{48000, 32000, 1000, "48kHz_to_32kHz_BirdNET"},
	}

	for _, preset := range qualityPresets {
		for _, tc := range testCases {
			testName := fmt.Sprintf("%s/%s", preset.name, tc.name)
			t.Run(testName, func(t *testing.T) {
				// Get SOXR reference
				soxrResult, err := runSoxrQualityTestWithPreset(t.Context(), tc.inputRate, tc.outputRate,
					fmt.Sprintf("thd:%.0f", tc.testFreq), preset.soxrQuality)
				if err != nil {
					t.Skipf("soxr reference not available: %v", err)
				}

				// Get Go result
				goResult, err := measureTHD(tc.inputRate, tc.outputRate, tc.testFreq, preset.goQuality)
				if err != nil {
					t.Fatalf("measureTHD failed: %v", err)
				}

				soxrTHD := soxrResult["thd_db"]

				t.Logf("=== THD Comparison (%s) ===", preset.name)
				t.Logf("Conversion: %.0f Hz -> %.0f Hz @ %.0f Hz", tc.inputRate, tc.outputRate, tc.testFreq)
				t.Logf("SOXR %s: %.2f dB", preset.name, soxrTHD)
				t.Logf("Go %s:   %.2f dB", preset.name, goResult.THD_DB)

				diff := goResult.THD_DB - soxrTHD
				t.Logf("Difference: %.2f dB (positive = Go worse)", diff)

				// THD difference tolerance based on quality level
				// Lower quality levels can have more variation
				tolerance := 30.0 // dB - allow significant variation
				if preset.bits >= 20 {
					tolerance = 20.0
				}

				if diff > tolerance {
					t.Errorf("THD GAP: Go %s THD is %.2f dB worse than SOXR (tolerance: %.0f dB)",
						preset.name, diff, tolerance)
				}
			})
		}
	}
}

// =============================================================================
// TEST: SNR across all quality presets
// =============================================================================

func TestSNR_AllQualityPresets(t *testing.T) {
	testCases := []struct {
		inputRate  float64
		outputRate float64
		name       string
	}{
		{44100, 48000, "44.1kHz_to_48kHz"},
		{48000, 44100, "48kHz_to_44.1kHz"},
		{48000, 96000, "48kHz_to_96kHz"},
		{48000, 32000, "48kHz_to_32kHz_BirdNET"},
	}

	testFreq := 1000.0

	for _, preset := range qualityPresets {
		for _, tc := range testCases {
			testName := fmt.Sprintf("%s/%s", preset.name, tc.name)
			t.Run(testName, func(t *testing.T) {
				// Get SOXR reference
				soxrResult, err := runSoxrQualityTestWithPreset(t.Context(), tc.inputRate, tc.outputRate,
					fmt.Sprintf("snr:%.0f", testFreq), preset.soxrQuality)
				if err != nil {
					t.Skipf("soxr reference not available: %v", err)
				}

				// Get Go result
				goResult, err := measureSNR(tc.inputRate, tc.outputRate, testFreq, preset.goQuality)
				if err != nil {
					t.Fatalf("measureSNR failed: %v", err)
				}

				soxrSNR := soxrResult["snr_db"]

				t.Logf("=== SNR Comparison (%s) ===", preset.name)
				t.Logf("Conversion: %.0f Hz -> %.0f Hz", tc.inputRate, tc.outputRate)
				t.Logf("SOXR %s: %.2f dB", preset.name, soxrSNR)
				t.Logf("Go %s:   %.2f dB", preset.name, goResult.SNR_DB)

				diff := soxrSNR - goResult.SNR_DB
				t.Logf("Difference: %.2f dB (positive = SOXR better)", diff)

				// SNR tolerance - allow some variation
				tolerance := 20.0 // dB
				if diff > tolerance {
					t.Errorf("SNR GAP: SOXR %s has %.2f dB better SNR than Go (tolerance: %.0f dB)",
						preset.name, diff, tolerance)
				}
			})
		}
	}
}

// =============================================================================
// TEST: Passband Ripple across all quality presets
// =============================================================================

// TestPassbandRipple_AllQualityPresets compares each preset's passband gain
// spread with libsoxr's over that preset's own passband (qualityToPassbandEnd),
// not over a fixed fraction of Nyquist: tones in a preset's transition band
// would measure its roll-off shape, not ripple.
func TestPassbandRipple_AllQualityPresets(t *testing.T) {
	testCases := []struct {
		inputRate  float64
		outputRate float64
		name       string
	}{
		{44100, 48000, "44.1kHz_to_48kHz"},
		{48000, 44100, "48kHz_to_44.1kHz"},
		{48000, 96000, "48kHz_to_96kHz"},
	}

	for _, preset := range qualityPresets {
		for _, tc := range testCases {
			testName := fmt.Sprintf("%s/%s", preset.name, tc.name)
			t.Run(testName, func(t *testing.T) {
				band := qualityToPassbandEnd(preset.goQuality)

				// Get SOXR reference over the same band
				soxrResult, err := runSoxrQualityTestWithPreset(t.Context(), tc.inputRate, tc.outputRate,
					"ripple:"+strconv.FormatFloat(band, 'g', -1, 64), preset.soxrQuality)
				if err != nil {
					t.Skipf("soxr reference not available: %v", err)
				}
				soxrRipple, ok := soxrResult["ripple"]
				if !ok || math.IsNaN(soxrRipple) || math.IsInf(soxrRipple, 0) {
					t.Fatalf("soxr tool returned no finite ripple: %v", soxrResult)
				}

				// Get Go result
				goResult, err := measurePassbandRipple(tc.inputRate, tc.outputRate, preset.goQuality, band)
				if err != nil {
					t.Fatalf("measurePassbandRipple failed: %v", err)
				}

				t.Logf("=== Passband Ripple Comparison (%s, band %.5f of Nyquist) ===", preset.name, band)
				t.Logf("Conversion: %.0f Hz -> %.0f Hz", tc.inputRate, tc.outputRate)
				t.Logf("SOXR %s: %.4f dB (max %.4f, min %.4f)", preset.name, soxrRipple,
					soxrResult["max_deviation"], soxrResult["min_deviation"])
				t.Logf("Go %s:   %.4f dB (max %.4f, min %.4f)", preset.name, goResult.RipplePeakPeak,
					goResult.MaxDeviation, goResult.MinDeviation)

				diff := goResult.RipplePeakPeak - soxrRipple
				t.Logf("Difference: %.4f dB (positive = Go worse)", diff)

				tolerance := rippleSoxrToleranceDB
				if diff > tolerance {
					t.Errorf("RIPPLE GAP: Go %s has %.4f dB more ripple than SOXR (tolerance: %.2f dB)",
						preset.name, diff, tolerance)
				}
			})
		}
	}
}

// =============================================================================
// TEST: Transition band response against libsoxr
// =============================================================================

// TestSoxrResponse_TransitionBand compares the gain of single tones across the
// transition band with libsoxr's. The other comparisons stay in the passband,
// so they cannot see a transition of the wrong width.
func TestSoxrResponse_TransitionBand(t *testing.T) {
	testCases := []struct {
		inputRate  float64
		outputRate float64
		quality    Quality
		tolerance  float64 // dB
	}{
		{48000, 24000, QualityLow, 0.1},
		{48000, 44100, QualityLow, 1.0},
		// Medium, High and VeryHigh have passband ends up to 0.006 of Nyquist
		// from libsoxr's, which the steep part of the slope turns into 1 to 2 dB.
		{48000, 44100, QualityMedium, 2.5},
		{48000, 44100, QualityHigh, 1.5},
		{48000, 44100, QualityVeryHigh, 1.5},
	}
	fractions := []float64{0.75, 0.80, 0.85, 0.90, 0.95, 0.97} // of the lower Nyquist

	for _, tc := range testCases {
		preset := qualityPresets[slices.IndexFunc(qualityPresets, func(p qualityPresetPair) bool {
			return p.goQuality == tc.quality
		})]
		t.Run(fmt.Sprintf("%s/%.0f_to_%.0f", preset.name, tc.inputRate, tc.outputRate), func(t *testing.T) {
			for _, fr := range fractions {
				freq := fr * math.Min(tc.inputRate, tc.outputRate) / 2
				soxrResult, err := runSoxrQualityTestWithPreset(t.Context(), tc.inputRate, tc.outputRate,
					"tone:"+strconv.FormatFloat(freq, 'g', -1, 64), preset.soxrQuality)
				if err != nil {
					t.Skipf("soxr reference not available: %v", err)
				}
				want, ok := soxrResult["tone_level_db"]
				if !ok || math.IsNaN(want) || math.IsInf(want, 0) {
					t.Fatalf("soxr tool returned no finite tone level: %v", soxrResult)
				}
				got := testutil.ToneLevelDB(aaRun(t, tc.inputRate, tc.outputRate, tc.quality, freq), tc.outputRate, freq)
				t.Logf("%.2f of Nyquist: SOXR %.2f dB, Go %.2f dB", fr, want, got)
				if !(math.Abs(got-want) <= tc.tolerance) {
					t.Errorf("gain at %.2f of Nyquist is %.2f dB, SOXR %.2f dB (tolerance %.1f dB)",
						fr, got, want, tc.tolerance)
				}
			}
		})
	}
}

// =============================================================================
// TEST: Impulse Response across all quality presets
// =============================================================================

func TestImpulseResponse_AllQualityPresets(t *testing.T) {
	testCases := []struct {
		inputRate  float64
		outputRate float64
		name       string
	}{
		{44100, 48000, "44.1kHz_to_48kHz"},
		{48000, 44100, "48kHz_to_44.1kHz"},
		{48000, 96000, "48kHz_to_96kHz"},
	}

	for _, preset := range qualityPresets {
		for _, tc := range testCases {
			testName := fmt.Sprintf("%s/%s", preset.name, tc.name)
			t.Run(testName, func(t *testing.T) {
				// Get SOXR reference
				soxrResult, err := runSoxrQualityTestWithPreset(t.Context(), tc.inputRate, tc.outputRate,
					"impulse", preset.soxrQuality)
				if err != nil {
					t.Skipf("soxr reference not available: %v", err)
				}

				// Get Go result
				goResult, err := measureImpulseResponse(tc.inputRate, tc.outputRate, preset.goQuality)
				if err != nil {
					t.Fatalf("measureImpulseResponse failed: %v", err)
				}

				soxrPreRing := soxrResult["pre_ringing_db"]
				soxrPostRing := soxrResult["post_ringing_db"]

				t.Logf("=== Impulse Response Comparison (%s) ===", preset.name)
				t.Logf("Conversion: %.0f Hz -> %.0f Hz", tc.inputRate, tc.outputRate)
				t.Logf("SOXR %s: pre=%.2f dB, post=%.2f dB", preset.name, soxrPreRing, soxrPostRing)
				t.Logf("Go %s:   pre=%.2f dB, post=%.2f dB", preset.name, goResult.PreRingingDB, goResult.PostRingingDB)

				preRingDiff := goResult.PreRingingDB - soxrPreRing
				t.Logf("Pre-ringing diff: %.2f dB (positive = Go has more)", preRingDiff)

				// Pre-ringing tolerance - more negative is better, so positive diff means Go is worse
				tolerance := 10.0 // dB
				if preRingDiff > tolerance {
					t.Logf("WARNING: Go %s has %.2f dB more pre-ringing than SOXR", preset.name, preRingDiff)
				}
			})
		}
	}
}

// =============================================================================
// TEST: Quality levels produce expected relative performance
// =============================================================================

func TestQualityLevels_RelativePerformance(t *testing.T) {
	// Test that higher quality levels produce better metrics
	const (
		inputRate  = 44100.0
		outputRate = 48000.0
		testFreq   = 1000.0
	)

	// Collect THD for all quality levels
	thdResults := make(map[Quality]float64)
	for _, preset := range qualityPresets {
		result, err := measureTHD(inputRate, outputRate, testFreq, preset.goQuality)
		if err != nil {
			t.Fatalf("measureTHD failed for %s: %v", preset.name, err)
		}
		thdResults[preset.goQuality] = result.THD_DB
		t.Logf("%s THD: %.2f dB", preset.name, result.THD_DB)
	}

	// Verify that higher quality has equal or better (more negative) THD
	// Note: Quick uses cubic interpolation, so exclude it from strict comparison
	t.Run("Low_vs_High", func(t *testing.T) {
		if thdResults[QualityLow] < thdResults[QualityHigh]-10 {
			t.Errorf("QualityHigh (%.2f dB) should have equal or better THD than QualityLow (%.2f dB)",
				thdResults[QualityHigh], thdResults[QualityLow])
		}
	})

	t.Run("High_vs_VeryHigh", func(t *testing.T) {
		if thdResults[QualityHigh] < thdResults[QualityVeryHigh]-10 {
			t.Errorf("QualityVeryHigh (%.2f dB) should have equal or better THD than QualityHigh (%.2f dB)",
				thdResults[QualityVeryHigh], thdResults[QualityHigh])
		}
	})
}

// =============================================================================
// TEST: Comprehensive quality comparison summary
// =============================================================================

func TestQualityPresets_ComprehensiveSummary(t *testing.T) {
	// This test generates a comprehensive summary comparing all presets
	const (
		inputRate  = 44100.0
		outputRate = 48000.0
		testFreq   = 1000.0
	)

	t.Log("===========================================")
	t.Log("Quality Preset Comparison Summary")
	t.Log("Conversion: 44100 Hz -> 48000 Hz")
	t.Log("===========================================")
	t.Log("")

	type summaryRow struct {
		preset   string
		soxrTHD  float64
		goTHD    float64
		soxrSNR  float64
		goSNR    float64
		thdMatch bool
		snrMatch bool
	}

	summary := make([]summaryRow, 0, len(qualityPresets))
	soxrAvailable := false

	for _, preset := range qualityPresets {
		row := summaryRow{preset: preset.name}

		// Get SOXR THD
		if soxrResult, err := runSoxrQualityTestWithPreset(t.Context(), inputRate, outputRate,
			fmt.Sprintf("thd:%.0f", testFreq), preset.soxrQuality); err == nil {
			row.soxrTHD = soxrResult["thd_db"]
			soxrAvailable = true
		}

		// Get Go THD
		if goResult, err := measureTHD(inputRate, outputRate, testFreq, preset.goQuality); err == nil {
			row.goTHD = goResult.THD_DB
		}

		// Get SOXR SNR
		if soxrResult, err := runSoxrQualityTestWithPreset(t.Context(), inputRate, outputRate,
			fmt.Sprintf("snr:%.0f", testFreq), preset.soxrQuality); err == nil {
			row.soxrSNR = soxrResult["snr_db"]
			soxrAvailable = true
		}

		// Get Go SNR
		if goResult, err := measureSNR(inputRate, outputRate, testFreq, preset.goQuality); err == nil {
			row.goSNR = goResult.SNR_DB
		}

		// Check if within tolerance
		row.thdMatch = math.Abs(row.goTHD-row.soxrTHD) < 30.0
		row.snrMatch = math.Abs(row.goSNR-row.soxrSNR) < 20.0

		summary = append(summary, row)
	}

	if !soxrAvailable {
		t.Skip("soxr reference tool not available, skipping comparison")
	}

	// Print summary table
	t.Log("Preset      | SOXR THD   | Go THD     | SOXR SNR  | Go SNR    | Match")
	t.Log("------------|------------|------------|-----------|-----------|------")
	for _, row := range summary {
		thdStatus := "✓"
		if !row.thdMatch {
			thdStatus = "✗"
		}
		snrStatus := "✓"
		if !row.snrMatch {
			snrStatus = "✗"
		}
		t.Logf("%-11s | %9.2f dB | %9.2f dB | %8.2f dB | %8.2f dB | THD:%s SNR:%s",
			row.preset, row.soxrTHD, row.goTHD, row.soxrSNR, row.goSNR, thdStatus, snrStatus)
	}

	// Fail if any preset doesn't match
	for _, row := range summary {
		if !row.thdMatch {
			t.Errorf("Preset %s: THD mismatch (SOXR: %.2f dB, Go: %.2f dB)",
				row.preset, row.soxrTHD, row.goTHD)
		}
		if !row.snrMatch {
			t.Errorf("Preset %s: SNR mismatch (SOXR: %.2f dB, Go: %.2f dB)",
				row.preset, row.soxrSNR, row.goSNR)
		}
	}
}
