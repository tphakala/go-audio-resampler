// SPDX-FileCopyrightText: 2026 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

package filter

// Constants of the band edge design ([DesignLowPassFilterBands]).
const (
	// nyquistFrequency is the highest frequency in cycles per sample.
	nyquistFrequency = 0.5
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

	// capAttenuationStep is how far the attenuation target drops per try when a
	// filter is longer than soxrMaxTaps. The step leaves the target at most
	// 0.5 dB below the highest one that fits.
	capAttenuationStep = 0.5
	// minCapAttenuation is the lowest attenuation target. Below 21 dB the window
	// is already rectangular (beta 0), so a lower target would only shorten the
	// filter.
	minCapAttenuation = 21.0
)
