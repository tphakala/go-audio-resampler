// SPDX-FileCopyrightText: 2026 Tomi P. Hakala
// SPDX-License-Identifier: LGPL-2.1-or-later

package resampler

import (
	"errors"
	"sync"
	"testing"
)

// New resolves a preset into a full QualitySpec. It must do that on a copy so
// callers can share a Config between goroutines and keep their original values.
func TestNew_DoesNotMutateConfig(t *testing.T) {
	cfg := &Config{
		InputRate:  44100,
		OutputRate: 48000,
		Channels:   1,
		Quality:    QualitySpec{Preset: QualityHigh},
	}
	before := *cfg

	const goroutines = 8
	var wg sync.WaitGroup
	errs := make(chan error, goroutines)
	for range goroutines {
		wg.Go(func() {
			r, err := New(cfg)
			if err == nil && r == nil {
				err = errors.New("New returned a nil resampler without an error")
			}
			errs <- err
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("New failed: %v", err)
		}
	}

	if *cfg != before {
		t.Errorf("New modified the caller's Config:\n got %+v\nwant %+v", *cfg, before)
	}
}
