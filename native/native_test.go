package native_test

import (
	"math"
	"math/rand"
	"strconv"
	"testing"

	"github.com/saromanov/simdantic/internal/scalar"
	"github.com/saromanov/simdantic/native"
)

const relativeTolerance = 1e-4

func closeEnough(got, want float64) bool {
	scale := math.Max(math.Max(math.Abs(got), math.Abs(want)), 1e-30)

	return math.Abs(got-want) <= relativeTolerance*scale
}

func randomFloat32s(source *rand.Rand, length int) []float32 {
	values := make([]float32, length)

	for index := range values {
		values[index] = float32(source.Float64()*2-1) * 1000
	}

	return values
}

func randomFloat64s(source *rand.Rand, length int) []float64 {
	values := make([]float64, length)

	for index := range values {
		values[index] = (source.Float64()*2 - 1) * 1000
	}

	return values
}

func TestDot32BLAS(t *testing.T) {
	t.Parallel()

	probe := randomFloat32s(rand.New(rand.NewSource(1)), 8)
	_, available := native.Dot32BLAS(probe, probe)

	if !available {
		t.Skip("cblas_sdot is not available on this system")
	}

	for _, length := range []int{0, 1, 3, 16, 33, 10000} {
		t.Run(strconv.Itoa(length), func(t *testing.T) {
			t.Parallel()

			source := rand.New(rand.NewSource(int64(length) + 7))
			left := randomFloat32s(source, length)
			right := randomFloat32s(source, length)
			got, ok := native.Dot32BLAS(left, right)

			if !ok {
				t.Fatalf("Dot32BLAS length %d: cblas_sdot is not available", length)
			}

			want := scalar.Dot32(left, right)

			if !closeEnough(float64(got), float64(want)) {
				t.Fatalf("Dot32BLAS length %d: got %v, want %v", length, got, want)
			}
		})
	}
}

func TestDot64BLAS(t *testing.T) {
	t.Parallel()

	probe := randomFloat64s(rand.New(rand.NewSource(2)), 8)
	_, available := native.Dot64BLAS(probe, probe)

	if !available {
		t.Skip("cblas_ddot is not available on this system")
	}

	for _, length := range []int{0, 1, 3, 16, 33, 10000} {
		t.Run(strconv.Itoa(length), func(t *testing.T) {
			t.Parallel()

			source := rand.New(rand.NewSource(int64(length) + 8))
			left := randomFloat64s(source, length)
			right := randomFloat64s(source, length)
			got, ok := native.Dot64BLAS(left, right)

			if !ok {
				t.Fatalf("Dot64BLAS length %d: cblas_ddot is not available", length)
			}

			want := scalar.Dot64(left, right)

			if !closeEnough(got, want) {
				t.Fatalf("Dot64BLAS length %d: got %v, want %v", length, got, want)
			}
		})
	}
}
