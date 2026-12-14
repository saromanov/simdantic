package simdantic_test

import (
	"math"
	"math/rand"
	"strconv"
	"testing"

	"github.com/saromanov/simdantic"
	"github.com/saromanov/simdantic/internal/scalar"
)

const relativeTolerance = 1e-4

var lengths = []int{0, 1, 2, 3, 7, 16, 33, 100, 4096, 4097, 10000}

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

func TestSum32(t *testing.T) {
	t.Parallel()

	for _, length := range lengths {
		t.Run(strconv.Itoa(length), func(t *testing.T) {
			t.Parallel()

			source := rand.New(rand.NewSource(int64(length) + 1))
			values := randomFloat32s(source, length)
			got := simdantic.Sum32(values)
			want := scalar.Sum32(values)

			if !closeEnough(float64(got), float64(want)) {
				t.Fatalf("Sum32 length %d: got %v, want %v", length, got, want)
			}
		})
	}
}

func TestSum64(t *testing.T) {
	t.Parallel()

	for _, length := range lengths {
		t.Run(strconv.Itoa(length), func(t *testing.T) {
			t.Parallel()

			source := rand.New(rand.NewSource(int64(length) + 2))
			values := randomFloat64s(source, length)
			got := simdantic.Sum64(values)
			want := scalar.Sum64(values)

			if !closeEnough(got, want) {
				t.Fatalf("Sum64 length %d: got %v, want %v", length, got, want)
			}
		})
	}
}

func TestDot32(t *testing.T) {
	t.Parallel()

	for _, length := range lengths {
		t.Run(strconv.Itoa(length), func(t *testing.T) {
			t.Parallel()

			source := rand.New(rand.NewSource(int64(length) + 3))
			left := randomFloat32s(source, length)
			right := randomFloat32s(source, length)
			got := simdantic.Dot32(left, right)
			want := scalar.Dot32(left, right)

			if !closeEnough(float64(got), float64(want)) {
				t.Fatalf("Dot32 length %d: got %v, want %v", length, got, want)
			}
		})
	}
}

func TestDot64(t *testing.T) {
	t.Parallel()

	for _, length := range lengths {
		t.Run(strconv.Itoa(length), func(t *testing.T) {
			t.Parallel()

			source := rand.New(rand.NewSource(int64(length) + 4))
			left := randomFloat64s(source, length)
			right := randomFloat64s(source, length)
			got := simdantic.Dot64(left, right)
			want := scalar.Dot64(left, right)

			if !closeEnough(got, want) {
				t.Fatalf("Dot64 length %d: got %v, want %v", length, got, want)
			}
		})
	}
}

func TestMean32(t *testing.T) {
	t.Parallel()

	for _, length := range lengths {
		t.Run(strconv.Itoa(length), func(t *testing.T) {
			t.Parallel()

			source := rand.New(rand.NewSource(int64(length) + 5))
			values := randomFloat32s(source, length)
			got := simdantic.Mean32(values)
			want := scalar.Mean32(values)

			if !closeEnough(float64(got), float64(want)) {
				t.Fatalf("Mean32 length %d: got %v, want %v", length, got, want)
			}
		})
	}
}

func TestMean64(t *testing.T) {
	t.Parallel()

	for _, length := range lengths {
		t.Run(strconv.Itoa(length), func(t *testing.T) {
			t.Parallel()

			source := rand.New(rand.NewSource(int64(length) + 6))
			values := randomFloat64s(source, length)
			got := simdantic.Mean64(values)
			want := scalar.Mean64(values)

			if !closeEnough(got, want) {
				t.Fatalf("Mean64 length %d: got %v, want %v", length, got, want)
			}
		})
	}
}

func TestDotMismatchedLengths(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name  string
		left  int
		right int
	}{
		{name: "both empty", left: 0, right: 0},
		{name: "left empty", left: 0, right: 17},
		{name: "right empty", left: 93, right: 0},
		{name: "left longer", left: 1000, right: 517},
		{name: "right longer", left: 517, right: 1000},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()

			left32 := randomFloat32s(rand.New(rand.NewSource(11)), testCase.left)
			right32 := randomFloat32s(rand.New(rand.NewSource(12)), testCase.right)
			got32 := simdantic.Dot32(left32, right32)
			want32 := scalar.Dot32(left32, right32)

			if !closeEnough(float64(got32), float64(want32)) {
				t.Fatalf("Dot32 mismatched lengths: got %v, want %v", got32, want32)
			}

			left64 := randomFloat64s(rand.New(rand.NewSource(13)), testCase.left)
			right64 := randomFloat64s(rand.New(rand.NewSource(14)), testCase.right)
			got64 := simdantic.Dot64(left64, right64)
			want64 := scalar.Dot64(left64, right64)

			if !closeEnough(got64, want64) {
				t.Fatalf("Dot64 mismatched lengths: got %v, want %v", got64, want64)
			}
		})
	}
}
