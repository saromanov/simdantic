package simdantic_test

import (
	"math/rand"
	"testing"

	"github.com/saromanov/simdantic"
	"github.com/saromanov/simdantic/internal/scalar"
	"github.com/saromanov/simdantic/native"
)

const (
	benchLength     = 1 << 20
	float32ByteSize = 4
	float64ByteSize = 8
)

func benchData32() ([]float32, []float32) {
	source := rand.New(rand.NewSource(31))
	left := randomFloat32s(source, benchLength)
	right := randomFloat32s(source, benchLength)

	return left, right
}

func benchData64() ([]float64, []float64) {
	source := rand.New(rand.NewSource(32))
	left := randomFloat64s(source, benchLength)
	right := randomFloat64s(source, benchLength)

	return left, right
}

func BenchmarkSum32Scalar(bench *testing.B) {
	values, _ := benchData32()
	bench.SetBytes(int64(len(values)) * float32ByteSize)

	for range bench.N {
		scalar.Sum32(values)
	}
}

func BenchmarkSum32SIMD(bench *testing.B) {
	values, _ := benchData32()
	bench.SetBytes(int64(len(values)) * float32ByteSize)

	for range bench.N {
		simdantic.Sum32(values)
	}
}

func BenchmarkSum64Scalar(bench *testing.B) {
	values, _ := benchData64()
	bench.SetBytes(int64(len(values)) * float64ByteSize)

	for range bench.N {
		scalar.Sum64(values)
	}
}

func BenchmarkSum64SIMD(bench *testing.B) {
	values, _ := benchData64()
	bench.SetBytes(int64(len(values)) * float64ByteSize)

	for range bench.N {
		simdantic.Sum64(values)
	}
}

func BenchmarkDot32Scalar(bench *testing.B) {
	left, right := benchData32()
	bench.SetBytes(int64(len(left)+len(right)) * float32ByteSize)

	for range bench.N {
		scalar.Dot32(left, right)
	}
}

func BenchmarkDot32SIMD(bench *testing.B) {
	left, right := benchData32()
	bench.SetBytes(int64(len(left)+len(right)) * float32ByteSize)

	for range bench.N {
		simdantic.Dot32(left, right)
	}
}

func BenchmarkDot32BLAS(bench *testing.B) {
	left, right := benchData32()

	if _, available := native.Dot32BLAS(left, right); !available {
		bench.Skip("cblas_sdot is not available on this system")
	}

	bench.SetBytes(int64(len(left)+len(right)) * float32ByteSize)

	for range bench.N {
		native.Dot32BLAS(left, right)
	}
}

func BenchmarkDot64Scalar(bench *testing.B) {
	left, right := benchData64()
	bench.SetBytes(int64(len(left)+len(right)) * float64ByteSize)

	for range bench.N {
		scalar.Dot64(left, right)
	}
}

func BenchmarkDot64SIMD(bench *testing.B) {
	left, right := benchData64()
	bench.SetBytes(int64(len(left)+len(right)) * float64ByteSize)

	for range bench.N {
		simdantic.Dot64(left, right)
	}
}

func BenchmarkDot64BLAS(bench *testing.B) {
	left, right := benchData64()

	if _, available := native.Dot64BLAS(left, right); !available {
		bench.Skip("cblas_ddot is not available on this system")
	}

	bench.SetBytes(int64(len(left)+len(right)) * float64ByteSize)

	for range bench.N {
		native.Dot64BLAS(left, right)
	}
}
