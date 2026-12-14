package simdantic

import "simd"

const (
	float32LaneBits = 32
	float64LaneBits = 64
)

func Sum32(values []float32) float32 {
	width := simd.VectorBitSize() / float32LaneBits
	acc := simd.Float32s{}
	head := 0

	for head+width <= len(values) {
		acc = acc.Add(simd.LoadFloat32s(values[head : head+width]))

		head += width
	}

	if head < len(values) {
		tail, _ := simd.LoadFloat32sPart(values[head:])
		acc = acc.Add(tail)
	}

	scratch := make([]float32, width)
	acc.Store(scratch)

	var total float32

	for _, value := range scratch {
		total += value
	}

	return total
}

func Sum64(values []float64) float64 {
	width := simd.VectorBitSize() / float64LaneBits
	acc := simd.Float64s{}
	head := 0

	for head+width <= len(values) {
		acc = acc.Add(simd.LoadFloat64s(values[head : head+width]))

		head += width
	}

	if head < len(values) {
		tail, _ := simd.LoadFloat64sPart(values[head:])
		acc = acc.Add(tail)
	}

	scratch := make([]float64, width)
	acc.Store(scratch)

	var total float64

	for _, value := range scratch {
		total += value
	}

	return total
}

func Dot32(left, right []float32) float32 {
	width := simd.VectorBitSize() / float32LaneBits
	length := min(len(left), len(right))
	acc := simd.Float32s{}
	head := 0

	for head+width <= length {
		lhs := simd.LoadFloat32s(left[head : head+width])
		rhs := simd.LoadFloat32s(right[head : head+width])
		acc = acc.Add(lhs.Mul(rhs))

		head += width
	}

	if head < length {
		lhs, _ := simd.LoadFloat32sPart(left[head:length])
		rhs, _ := simd.LoadFloat32sPart(right[head:length])
		acc = acc.Add(lhs.Mul(rhs))
	}

	scratch := make([]float32, width)
	acc.Store(scratch)

	var total float32

	for _, value := range scratch {
		total += value
	}

	return total
}

func Dot64(left, right []float64) float64 {
	width := simd.VectorBitSize() / float64LaneBits
	length := min(len(left), len(right))
	acc := simd.Float64s{}
	head := 0

	for head+width <= length {
		lhs := simd.LoadFloat64s(left[head : head+width])
		rhs := simd.LoadFloat64s(right[head : head+width])
		acc = acc.Add(lhs.Mul(rhs))

		head += width
	}

	if head < length {
		lhs, _ := simd.LoadFloat64sPart(left[head:length])
		rhs, _ := simd.LoadFloat64sPart(right[head:length])
		acc = acc.Add(lhs.Mul(rhs))
	}

	scratch := make([]float64, width)
	acc.Store(scratch)

	var total float64

	for _, value := range scratch {
		total += value
	}

	return total
}

func Mean32(values []float32) float32 {
	if len(values) == 0 {
		return 0
	}

	return Sum32(values) / float32(len(values))
}

func Mean64(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}

	return Sum64(values) / float64(len(values))
}
