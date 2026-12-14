package scalar

func Sum32(values []float32) float32 {
	var total float32

	for _, value := range values {
		total += value
	}

	return total
}

func Sum64(values []float64) float64 {
	var total float64

	for _, value := range values {
		total += value
	}

	return total
}

func Dot32(left, right []float32) float32 {
	length := min(len(left), len(right))

	var total float32

	for index := range length {
		total += left[index] * right[index]
	}

	return total
}

func Dot64(left, right []float64) float64 {
	length := min(len(left), len(right))

	var total float64

	for index := range length {
		total += left[index] * right[index]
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
