//go:build !darwin && !linux

package native

func Dot32BLAS(_, _ []float32) (float32, bool) {
	return 0, false
}

func Dot64BLAS(_, _ []float64) (float64, bool) {
	return 0, false
}
