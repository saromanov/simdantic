//go:build darwin || linux

package native

import (
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

const (
	acceleratePath = "/System/Library/Frameworks/Accelerate.framework/Versions/Current/Accelerate"
	openBLASPath   = "libopenblas.so.0"
	referencePath  = "libblas.so.3"
	sdotSymbol     = "cblas_sdot"
	ddotSymbol     = "cblas_ddot"
	unitStride     = int32(1)
	maxCount       = math.MaxInt32
)

type sdotFunc func(count int32, x unsafe.Pointer, incX int32, y unsafe.Pointer, incY int32) float32

type ddotFunc func(count int32, x unsafe.Pointer, incX int32, y unsafe.Pointer, incY int32) float64

type blasLibrary struct {
	once sync.Once
	sdot sdotFunc
	ddot ddotFunc
}

var shared blasLibrary

func libraryPaths() []string {
	if runtime.GOOS == "darwin" {
		return []string{acceleratePath}
	}

	return []string{openBLASPath, referencePath}
}

func (lib *blasLibrary) load() {
	for _, path := range libraryPaths() {
		handle, err := purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			continue
		}

		lib.register(handle)

		return
	}
}

func (lib *blasLibrary) register(handle uintptr) {
	_, sdotErr := purego.Dlsym(handle, sdotSymbol)
	if sdotErr == nil {
		purego.RegisterLibFunc(&lib.sdot, handle, sdotSymbol)
	}

	_, ddotErr := purego.Dlsym(handle, ddotSymbol)
	if ddotErr == nil {
		purego.RegisterLibFunc(&lib.ddot, handle, ddotSymbol)
	}
}

func (lib *blasLibrary) resolve() *blasLibrary {
	lib.once.Do(lib.load)

	return lib
}

func Dot32BLAS(left, right []float32) (float32, bool) {
	lib := shared.resolve()
	if lib.sdot == nil {
		return 0, false
	}

	length := min(len(left), len(right))
	if length == 0 {
		return 0, true
	}

	if int64(length) > maxCount {
		return 0, false
	}

	result := lib.sdot(int32(length), unsafe.Pointer(&left[0]), unitStride, unsafe.Pointer(&right[0]), unitStride)

	return result, true
}

func Dot64BLAS(left, right []float64) (float64, bool) {
	lib := shared.resolve()
	if lib.ddot == nil {
		return 0, false
	}

	length := min(len(left), len(right))
	if length == 0 {
		return 0, true
	}

	if int64(length) > maxCount {
		return 0, false
	}

	result := lib.ddot(int32(length), unsafe.Pointer(&left[0]), unitStride, unsafe.Pointer(&right[0]), unitStride)

	return result, true
}
