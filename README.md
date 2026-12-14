# simdantic

Sum, Dot and Mean kernels for `float32` and `float64`, built on the `simd`
package that ships with the Go 1.27 standard library. No assembly files, no cgo:
the same source runs on the compiler's portable SIMD layer and follows whatever
vector width the machine provides. An optional `purego` path calls the system
BLAS (`cblas_sdot` / `cblas_ddot`) so portable and native implementations can be
compared in the same benchmark run.

## Install

In Go 1.27.x the `simd` package is hidden behind a `GOEXPERIMENT`, so every
build, test and benchmark needs `GOEXPERIMENT=simd`:

```sh
GOEXPERIMENT=simd go get github.com/saromanov/simdantic
GOEXPERIMENT=simd go build ./...
```

The repository contains a `.mise.toml` with `GOEXPERIMENT = "simd"` and
`go = "1.27.5"`. With [mise](https://mise.jdx.dev) activated the variable is set
automatically for commands run inside the project directory.

## Usage

```go
package main

import (
	"fmt"

	"github.com/saromanov/simdantic"
)

func main() {
	values := []float32{1, 2, 3, 4}

	fmt.Println(simdantic.Sum32(values))
	fmt.Println(simdantic.Mean32(values))
	fmt.Println(simdantic.Dot32(values, values))

	wide := []float64{1, 2, 3, 4}
	fmt.Println(simdantic.Sum64(wide))
}
```

Available kernels: `Sum32`, `Sum64`, `Dot32`, `Dot64`, `Mean32`, `Mean64`.

* `Mean` of an empty slice is `0`.
* `Dot` uses the shorter of the two slices.
* Elements are accumulated in vector lanes and reduced horizontally at the end,
  so summation order differs from a scalar loop. Results match the naive
  implementation within floating point tolerance, not bit for bit.

### Native BLAS via purego

```go
import "github.com/saromanov/simdantic/native"

dot, ok := native.Dot32BLAS(a, b)
if !ok {
	// no BLAS library or symbol on this system
}
```

On Linux the loader tries `libopenblas.so.0` and then `libblas.so.3`; on macOS it
loads Accelerate. The library handle is resolved once and cached, later calls go
straight to `cblas_sdot` / `cblas_ddot` with unit stride. Empty slices return
`(0, true)` without a call. Other platforms report `false`.

## Benchmarks

`linux/amd64`, Intel Core i7-9750H, Go 1.27.5, `2^20` elements,
`GOEXPERIMENT=simd go test -bench=. -benchtime=1s ./...`:

| Benchmark      |     ns/op |     MB/s |
| -------------- | --------: | -------: |
| Sum32Scalar    |    304772 | 13762.09 |
| Sum32SIMD      |    384910 | 10896.85 |
| Sum64Scalar    |    368790 | 22746.27 |
| Sum64SIMD      |    896193 |  9360.27 |
| Dot32Scalar    |    351093 | 23892.81 |
| Dot32SIMD      |    657788 | 12752.76 |
| Dot32BLAS      |   1333353 |  6291.36 |
| Dot64Scalar    |    468019 | 35847.27 |
| Dot64SIMD      |   1955249 |  8580.60 |
| Dot64BLAS      |   1525310 | 10999.22 |

Notes on these numbers:

* `simd.VectorBitSize()` reports **128 bits** on this CPU: Go lowers the width
  because the core has AVX2 but no `VPCLMULQDQ`. With `GODEBUG=simd=+256` the
  same kernels use 256-bit vectors and `Sum32` reaches `178215 ns/op`
  (23535 MB/s) versus `11786 MB/s` for the scalar loop. The kernels here do not
  use carry-less multiply, so the override is safe.
* The BLAS column is the Debian reference `libblas.so.3`; no OpenBLAS is
  installed on this machine, so expect much higher native numbers with a tuned
  BLAS.
* A single accumulator chain is latency bound at 128 bits. Wider vectors and
  several accumulators are the obvious next step (see roadmap).

## Testing

```sh
GOEXPERIMENT=simd go test -race ./...
GOEXPERIMENT=simd go test -bench=. -benchtime=1s ./...
golangci-lint run --default all --max-issues-per-linter 0 --max-same-issues 0 ./...
```

Tests compare every kernel against the scalar implementation in
`internal/scalar` on lengths that are not multiples of the vector width, so the
tail path is always covered. `native` tests skip when no BLAS is available.

## Roadmap

* More kernels: `Norm`, `Max`, `Min`, `Add`, `Scale`, `Axpy`.
* Multiple accumulators and unrolling in the portable kernels.
* Keep comparing the portable path with the native BLAS path via `purego`.
* Compare against hand-written assembly (for example `tphakala/simd`) to see how
  far the portable stdlib layer gets.
* CI coverage for `arm64` (Neon) runs.

## License

MIT, see [LICENSE](LICENSE).
