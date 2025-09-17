package mps

/*
#cgo LDFLAGS: -framework Metal -framework MetalPerformanceShaders -framework Foundation
#include "mps_wrapper.h"
#include <stdlib.h> // For C.free
*/
import "C"

import (
	"errors"
	"fmt"
	"time"
	"unsafe"
)

func InitMPS() bool {
	return C.initMPS() == 1
}

// PerformMatrixMultiplication runs a matrix multiplication on the GPU using MPS.
// It returns the result matrix and the duration of the GPU computation.
func PerformMatrixMultiplication(matrixA, matrixB []float32, rowsA, colsA, rowsB, colsB int) ([]float32, time.Duration, error) {
	if colsA != rowsB {
		return nil, 0, errors.New("matrix dimensions are not compatible for multiplication")
	}

	resultSize := rowsA * colsB
	cResultMatrix := (*C.float)(C.malloc(C.size_t(resultSize) * C.sizeof_float))
	if cResultMatrix == nil {
		return nil, 0, errors.New("failed to allocate memory for result matrix")
	}
	defer C.free(unsafe.Pointer(cResultMatrix))

	// Pin the Go slices to prevent GC from moving them while C code uses them.
	// This is important for longer-running C calls.
	var pinner unsafe.Pinner
	pinner.Pin(&matrixA[0])
	pinner.Pin(&matrixB[0])
	defer pinner.Unpin()

	cMatrixA := (*C.float)(unsafe.Pointer(&matrixA[0]))
	cMatrixB := (*C.float)(unsafe.Pointer(&matrixB[0]))

	start := time.Now()
	success := C.performMPSMatrixMultiplication(
		C.int(rowsA), C.int(colsA), cMatrixA,
		C.int(rowsB), C.int(colsB), cMatrixB,
		cResultMatrix,
	)
	duration := time.Since(start)

	if success == 0 {
		return nil, 0, errors.New("MPS matrix multiplication failed")
	}

	goResultSlice := unsafe.Slice((*float32)(unsafe.Pointer(cResultMatrix)), resultSize)
	resultCopy := make([]float32, resultSize)
	copy(resultCopy, goResultSlice)

	return resultCopy, duration, nil
}

