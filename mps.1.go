//go:build darwin && cgo

package mps

/*
#cgo LDFLAGS: -framework Foundation -framework Metal -framework MetalKit -framework MetalPerformanceShaders
#include <Foundation/Foundation.h>
#include <Metal/Metal.h>
#include <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdlib.h>

// C wrapper for MPS matrix multiplication
void mps_matrix_multiply(float *A_data, int A_rows, int A_cols,
                         float *B_data, int B_rows, int B_cols,
                         float *result_data, int result_rows, int result_cols) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            NSLog(@"Failed to create Metal device");
            return;
        }

        // Create buffers for A, B, result
        id<MTLBuffer> bufferA = [device newBufferWithBytes:A_data length:(A_rows * A_cols * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufferB = [device newBufferWithBytes:B_data length:(B_rows * B_cols * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufferResult = [device newBufferWithLength:(result_rows * result_cols * sizeof(float)) options:MTLResourceStorageModeShared];

        MPSMatrixDescriptor *descA = [MPSMatrixDescriptor matrixDescriptorWithRows:A_rows columns:A_cols rowBytes:(A_cols * sizeof(float)) dataType:MPSDataTypeFloat32];
        MPSMatrix *matrixA = [MPSMatrix matrixWithDevice:device descriptor:descA];

        MPSMatrixDescriptor *descB = [MPSMatrixDescriptor matrixDescriptorWithRows:B_rows columns:B_cols rowBytes:(B_cols * sizeof(float)) dataType:MPSDataTypeFloat32];
        MPSMatrix *matrixB = [MPSMatrix matrixWithDevice:device descriptor:descB];

        MPSMatrixDescriptor *descResult = [MPSMatrixDescriptor matrixDescriptorWithRows:result_rows columns:result_cols rowBytes:(result_cols * sizeof(float)) dataType:MPSDataTypeFloat32];
        MPSMatrix *matrixResult = [MPSMatrix matrixWithDevice:device descriptor:descResult];

        // Copy data to matrices
        [matrixA readDataFromBuffer:bufferA offset:0];
        [matrixB readDataFromBuffer:bufferB offset:0];

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];

        MPSMatrixMultiplication *multiplication = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                                                  transposeLeft:NO
                                                                                 transposeRight:NO
                                                                                     resultRows:A_rows
                                                                                     resultColumns:B_cols
                                                                                     interiorColumns:A_cols
                                                                                     alpha:1.0
                                                                                     beta:0.0];

        [multiplication encodeToCommandBuffer:commandBuffer
                                   leftMatrix:matrixA
                                  rightMatrix:matrixB
                              resultMatrix:matrixResult];

        [encoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        // Copy result back
        memcpy(result_data, matrixResult.data.contents, result_rows * result_cols * sizeof(float));
    }
}
*/
import "C"
import (
    "fmt"
    "log"
    "unsafe"
)

// Matrix represents a 2D float slice for GPU ops.
type Matrix []float32

// MultiplyMPS performs matrix multiplication A * B using MPS on GPU.
func MultiplyMPS(A, B Matrix) Matrix {
    rowsA, colsA := len(A), len(B)/len(A) // Assume row-major; adjust if needed
    rowsB, colsB := len(B)/colsA, colsB

    if colsA != rowsB {
        log.Fatal("Matrix dimensions mismatch for multiplication")
    }

    result := make(Matrix, rowsA*colsB)
    C.mps_matrix_multiply(
        (*C.float)(unsafe.Pointer(&A[0])),
        C.int(rowsA), C.int(colsA),
        (*C.float)(unsafe.Pointer(&B[0])),
        C.int(rowsB), C.int(colsB),
        (*C.float)(unsafe.Pointer(&result[0])),
        C.int(rowsA), C.int(colsB),
    )
    return result
}

// Example: PrintMatrix for debugging.
func PrintMatrix(m Matrix, rows, cols int) {
    for i := 0; i < rows; i++ {
        for j := 0; j < cols; j++ {
            fmt.Printf("%.2f ", m[i*cols+j])
        }
        fmt.Println()
    }
}
