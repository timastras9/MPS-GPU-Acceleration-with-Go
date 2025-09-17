// internal/mps/mps_wrapper.m

#include "mps_wrapper.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

// Global variables for Metal objects (for simplicity in this example)
static id<MTLDevice> globalDevice = nil;
static id<MTLCommandQueue> globalCommandQueue = nil;

int initMPS() {
    @autoreleasepool {
        globalDevice = MTLCreateSystemDefaultDevice();
        if (!globalDevice) {
            NSLog(@"Failed to create Metal device.");
            return 0;
        }
        globalCommandQueue = [globalDevice newCommandQueue];
        if (!globalCommandQueue) {
            NSLog(@"Failed to create command queue.");
            return 0;
        }
        NSLog(@"Metal and MPS initialized successfully.");
        return 1;
    }
}

int performMPSMatrixMultiplication(
    int rowsA, int colsA,
    const float* matrixA,
    int rowsB, int colsB,
    const float* matrixB,
    float* resultMatrix
) {
    @autoreleasepool {
        if (!globalDevice || !globalCommandQueue) {
            NSLog(@"MPS not initialized. Call initMPS() first.");
            return 0;
        }

        // 1. Create MTLBuffers for input and output.
        //    Use MTLResourceStorageModeShared for host-visible memory.
        id<MTLBuffer> bufferA = [globalDevice newBufferWithBytes:matrixA
                                                          length:rowsA * colsA * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufferB = [globalDevice newBufferWithBytes:matrixB
                                                          length:rowsB * colsB * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufferResult = [globalDevice newBufferWithLength:rowsA * colsB * sizeof(float)
                                                               options:MTLResourceStorageModeShared];

        if (!bufferA || !bufferB || !bufferResult) {
            NSLog(@"Failed to create Metal buffers.");
            return 0;
        }

        // 2. Create MPSMatrix objects from the buffers.
        MPSMatrixDescriptor *descA = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsA
                                                                          columns:colsA
                                                                             rowBytes:colsA * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *descB = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsB
                                                                          columns:colsB
                                                                             rowBytes:colsB * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *descC = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsA
                                                                          columns:colsB
                                                                             rowBytes:colsB * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];

        MPSMatrix *mpsMatrixA = [[MPSMatrix alloc] initWithBuffer:bufferA descriptor:descA];
        MPSMatrix *mpsMatrixB = [[MPSMatrix alloc] initWithBuffer:bufferB descriptor:descB];
        MPSMatrix *mpsMatrixResult = [[MPSMatrix alloc] initWithBuffer:bufferResult descriptor:descC];

        // 3. Create the MPSMatrixMultiplication kernel.
        MPSMatrixMultiplication *matrixMult = [[MPSMatrixMultiplication alloc] initWithDevice:globalDevice
                                                                                               resultRows:rowsA
                                                                                               resultColumns:colsB
                                                                                            transposeLeft:NO
                                                                                           transposeRight:NO
                                                                                              scaleFactor:1.0
                                                                                         alpha:1.0 beta:0.0];

        // 4. Create a command buffer and encode the kernel.
        id<MTLCommandBuffer> commandBuffer = [globalCommandQueue commandBuffer];
        [matrixMult encodeToCommandBuffer:commandBuffer
                               leftMatrix:mpsMatrixA
                              rightMatrix:mpsMatrixB
                             resultMatrix:mpsMatrixResult];

        // 5. Commit and wait for the command buffer to complete.
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        // 6. Copy the result back to the C pointer.
        memcpy(resultMatrix, bufferResult.contents, rowsA * colsB * sizeof(float));

        NSLog(@"MPS matrix multiplication finished.");
        return 1;
    }
}

void freeMPSMemory(void* ptr) {
    if (ptr) {
        free(ptr);
    }
}

