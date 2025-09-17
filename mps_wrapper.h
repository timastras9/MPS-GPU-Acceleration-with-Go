// internal/mps/mps_wrapper.h

#ifndef MPS_WRAPPER_H
#define MPS_WRAPPER_H

// Initializes Metal device and command queue. Returns 1 on success, 0 on failure.
int initMPS();

// Performs a simple matrix multiplication using MPS.
// Takes dimensions and pointers to the matrix data.
// Returns 1 on success, 0 on failure.
int performMPSMatrixMultiplication(
    int rowsA, int colsA,
    const float* matrixA,
    int rowsB, int colsB,
    const float* matrixB,
    float* resultMatrix
);

// Frees memory allocated by C functions (like malloc).
void freeMPSMemory(void* ptr);

#endif // MPS_WRAPPER_H

