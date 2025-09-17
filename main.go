package main

import (
	"fmt"
	"log"
	"time"
	"github.com/timastras9/MPS-GPU-Acceleration-with-Go/internal/mps"
)

func main() {
	fmt.Println("Starting GPU test using MPS...")

	// Initialize MPS (Metal device and command queue)
	if !mps.InitMPS() {
		log.Fatal("Failed to initialize MPS. Make sure Metal is available.")
	}

	// Define matrix dimensions
	rowsA, colsA := 1024, 512
	rowsB, colsB := 512, 2048 // colsA must equal rowsB

	// Create input matrices (filled with some dummy data)
	matrixA := make([]float32, rowsA*colsA)
	matrixB := make([]float32, rowsB*colsB)

	// Fill with dummy data (e.g., all 1s or random values)
	for i := range matrixA {
		matrixA[i] = float32(i % 10) // Example: some pattern
	}
	for i := range matrixB {
		matrixB[i] = float32(i % 5) // Example: some pattern
	}

	fmt.Printf("Performing matrix multiplication: A (%dx%d) * B (%dx%d)\n", rowsA, colsA, rowsB, colsB)

	// Perform the GPU computation using your MPS wrapper
	result, duration, err := mps.PerformMatrixMultiplication(matrixA, matrixB, rowsA, colsA, rowsB, colsB)
	if err != nil {
		log.Fatalf("GPU computation failed: %v", err)
	}

	fmt.Printf("GPU Matrix Multiplication took: %s\n", duration)

	// Optionally print a few elements of the result matrix to verify
	fmt.Println("First 5 elements of result matrix:", result[:5])

	// --- Capturing GPU Metrics (Requires external tools) ---
	fmt.Println("\nTo get actual GPU hardware metrics (Utilization, Temp, Memory), you need external tools.")
	fmt.Println("Options:")
	fmt.Println("1. Use Activity Monitor -> Window -> GPU History (for a visual overview)")
	fmt.Println("2. Use Instruments (Xcode Developer Tools) for detailed profiling")
	fmt.Println("3. If using NVIDIA GPUs (unlikely on macOS for MPS), `nvidia-smi` command line tool.")
	fmt.Println("4. If on Linux/NVIDIA, use `dcgm-exporter` and Prometheus/Grafana.")
    fmt.Println("5. Integrate `cgo` with specific system calls or private APIs (much more complex).")
}

