#include <iostream>
#include <cmath>
#include <cuda_runtime.h>

#define N 1000
#define G 6.674e-11f  // float constant
#define DT 0.01f      // float constant
#define BLOCK_SIZE 256

struct Body {
    float x, y, z, vx, vy, vz, mass;
};

__global__ void computeForces(Body *bodies, int numBodies) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numBodies) {
        float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;
        for (int j = 0; j < numBodies; j++) {
            if (i != j) {
                float dx = bodies[j].x - bodies[i].x;
                float dy = bodies[j].y - bodies[i].y;
                float dz = bodies[j].z - bodies[i].z;
                float distSqr = dx * dx + dy * dy + dz * dz + 1e-9f;
                float invDist = rsqrtf(distSqr); // Optimized reciprocal sqrt
                float invDist3 = invDist * invDist * invDist;
                float F = G * bodies[i].mass * bodies[j].mass * invDist3;
                Fx += F * dx;
                Fy += F * dy;
                Fz += F * dz;
            }
        }
        bodies[i].vx += DT * Fx / bodies[i].mass;
        bodies[i].vy += DT * Fy / bodies[i].mass;
        bodies[i].vz += DT * Fz / bodies[i].mass;
    }
}

__global__ void updatePositions(Body *bodies, int numBodies) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numBodies) {
        bodies[i].x += bodies[i].vx * DT;
        bodies[i].y += bodies[i].vy * DT;
        bodies[i].z += bodies[i].vz * DT;
    }
}

int main() {
    Body *h_bodies = new Body[N];
    Body *d_bodies;
    cudaMalloc((void **)&d_bodies, N * sizeof(Body));

    for (int i = 0; i < N; i++) {
        h_bodies[i] = { 
            (float)(rand() % 100), 
            (float)(rand() % 100), 
            (float)(rand() % 100), 
            0.0f, 0.0f, 0.0f, 
            1.0f 
        };
    }
    cudaMemcpy(d_bodies, h_bodies, N * sizeof(Body), cudaMemcpyHostToDevice);

    int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int step = 0; step < 100; step++) {
        computeForces<<<numBlocks, BLOCK_SIZE>>>(d_bodies, N);
        updatePositions<<<numBlocks, BLOCK_SIZE>>>(d_bodies, N);
    }
    cudaEventRecord(stop);

    cudaMemcpy(h_bodies, d_bodies, N * sizeof(Body), cudaMemcpyDeviceToHost);

    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "CUDA Time: " << milliseconds / 1000.0f << " s\n";

    cudaFree(d_bodies);
    delete[] h_bodies;
    return 0;
}
