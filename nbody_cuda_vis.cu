#include <iostream>
#include <fstream>
#include <cmath>
#include <cuda_runtime.h>

#define N 1000
#define G 6.674e-11f  
#define DT 0.01f      
#define BLOCK_SIZE 256
#define STEPS 100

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
                float invDist = rsqrtf(distSqr);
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
            (float)(rand() % 100), (float)(rand() % 100), (float)(rand() % 100), 
            0.0f, 0.0f, 0.0f, 1.0f 
        };
    }
    cudaMemcpy(d_bodies, h_bodies, N * sizeof(Body), cudaMemcpyHostToDevice);

    int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    std::ofstream file("nbody_positions.txt");

    for (int step = 0; step < STEPS; step++) {
        computeForces<<<numBlocks, BLOCK_SIZE>>>(d_bodies, N);
        updatePositions<<<numBlocks, BLOCK_SIZE>>>(d_bodies, N);

        cudaMemcpy(h_bodies, d_bodies, N * sizeof(Body), cudaMemcpyDeviceToHost);

        for (int i = 0; i < N; i++) {
            file << h_bodies[i].x << " " << h_bodies[i].y << "\n";
        }
        file << "\n"; // Separate time steps
    }

    file.close();
    cudaFree(d_bodies);
    delete[] h_bodies;
    return 0;
}
