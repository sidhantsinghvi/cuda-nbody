#include <iostream>
#include <cmath>
#include <vector>
#include <chrono>

struct Body {
    float x, y, z, vx, vy, vz, mass;
};

void computeForces(std::vector<Body>& bodies, int N, float G, float dt) {
    for (int i = 0; i < N; i++) {
        float Fx = 0, Fy = 0, Fz = 0;
        for (int j = 0; j < N; j++) {
            if (i != j) {
                float dx = bodies[j].x - bodies[i].x;
                float dy = bodies[j].y - bodies[i].y;
                float dz = bodies[j].z - bodies[i].z;
                float distSqr = dx * dx + dy * dy + dz * dz + 1e-9;
                float invDist = 1.0f / sqrt(distSqr);
                float invDist3 = invDist * invDist * invDist;
                float F = G * bodies[i].mass * bodies[j].mass * invDist3;
                Fx += F * dx;
                Fy += F * dy;
                Fz += F * dz;
            }
        }
        bodies[i].vx += dt * Fx / bodies[i].mass;
        bodies[i].vy += dt * Fy / bodies[i].mass;
        bodies[i].vz += dt * Fz / bodies[i].mass;
    }
}

void updatePositions(std::vector<Body>& bodies, int N, float dt) {
    for (int i = 0; i < N; i++) {
        bodies[i].x += bodies[i].vx * dt;
        bodies[i].y += bodies[i].vy * dt;
        bodies[i].z += bodies[i].vz * dt;
    }
}

int main() {
    const int N = 1000;
    const float G = 6.674e-11;
    const float dt = 0.01;

    std::vector<Body> bodies(N);
    for (int i = 0; i < N; i++) {
        bodies[i] = {rand() % 100, rand() % 100, rand() % 100, 0, 0, 0, 1.0f};
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (int step = 0; step < 100; step++) {
        computeForces(bodies, N, G, dt);
        updatePositions(bodies, N, dt);
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "CPU Time: " << std::chrono::duration<double>(end - start).count() << " s\n";

    return 0;
}
