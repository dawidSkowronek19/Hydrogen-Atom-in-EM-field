# 3D Schrödinger Equation Solver

This C++ program solves the 3D time-independent Schrödinger equation for a particle subjected to electric and magnetic fields. It uses the finite difference method on a 3D grid and a matrix-free approach to compute the lowest eigenstates of the Hamiltonian operator.

## Dependencies

To compile and run this code, the following libraries are required:

1. **C++17 Compiler**: GCC, Clang, or MSVC.
2. **OpenMP**: For parallelization of matrix operations.
3. **Eigen**: C++ template library for linear algebra.
4. **Spectra**: A C++ library for large-scale eigenvalue problems. **The code will not compile without it.**

### Project Structure Setup

The code expects the Spectra library headers to be located in a local directory named `spectra`. Before compiling, ensure you have Spectra in your project root. You can obtain it via git:

```bash
git clone [https://github.com/yixuan/spectra.git](https://github.com/yixuan/spectra.git)


### To compile
g++ -std=c++17 -O3 -fopenmp main.cpp -I/usr/include/eigen3 -o solver

