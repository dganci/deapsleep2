/*
* Independent checker for the CEC2017 bound-constrained suite.
* Not part of the competition code. It provides a separate C++ path with its
* own generator and output, so the ctypes wrapper can be checked independently
* for argument handling, batching, cached state, and working-directory issues.
* ```
  g++ -O2 -w -std=c++11 check_points.cpp cec17_test_func.cpp -o check -lm
  ```
* ```
  ./check <D> <func_num> <how many points>
  ```
*
* Points come from a deterministic 64-bit LCG seeded by (func_num, D), so they
* are identical on every machine without storing data files.
*/

#include <stdio.h>
#include <stdlib.h>

/* the suite declares its state extern and expects the host to define it */
double *OShift = NULL, *M = NULL, *y = NULL, *z = NULL, *x_bound = NULL;
int ini_flag = 0, n_flag = 0, func_flag = 0, *SS = NULL;

void cec17_test_func(double *, double *, int, int, int);

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s <D> <func_num> <points>\n", argv[0]);
        return 2;
    }
    int D = atoi(argv[1]), func = atoi(argv[2]), n = atoi(argv[3]);
    unsigned long long s = 12345ULL + 1000ULL * (unsigned long long)func
                           + (unsigned long long)D;
    double *x = (double *)malloc(sizeof(double) * D);
    double f;

    for (int k = 0; k < n; k++) {
        for (int i = 0; i < D; i++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL; /*update the semi-random generator*/
            x[i] = -100.0 + 200.0 * ((double)((s >> 11) & 0x1FFFFFFFFFFFFFULL)
                                     / (double)0x20000000000000ULL); /*make it between -100 and 100*/
        }
        cec17_test_func(x, &f, D, 1, func);
        for (int i = 0; i < D; i++) printf("%.17g ", x[i]);
        printf("%.17g\n", f);
    }
    free(x);
    return 0;
}
