/*
 * Shim for the official CEC2017 suite.
 * cec17_test_func.cpp declares its state as `extern`
 * and expects the host program to define it:
 * - expose an `extern "C"` entry point with a stable symbol name for ctypes;
 * - expose `cec17_reset()`, which forces re-initialisation. The suite caches
 *   the loaded shift/rotation/shuffle data and re-reads it only when
 *   (nx, func_num) changes; the Python side needs to be able to trigger that
 *   explicitly after changing the working directory.
 */

#include <stdlib.h>

double *OShift = NULL, *M = NULL, *y = NULL, *z = NULL, *x_bound = NULL;
int ini_flag = 0, n_flag = 0, func_flag = 0, *SS = NULL;

void cec17_test_func(double *, double *, int, int, int);

extern "C" {

/* Evaluate mx points of dimension nx on function func_num (1..30). */
void cec17_eval(double *x, double *f, int nx, int mx, int func_num)
{
    cec17_test_func(x, f, nx, mx, func_num);
}

/* Drop the cached input data so the next call re-reads it from input_data/. */
void cec17_reset(void)
{
    ini_flag = 0;
    n_flag = 0;
    func_flag = 0;
}

/* Which (nx, func_num) is currently loaded; -1 when nothing is loaded. */
void cec17_state(int *nx, int *func_num)
{
    *nx = ini_flag ? n_flag : -1;
    *func_num = ini_flag ? func_flag : -1;
}

}
