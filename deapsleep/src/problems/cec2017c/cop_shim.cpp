/*
 * Shim for the official CEC2017 constrained suite.
 *
 * cec17_test_COP.cpp declares its state as extern, so the definitions 
 * are provided here while keeping the original file unchanged.
 *
 * The suite writes constraints into fixed-size g and h buffers sized by
 * ng_A/nh_A, not by the actual number of constraints. Even when there are
 * no equality constraints, h still receives one 0.0. Buffers must therefore
 * use ng_A/nh_A for allocation, while ng_B/nh_B give the actual counts.
 */

#include <stdlib.h>

double *OShift = NULL, *M = NULL, *M1 = NULL, *M2 = NULL;
double *y = NULL, *z = NULL, *z1 = NULL, *z2 = NULL;
int ini_flag = 0, n_flag = 0, func_flag = 0, f5_flag = 0;

void cec17_test_COP(double *, double *, double *, double *, int, int, int);

/* buffer sizes the suite writes into */
static const int NG_ALLOC[28] = {1,1,1,2,2,1,1,1,1,1,1,2,3,1,1,1,1,2,2,2,2,3,1,1,1,1,2,2};
static const int NH_ALLOC[28] = {1,1,1,1,1,6,2,2,1,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
/* constraints the problems actually have (generate_points.cpp, ng_B/nh_B) */
static const int NG_REAL[28]  = {1,1,1,2,2,0,0,0,1,0,1,2,3,1,1,1,1,2,2,2,2,3,1,1,1,1,2,2};
static const int NH_REAL[28]  = {0,0,1,0,0,6,2,2,1,2,1,0,0,1,1,1,1,1,0,0,0,0,1,1,1,1,1,0};
/* search range, symmetric: x in [-border, border] (generate_points.cpp) */
static const int BORDER[28]   = {100,100,100,10,10,20,50,100,10,100,100,100,100,100,100,
                                 100,100,100,50,100,100,100,100,100,100,100,100,50};

extern "C" {

/* Evaluate mx points of dimension nx on problem func_num (1..28). */
void cop_eval(double *x, double *f, double *g, double *h, int nx, int mx, int func_num)
{
    cec17_test_COP(x, f, g, h, nx, mx, func_num);
}

/* Drop the cached input data so the next call re-reads it from inputData/. */
void cop_reset(void)
{
    ini_flag = 0;
    n_flag = 0;
    func_flag = 0;
    f5_flag = 0;
}

/* Which (nx, func_num) is currently loaded; -1 when nothing is loaded. */
void cop_state(int *nx, int *func_num)
{
    *nx = ini_flag ? n_flag : -1;
    *func_num = ini_flag ? func_flag : -1;
}

/* Metadata for problem func_num (1..28). Any pointer may be NULL. */
void cop_meta(int func_num, int *ng_alloc, int *nh_alloc,
              int *ng, int *nh, int *border)
{
    int k = func_num - 1;
    if (k < 0 || k > 27) return;
    if (ng_alloc) *ng_alloc = NG_ALLOC[k];
    if (nh_alloc) *nh_alloc = NH_ALLOC[k];
    if (ng)       *ng       = NG_REAL[k];
    if (nh)       *nh       = NH_REAL[k];
    if (border)   *border   = BORDER[k];
}

}
