#include "student.h"
#include <math.h>
#include <omp.h>

#include <stdlib.h>
#include <stdio.h>
#include <memory.h>

/* Simd friendly (i hope) of a translated vector adding: first n_elem-tras elements + last n_elem-tras elements */
static inline void vec_segment_add( double (*res), const double (*to_add), unsigned n_elem, unsigned tras )
{
    #pragma omp parallel for simd schedule( static )
    for ( unsigned i = 0; i < n_elem - tras; ++i )
    {
        res[i] = to_add[tras + i] + to_add[i];
    }
}

/* returns distance^2 between pos[i] and pos[j] and populate rij with the distance on the axes */
/*
static inline double distance( double (*pos)[3], double (*rij)[3], unsigned i, unsigned j )
{
    rij[0][0] = pos[i][0] - pos[j][0];
    rij[0][1] = pos[i][1] - pos[j][1];
    rij[0][2] = pos[i][2] - pos[j][2];
    
    return rij[0][0] * rij[0][0] + rij[0][1] * rij[0][1] + rij[0][2] * rij[0][2];
}
*/
static inline double distance( double (*pos)[3], double (*rij)[3], unsigned i, unsigned j )
{
    double res = 0.0;

    #pragma omp simd
    for ( unsigned k = 0; k < 3; ++k )
    {
        rij[0][k] = pos[i][k] - pos[j][k];
        res += rij[0][k] * rij[0][k];
    }
    
    return res;
    //return rij[0][0] * rij[0][0] + rij[0][1] * rij[0][1] + rij[0][2] * rij[0][2];
}

/* Parallelize this implementation. You may add includes and helper functions. */
double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    double ene = 0.0;
    
    #pragma omp parallel for schedule( dynamic ) reduction( +: ene )
    for ( unsigned i = 0; i < nbodies -1; ++i )
    {
        
        for ( unsigned j = i + 1; j < nbodies; ++j )
        {
            unsigned rij[3];
            double d2 = distance( pos, &rij, i, j);

            if ( d2 <= cut2 )
            {
                double d = sqrt( d2 ), d3 = d * d2;

                ene -= 1.0 / d;
            }

        }
    }

    return ene;
}