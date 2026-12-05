#include "student.h"
#include <math.h>
#include <omp.h>

#include <stdlib.h>
#include <stdio.h>
#include <memory.h>

/* returns distance^2 between pos[i] and pos[j] and populate rij with the distance on the axes */
static inline double distance( double (*pos)[3], double (*rij)[3], double pos_i[3], unsigned j )
{
    rij[0][0] = pos_i[0] - pos[j][0];
    rij[0][1] = pos_i[1] - pos[j][1];
    rij[0][2] = pos_i[2] - pos[j][2];

    return rij[0][0] * rij[0][0] + rij[0][1] * rij[0][1] + rij[0][2] * rij[0][2];
}


/* Parallelize this implementation. You may add includes and helper functions. */
double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    double ene = 0.0;

    #pragma omp parallel for schedule( guided ) reduction( + : ene )
    for (long int i = nbodies -2; i >= 0; --i)
    {
        for (long int j = i + 1; j < nbodies; ++j)
        {
            ene++;
        }
    }

    return ene;
}

