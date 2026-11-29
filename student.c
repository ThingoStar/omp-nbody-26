#include "student.h"
#include <math.h>
#include <omp.h>

#include <stdlib.h>
#include <stdio.h>

/* returns distance^2 between pos[i] and pos[j] and populate rij with the distance on the axes */
static inline double distance( double (*pos)[3], double (*rij)[3], unsigned i, unsigned j )
{
    rij[0][0] = pos[i][0] - pos[j][0];
    rij[0][1] = pos[i][1] - pos[j][1];
    rij[0][2] = pos[i][2] - pos[j][2];

    return rij[0][0] * rij[0][0] + rij[0][1] * rij[0][1] + rij[0][2] * rij[0][2];
}

static inline void force_rij_add( double (*forces)[3], double rij[3], double d3, unsigned i )
{
    forces[i][0] -= rij[0] / d3;
    forces[i][1] -= rij[1] / d3;
    forces[i][2] -= rij[2] / d3;
}

static inline void forces_add( double (*forces)[3], double (*forces_priv)[3], unsigned i )
{
    forces[i][0] += forces_priv[i][0];
    forces[i][1] += forces_priv[i][1];
    forces[i][2] += forces_priv[i][2];
}

/* Parallelize this implementation. You may add includes and helper functions. */
double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    double ene = 0.0;

    #pragma omp parallel reduction( +:forces[:nbodies][:3] )
    {
        double ene_priv = 0.0;
        double (*forces_priv)[3] = malloc(nbodies * sizeof(double) * 3);
        
        #pragma omp for collapse(2) schedule( static )
        for (unsigned i = 0; i < nbodies; ++i)
        {
            for (unsigned j = 0; j < nbodies; ++j)
            {
                if (i == j) continue;

                double rij[3];
                double d2 = distance( pos, &rij, i, j );
            
                if (d2 <= cut2)
                {
                    double d = sqrt(d2), d3 = d * d2;
                    force_rij_add( forces_priv, rij, d3, i );
                    ene_priv -= 0.5 / d;
                }
            }
        }

        #pragma omp for simd schedule( static )
        for ( unsigned i = 0; i < nbodies*3; ++i )
        {
            forces[0][i] += forces_priv[0][i];
        }

        #pragma omp critical
        {
            ene += ene_priv;
        }


    }

    return ene;
}

double student_nbody_serial(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    double ene = 0.0;

    for (unsigned i = 0; i < nbodies; ++i)
    {

        for (unsigned j = i + 1; j < nbodies; ++j)
        {
            double rij[3], d2 = 0.0;
            for (unsigned k = 0; k < 3; ++k)
            {
                rij[k] = pos[i][k] - pos[j][k];
                d2 += rij[k] * rij[k];
            }
        
            if (d2 <= cut2)
            {
                double d = sqrt(d2), d3 = d * d2;
                for (unsigned k = 0; k < 3; ++k)
                {
                    double f = -rij[k] / d3;
                    forces[i][k] += f;
                    forces[j][k] -= f;
                }
                ene += -1.0 / d;
            }
        }

    }

    return ene;
}
