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
    
    #pragma omp parallel reduction( +:ene, forces[:nbodies][:3] )
    {
        double rij[3], force_i[3], pos_i[3],
            d, d2, d3;
     
        #pragma omp for schedule( guided )
        for (long int i = nbodies - 2; i >= 0; --i)
        {
            force_i[0] = 0.0;
            force_i[1] = 0.0;
            force_i[2] = 0.0;

            pos_i[0] = pos[i][0];
            pos_i[1] = pos[i][1];
            pos_i[2] = pos[i][2];

            for (unsigned j = i + 1; j < nbodies; ++j)
            {
                d2 = distance( pos, &rij, pos_i, j );
                
                if (d2 <= cut2)
                {
                    d = sqrt(d2);
                    d3 = d * d2;
                    
                    rij[0] /= d3;
                    rij[1] /= d3;
                    rij[2] /= d3;
    
                    force_i[0] -= rij[0];
                    force_i[1] -= rij[1];
                    force_i[2] -= rij[2];
    
                    forces[j][0] += rij[0];
                    forces[j][1] += rij[1];
                    forces[j][2] += rij[2];
    
                    ene += -1.0 / d;
                }
            }
    
            forces[i][0] += force_i[0];
            forces[i][1] += force_i[1];
            forces[i][2] += force_i[2];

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
