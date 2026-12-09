#include "student.h"
#include <math.h>
#include <omp.h>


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
}

/* Parallelize this implementation. You may add includes and helper functions. */
double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    double ene = 0.0;
    unsigned int thread_max = omp_get_max_threads();

    double (*forces_al_vect)[3] = omp_aligned_calloc( 64, nbodies*thread_max, sizeof(double)*3, 0 );

    #pragma omp parallel reduction( +:ene ) shared( pos, nbodies, thread_max, forces_al_vect )
    {
        unsigned int thread_id = omp_get_thread_num();
        double (*forces_aligned_priv)[3] = forces_al_vect + nbodies * thread_id;

        #pragma omp for schedule( guided )
        for (long int i = nbodies - 2; i >= 0; --i)
        {

            for (unsigned j = i + 1; j < nbodies; ++j)
            {
                double rij[3],
                d2 = distance( pos, &rij, i, j );
                
                if ( d2 > cut2 ) continue;

                double d = sqrt(d2), d3 = d * d2;

                #pragma omp simd
                for ( unsigned k = 0; k < 3; ++k )
                {
                    rij[k] /= d3;
                    forces_aligned_priv[i][k] -= rij[k];
                    forces_aligned_priv[j][k] += rij[k];
                }

                ene += -1.0 / d;
            }
        }
        
        for (int stride = 1; stride < thread_max; stride *= 2)
        {
            if (thread_id % (2 * stride) == 0)
            {
                int other = thread_id + stride;

                if (other < thread_max)
                {
                    double (*dst)[3] = forces_al_vect + thread_id * nbodies;
                    double (*src)[3] = forces_al_vect + other * nbodies;

                    #pragma omp simd
                    for (int i = 0; i < nbodies * 3; ++i)
                    {
                        ((double*)dst)[i] += ((double*)src)[i];
                    }
                }
            }

            #pragma omp barrier
        }
        
    }


    omp_target_memcpy( forces, forces_al_vect, nbodies*sizeof(double)*3, 0, 0, 0, 0 );

    return ene;
}