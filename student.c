#include "student.h"
#include <math.h>
#include <omp.h>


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
}

/* Parallelize this implementation. You may add includes and helper functions. */
double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    double ene = 0.0;
    
    double (*forces_aligned)[3] = 
    omp_aligned_calloc( 64, nbodies, sizeof(double)*3, 0 );

    #pragma omp parallel 
    {
        double ene_priv = 0.0;
        
        #pragma omp for nowait schedule( static )
        for ( unsigned i = 0; i < nbodies; ++i )
        {
            double pos_i[3];
    
            #pragma omp simd
            for ( unsigned k = 0; k < 3; ++k )
            {
                pos_i[k] = pos[i][k];
            }
    
            for ( unsigned j = 0; j < nbodies; ++j )
            {
                if ( i == j ) continue;
    
                double rij[3], d2 = 0.0;
                
                #pragma omp simd
                for ( unsigned k = 0; k < 3; ++k )
                {
                    rij[k] = pos_i[k] - pos[j][k];
                    d2 += rij[k] * rij[k];
                }

                
                if ( d2 <= cut2 )
                {
                    double d = sqrt( d2 ), d3 = d * d2;
    
                    #pragma omp simd
                    for ( unsigned k = 0; k < 3; ++k )
                    {
                        forces_aligned[i][k] -= rij[k] / d3;
                    }
    
                    if ( i > j ) ene_priv += 1.0 / d;
                }
            }

        }

        #pragma omp atomic
        ene -= ene_priv;

    }

    omp_target_memcpy( forces, forces_aligned, nbodies*sizeof(double)*3, 0, 0, 0, 0 );

    return ene;
}