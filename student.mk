# Editable build settings. Uncomment or add assignments below.
# Standard options: CC, CPPFLAGS, CFLAGS, LDFLAGS, LDLIBS.
# Use += to extend defaults, or = to replace them.

CFLAGS += -O3 -march=native -mtune=native \
 -fno-math-errno -fno-trapping-math \
 -ffast-math \
 -ffp-contract=fast \
 -fvect-cost-model=very-cheap -fsimd-cost-model=unlimited \
 #-fopt-info-vec-optimized -fopt-info-vec-missed \
#CPPFLAGS += -DMY_OPTION=1
# LDFLAGS += -L/path/to/libraries
# LDLIBS += -lmy_library
# Command-line assignments take precedence, e.g. make CFLAGS="-O2 -Wall".
