#include "rabinkarp.h"

const struct rabinkarp_func rabinkarp_funcs[] = {
	{ "naive", rabinkarp_naive },
	{ "default", rabinkarp },
	{ "scalar", rabinkarp_scalar },
#if __amd64__ || __i386__
	{ "avx2", rabinkarp_avx2, },
#endif
#if __arm__ || __aarch64__
	{ "neon", rabinkarp_neon },
#endif
	{ NULL, NULL }
};
